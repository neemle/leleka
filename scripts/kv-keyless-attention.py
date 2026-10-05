#!/usr/bin/env python3
"""Screen V-only attention on real verifier activations, outside serving.

Fit pairwise and position-aware ridge V-to-K maps on a calibration trace,
then compare attention over held-out generated-token positions. This uses
only the captured subset of keys, not the model's complete sparse selection,
so it is not a full-model quality gate.
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np


N_QSA = 12
N_HEAD = 24
N_KV_HEAD = 2
HEAD_DIM = 256
WIDTH = N_KV_HEAD * HEAD_DIM
N_ROT = 64


def read_kv(path):
    keys, values, positions, counts = [], [], [], []
    with path.open('rb') as kv:
        while header := kv.read(12):
            if len(header) != 12:
                raise ValueError('truncated verifier header')
            count, pos = struct.unpack('<Iq', header)
            if not 1 <= count <= 8 or (positions and pos <= positions[-1]):
                raise ValueError('invalid or non-increasing verifier position')
            raw_kv = kv.read(N_QSA * count * 2 * WIDTH * 4)
            if len(raw_kv) != N_QSA * count * 2 * WIDTH * 4:
                raise ValueError('truncated verifier trace')
            first = np.frombuffer(raw_kv, dtype='<f4').reshape(N_QSA, count, 2, N_KV_HEAD, HEAD_DIM)[:, 0]
            keys.append(first[:, 0].copy())
            values.append(first[:, 1].copy())
            positions.append(pos)
            counts.append(count)
    if len(positions) < 16:
        raise ValueError('need at least 16 verifier windows')
    return np.stack(keys).astype(np.float64), np.stack(values).astype(np.float64), positions, counts


def read_queries(path, positions, counts):
    queries = []
    with Path(str(path) + '.q').open('rb') as source:
        for pos, count in zip(positions, counts):
            if source.read(12) != struct.pack('<Iq', count, pos):
                raise ValueError('K/V and Q trace headers differ')
            raw = source.read(N_QSA * N_HEAD * HEAD_DIM * 4)
            if len(raw) != N_QSA * N_HEAD * HEAD_DIM * 4:
                raise ValueError('truncated query trace')
            queries.append(np.frombuffer(raw, dtype='<f4').reshape(N_QSA, N_HEAD, HEAD_DIM).copy())
        if source.read(1):
            raise ValueError('query trace contains extra records')
    return np.stack(queries).astype(np.float64)


def fit_pairs(values, keys):
    # One independent affine 2x2 map per 2-value pair, QSA layer, and KV head.
    coeff = np.empty((N_QSA, N_KV_HEAD, HEAD_DIM // 2, 3, 2), dtype=np.float64)
    for layer in range(N_QSA):
        for head in range(N_KV_HEAD):
            v = values[:, layer, head].reshape(-1, HEAD_DIM // 2, 2)
            k = keys[:, layer, head].reshape(-1, HEAD_DIM // 2, 2)
            x = np.concatenate((v, np.ones((*v.shape[:2], 1))), axis=2)
            gram = np.einsum('tpd,tpe->pde', x, x)
            rhs = np.einsum('tpd,tpe->pde', x, k)
            ridge = 1e-4 * np.maximum(np.trace(gram, axis1=1, axis2=2) / 3, 1e-12)
            gram += ridge[:, None, None] * np.eye(3)
            coeff[layer, head] = np.linalg.solve(gram, rhs)
    return coeff


def approximate(values, coeff):
    out = np.empty_like(values)
    for layer in range(N_QSA):
        for head in range(N_KV_HEAD):
            v = values[:, layer, head].reshape(-1, HEAD_DIM // 2, 2)
            x = np.concatenate((v, np.ones((*v.shape[:2], 1))), axis=2)
            out[:, layer, head] = np.einsum('tpd,pde->tpe', x, coeff[layer, head]).reshape(-1, HEAD_DIM)
    return out


def rotate_neox(keys, positions, rope_base, inverse=False):
    """Apply the default unscaled NeoX RoPE to the first 64 K dimensions."""
    result = keys.copy()
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 1, 1, 1)
    pair = np.arange(N_ROT // 2, dtype=np.float64).reshape(1, 1, 1, -1)
    angle = pos * np.power(rope_base, -2 * pair / N_ROT)
    c, s = np.cos(angle), np.sin(angle)
    if inverse:
        s = -s
    a = keys[..., :N_ROT // 2]
    b = keys[..., N_ROT // 2:N_ROT]
    result[..., :N_ROT // 2] = a * c - b * s
    result[..., N_ROT // 2:N_ROT] = a * s + b * c
    return result


def fit_position_aware_ridge(train_v, train_k_raw, held_out_v):
    """Fit a per-head full V→unrotated-K map with train-only ridge selection."""
    out = np.empty_like(held_out_v)
    chosen = {}
    fractions = (0.001, 0.01, 0.1, 1.0, 10.0)

    def predict(x, y, z, strength):
        x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
        xc, yc, zc = x - x_mean, y - y_mean, z - x_mean
        gram = xc @ xc.T
        ridge = strength * max(float(np.trace(gram) / len(x)), 1e-12)
        return y_mean + (zc @ xc.T) @ np.linalg.solve(
            gram + ridge * np.eye(len(x)), yc)

    split = max(8, min(len(train_v) - 8, int(len(train_v) * 0.8)))
    for layer in range(N_QSA):
        for head in range(N_KV_HEAD):
            x = train_v[:, layer, head]
            y = train_k_raw[:, layer, head]
            validation = [
                (float(np.mean((predict(x[:split], y[:split], x[split:], strength) - y[split:]) ** 2)),
                 strength)
                for strength in fractions
            ]
            strength = min(validation)[1]
            chosen[str(strength)] = chosen.get(str(strength), 0) + 1
            out[:, layer, head] = predict(x, y, held_out_v[:, layer, head], strength)
    return out, chosen


def softmax(scores):
    e = np.exp(scores - np.max(scores))
    return e / np.sum(e)


def analyze(calibration, held_out, rope_base=1e7):
    train_k, train_v, train_positions, _ = read_kv(calibration)
    k, v, positions, counts = read_kv(held_out)
    q = read_queries(held_out, positions, counts)
    fitted = approximate(v, fit_pairs(train_v, train_k))
    unrotated = rotate_neox(train_k, train_positions, rope_base, inverse=True)
    position_aware = approximate(v, fit_pairs(train_v, unrotated))
    position_aware = rotate_neox(position_aware, positions, rope_base)
    ridge_raw, chosen = fit_position_aware_ridge(train_v, unrotated, v)
    ridge = rotate_neox(ridge_raw, positions, rope_base)
    proxies = {'copy_v': v, 'pair_map': fitted, 'position_aware_pair_map': position_aware,
               'position_aware_ridge': ridge}
    sums = {name: {'top1': 0, 'top5_overlap': 0.0, 'output_error_sq': 0.0,
                   'output_reference_sq': 0.0} for name in proxies}
    comparisons = 0
    for i in range(5, len(positions)):
        for layer in range(N_QSA):
            for head in range(N_HEAD):
                kv_head = head // (N_HEAD // N_KV_HEAD)
                query = q[i, layer, head]
                true_scores = k[:i, layer, kv_head] @ query / np.sqrt(HEAD_DIM)
                true_weights = softmax(true_scores)
                true_top = int(np.argmax(true_scores))
                true_top5 = set(np.argsort(true_scores)[-min(5, i):].tolist())
                rows_v = v[:i, layer, kv_head]
                true_output = true_weights @ rows_v
                for name, proxy in proxies.items():
                    pred_scores = proxy[:i, layer, kv_head] @ query / np.sqrt(HEAD_DIM)
                    pred_weights = softmax(pred_scores)
                    pred_output = pred_weights @ rows_v
                    metric = sums[name]
                    metric['top1'] += int(np.argmax(pred_scores) == true_top)
                    metric['top5_overlap'] += len(true_top5 & set(np.argsort(pred_scores)[-min(5, i):].tolist())) / len(true_top5)
                    metric['output_error_sq'] += float(np.sum((pred_output - true_output) ** 2))
                    metric['output_reference_sq'] += float(np.sum(true_output ** 2))
                comparisons += 1
    summary = {name: {'top1_agreement': data['top1'] / comparisons,
                      'mean_top5_overlap': data['top5_overlap'] / comparisons,
                      'attention_output_relative_l2': (data['output_error_sq'] / data['output_reference_sq']) ** 0.5}
               for name, data in sums.items()}
    return {'calibration_windows': len(train_k), 'held_out_windows': len(k),
            'rope_base': rope_base,
            'ridge_strength_counts': chosen,
            'comparisons': comparisons, 'summary': summary,
            'scope': 'subset of recorded generated-token keys only; not complete selected attention or model output'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('calibration', type=Path)
    parser.add_argument('held_out', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--rope-base', type=float, default=1e7,
                        help='unscaled NeoX RoPE frequency base used by this model')
    args = parser.parse_args()
    if not np.isfinite(args.rope_base) or args.rope_base <= 1:
        parser.error('--rope-base must be finite and above 1')
    result = analyze(args.calibration, args.held_out, args.rope_base)
    encoded = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.write_text(encoded)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
