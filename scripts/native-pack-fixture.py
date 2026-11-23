#!/usr/bin/env python3
"""Synthetic GGUF fixtures for the native pack smokes (imported by the smoke scripts as a module).

The independent Python pack oracle this file used to compare against (`tools/iq_pack.py` of the vendored Strata tree) is gone with the
tree (STRA-406); the pack bytes are covered by the Rust tests and the checked-in goldens.
"""
import struct


def string(s):
    b = s.encode()
    return struct.pack('<Q', len(b)) + b


def write_gguf(path, tensors, split=None, architecture='qwen4exp', tokenizer=True, extra_fields=()):
    fields = list(extra_fields)
    if architecture:
        fields.append(('general.architecture', 8, string(architecture)))
    if split is not None:
        fields += [('split.no', 2, struct.pack('<H', split[0])),
                   ('split.count', 2, struct.pack('<H', split[1])),
                   ('split.tensors.count', 5, struct.pack('<i', split[2]))]
    if tokenizer:
        fields += [(k, 8, string(v)) for k, v in [
            ('tokenizer.ggml.model', 'gpt2'), ('tokenizer.ggml.pre', 'qwen35'),
            ('tokenizer.chat_template', '{{ messages }}')]]
        for k, vals in [('tokenizer.ggml.tokens', ['a', 'b', 'ab', '<|im_end|>']),
                        ('tokenizer.ggml.merges', ['a b'])]:
            fields.append((k, 9, struct.pack('<IQ', 8, len(vals)) + b''.join(map(string, vals))))
        fields.append(('tokenizer.ggml.token_type', 9, struct.pack('<IQ4I', 4, 4, 1, 1, 1, 3)))
        fields.append(('tokenizer.ggml.eos_token_id', 4, struct.pack('<I', 3)))
    header = b'GGUF' + struct.pack('<IQQ', 3, len(tensors), len(fields))
    for k, kind, value in fields:
        header += string(k) + struct.pack('<I', kind) + value
    body = b''
    for name, dims, kind, raw in tensors:
        header += string(name) + struct.pack('<I', len(dims))
        header += struct.pack('<' + 'Q' * len(dims), *dims) + struct.pack('<IQ', kind, len(body))
        body += raw
        body += bytes(-len(body) % 32)
    header += bytes(-len(header) % 32)
    path.write_bytes(header + body)


def fixtures():
    # GGUF dimensions are fastest-first. Quantized expert bytes are opaque;
    # both packers preserve them in GGUF, and only derive per-role offsets.
    return [
        ('blk.0.ffn_gate_inp.weight', [256, 2], 0, struct.pack('<f', 1.5) * 512),
        ('blk.0.attn_q_norm.weight', [256], 30, struct.pack('<H', 0x3fc0) * 256),
        ('blk.0.attn_k_norm.weight', [256], 1, struct.pack('<e', -2.0) * 256),
        ('blk.1.ple_conv1d.weight', [2], 0, struct.pack('<2f', 1.5, -2.0)),
        ('unlisted_float.weight', [3], 1, struct.pack('<3e', 1, 2, 3)),
        ('token_embd.weight', [256, 2], 21, bytes(range(110)) * 2),
        ('blk.1.ple_key.weight', [256, 2], 8, bytes(range(34)) * 16),
        ('per_layer_token_embd.weight', [256, 2], 8, bytes(range(34)) * 16),
        *[(f'blk.0.ffn_{r}_exps.weight', [256, 256, 2], 21, bytes(range(110)) * 512)
          for r in ['gate', 'up', 'down']]]
