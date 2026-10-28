#!/usr/bin/env python3
"""Independent oracle of the golden vectors for the series evaluator (STRA-290) and the component classifier (STRA-313).

Leaf STRA-310 (S0.10t1), role SDET. Offline, stdlib only, Python >= 3.9. This file imports neither series_eval.py nor
component_class.py and shares no code with them: every expected value is computed here, from the stored inputs, with

  * fractions.Fraction (mean, variance, lag-1 autocorrelation, n_eff: exact rational arithmetic on the logs),
  * decimal.Decimal at 60 digits (ln of the exact quotient of the two stored binary floats, square roots),
  * a Student-t CDF integrated numerically (16-point Gauss-Legendre on panels of width 0.5) whose quantiles are
    cross-checked against published table values (t(0.975, df) for df = 1..60, for example t(0.975, 29) = 2.0452),
  * for the Pocock levels 0.0221 (three looks) and 0.0158 (five looks): a numerical integration of the group-sequential
    boundary-crossing probability, which must give an overall two-sided level of 0.05.

Commands (run from the repository root):

  gen_exact.py --check          recompute everything, compare with the stored files; prints `t(0.975,29)=2.0452 OK` and `differences: 0`
  gen_exact.py --write          rebuild series_cases.json and component_cases.json (the only writer of those files)
  gen_exact.py --list           one case name per line (series cases, then component and AC5 cases)
  gen_exact.py --check-basis    exit 0 iff every case carries a non-empty `basis`
  gen_exact.py --show NAME      print one case without its bulk input (the null simulation prints its acceptance threshold)

DEFINITIONS FIXED BY THIS FILE (the STRA-290 / STRA-313 bodies leave them open; the golden vectors decide, E8):
  l_i       ln(V_i / O_i) for wall_norm and ttft_sum (lower is better), ln(O_i / V_i) for decode_tps (higher is better);
            valid pairs only; n = number of valid pairs.
  r1        lag-1 autocorrelation, sum_{i<n} (l_i - m)(l_{i+1} - m) / sum_i (l_i - m)^2 (the standard acf estimator); 0 when sd = 0.
  n_eff     n (1 - r1) / (1 + r1) when r1 > 0, else n (no correction). dof = max(1, floor(n_eff - 1)) when r1 > 0, else n - 1.
  CI        mean +- t(1 - alpha/2, dof) * sd / sqrt(n_eff), sd the sample standard deviation (n - 1).
  mde       2.8 * sd / sqrt(n) (log-ratio units).
  EPS       1e-12: a bound within EPS of a threshold counts as ON the threshold (strict inequalities do not hold). This is what
            makes the sd = 0 boundary cases (CI bound exactly 0 and exactly ln 0.99) well defined in floating point.
  verdicts  strict (wall_norm): PASS lo > 0; SLOWER hi < 0; TIE contains 0 and inside [ln 0.99, ln 1.01]; else INCONCLUSIVE.
            non-negative (ttft_sum, decode_tps): PASS lo > ln 0.99; SLOWER hi < ln 0.99; else INCONCLUSIVE.
  series    n < N: SCREENING (interim SLOWER exit at --look K: 12 pairs / 24 pairs, two-sided level 0.0221, FAILED); n == N: any
            SLOWER FAILED, all PASS MET, else NOT_MET. Mixed ours_build_id or cache_state in the pairs: exit 2.
"""
import argparse
import json
import math
import os
import sys
from decimal import Decimal, getcontext
from fractions import Fraction
from statistics import NormalDist

getcontext().prec = 60

HERE = os.path.dirname(os.path.abspath(__file__))
SERIES_FILE = os.path.join(HERE, "series_cases.json")
COMPONENT_FILE = os.path.join(HERE, "component_cases.json")

EPS = Decimal("1e-12")
LN099 = Decimal("0.99").ln()
LN101 = Decimal("1.01").ln()
SHIFT = Decimal("2e-6")  # robustness shift for the verdict margins (4x the test tolerance on CI bounds)
ALPHA_FINAL = 0.05
ALPHA_SERIES_LOOK = 0.0221  # Pocock, three looks (pairs 12, 24, 30 of N = 30)
ALPHA_AC5_LOOK = 0.0158  # Pocock, five looks (pairs 6, 12, 18, 24, 30)
MAX_FALSE_SLOWER_RATE = 0.05

METRICS = ["wall_norm", "ttft_sum", "decode_tps"]
STRICT_METRIC = "wall_norm"
ROWS = ["vanilla_default", "vanilla_noskip"]
ARMS = ["ours"] + ROWS
BUILD_ID = "golden-synthetic-build-A"
CACHE_STATE = "WARM-OS/EMPTY-ENGINE"
SCHEDULE_HASH = "golden-synthetic-schedule-0001"

TOLERANCES = {"n": 0, "mean_l": 1e-12, "ci_lo": 5e-7, "ci_hi": 5e-7, "r1": 1e-9, "n_eff": 1e-6, "mde": 1e-9}


class BuildError(Exception):
    pass


# --------------------------------------------------------------------------------------------------------------------
# Student-t by numerical integration, cross-checked against published tables
# --------------------------------------------------------------------------------------------------------------------

def _gauss_legendre(n):
    xs, ws = [], []
    for i in range(1, n // 2 + 1):
        x = math.cos(math.pi * (i - 0.25) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1.0)
            dx = p1 / dp
            x -= dx
            if abs(dx) < 1e-16:
                break
        p0, p1 = 1.0, x
        for k in range(2, n + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        dp = n * (x * p1 - p0) / (x * x - 1.0)
        w = 2.0 / ((1.0 - x * x) * dp * dp)
        xs += [x, -x]
        ws += [w, w]
    return xs, ws


GL_X, GL_W = _gauss_legendre(16)


def t_pdf(x, df):
    c = math.lgamma((df + 1) / 2.0) - math.lgamma(df / 2.0) - 0.5 * math.log(df * math.pi)
    return math.exp(c - (df + 1) / 2.0 * math.log1p(x * x / df))


def t_cdf(x, df):
    """P(T <= x) = 1/2 + integral_0^x pdf (x >= 0), by Gauss-Legendre panels of width <= 0.5."""
    if x < 0:
        return 1.0 - t_cdf(-x, df)
    panels = max(1, int(math.ceil(x / 0.5)))
    h = x / panels
    total = 0.0
    for k in range(panels):
        mid = k * h + h / 2.0
        for xi, wi in zip(GL_X, GL_W):
            total += wi * t_pdf(mid + xi * h / 2.0, df)
    return 0.5 + total * h / 2.0


_TQ = {}


def t_quantile(p, df):
    """Quantile of Student's t for p in (0.5, 1): Newton's method on the integrated CDF, started from the normal quantile
    (the CDF is concave on x > 0, so the iteration approaches the root monotonically from the left)."""
    key = (round(p, 12), df)
    if key in _TQ:
        return _TQ[key]
    q = NormalDist().inv_cdf(p)
    for _ in range(200):
        step = (t_cdf(q, df) - p) / t_pdf(q, df)
        q -= step
        if abs(step) < 1e-13 * max(1.0, abs(q)):
            break
    _TQ[key] = q
    return q


def crit(alpha, dof):
    return t_quantile(1.0 - alpha / 2.0, dof)


# Published two-sided 5 percent table, t(0.975, df). Three decimals everywhere (standard printed table); five rows are quoted
# to four decimals from the NIST/e-Handbook table. Source: Student's t table, upper critical values, p = 0.975.
T975_3DP = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
    31: 2.040, 32: 2.037, 33: 2.035, 34: 2.032, 35: 2.030, 36: 2.028, 37: 2.026, 38: 2.024, 39: 2.023, 40: 2.021,
    41: 2.020, 42: 2.018, 43: 2.017, 44: 2.015, 45: 2.014, 46: 2.013, 47: 2.012, 48: 2.011, 49: 2.010, 50: 2.009,
    51: 2.008, 52: 2.007, 53: 2.006, 54: 2.005, 55: 2.004, 56: 2.003, 57: 2.002, 58: 2.002, 59: 2.001, 60: 2.000,
}
T975_4DP = {1: 12.7062, 2: 4.3027, 5: 2.5706, 10: 2.2281, 20: 2.0860, 29: 2.0452, 30: 2.0423, 40: 2.0211, 60: 2.0003}
# Other upper quantiles from the same published table (three decimals): (p, df) -> value; the Pocock levels 0.0221 and
# 0.0158 two-sided correspond to p = 0.98895 and p = 0.9921, between the rows p = 0.975 and p = 0.99 / 0.995 below.
T_OTHER_3DP = {
    (0.99, 10): 2.764, (0.99, 11): 2.718, (0.99, 12): 2.681, (0.99, 20): 2.528, (0.99, 29): 2.462, (0.99, 30): 2.457,
    (0.995, 10): 3.169, (0.995, 11): 3.106, (0.995, 12): 3.055, (0.995, 20): 2.845, (0.995, 29): 2.756, (0.995, 30): 2.750,
}


def check_tables():
    bad = []
    count = 0
    for df, ref in sorted(T975_3DP.items()):
        count += 1
        got = t_quantile(0.975, df)
        if abs(got - ref) > 5.01e-4:
            bad.append("t(0.975,%d): integrated %.6f vs table %.3f" % (df, got, ref))
    for df, ref in sorted(T975_4DP.items()):
        count += 1
        got = t_quantile(0.975, df)
        if abs(got - ref) > 5e-5:
            bad.append("t(0.975,%d): integrated %.6f vs table %.4f (4 decimals)" % (df, got, ref))
    for (p, df), ref in sorted(T_OTHER_3DP.items()):
        count += 1
        got = t_quantile(p, df)
        if abs(got - ref) > 5.01e-4:
            bad.append("t(%s,%d): integrated %.6f vs table %.3f" % (p, df, got, ref))
    return count, bad


# --------------------------------------------------------------------------------------------------------------------
# Pocock levels: group-sequential boundary-crossing probability, numerically integrated
# --------------------------------------------------------------------------------------------------------------------

def pocock_overall_level(looks, level, grid=700):
    """Overall two-sided type I error of `looks` equally spaced looks, each at the nominal two-sided `level` (normal
    approximation, independent increments). S_k ~ sum of k standard normals; continue while |S_k| <= c sqrt(k)."""
    c = NormalDist().inv_cdf(1.0 - level / 2.0)
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)

    def grid_for(k):
        half = c * math.sqrt(k)
        h = 2.0 * half / grid
        return [-half + (i + 0.5) * h for i in range(grid)], h

    pts, h = grid_for(1)
    dens = [inv_sqrt_2pi * math.exp(-0.5 * s * s) for s in pts]
    for k in range(1, looks):
        new_pts, new_h = grid_for(k + 1)
        new_dens = []
        for s2 in new_pts:
            acc = 0.0
            for s1, g in zip(pts, dens):
                d = s2 - s1
                acc += g * math.exp(-0.5 * d * d)
            new_dens.append(acc * inv_sqrt_2pi * h)
        pts, h, dens = new_pts, new_h, new_dens
    stay = sum(dens) * h
    return 1.0 - stay, c


def check_pocock():
    lines, bad = [], []
    for looks, level in ((3, ALPHA_SERIES_LOOK), (5, ALPHA_AC5_LOOK)):
        overall, c = pocock_overall_level(looks, level)
        ok = abs(overall - 0.05) <= 1.5e-3
        lines.append("pocock looks=%d level=%.4f c=%.4f overall=%.4f %s" % (looks, level, c, overall, "OK" if ok else "FAIL"))
        if not ok:
            bad.append(lines[-1])
    return lines, bad


# --------------------------------------------------------------------------------------------------------------------
# Exact statistics
# --------------------------------------------------------------------------------------------------------------------

def D(fr):
    fr = Fraction(fr)
    return Decimal(fr.numerator) / Decimal(fr.denominator)


def dln_ratio(a, b):
    """ln(a / b) of the exact quotient of two stored binary floats, 60 digits."""
    q = Fraction(a) / Fraction(b)
    return (Decimal(q.numerator) / Decimal(q.denominator)).ln()


def exact_stats(ls, alpha):
    """ls: list of Decimal log ratios. Returns the exact quantities of the rules (Decimal unless noted)."""
    n = len(ls)
    fr = [Fraction(x) for x in ls]
    mean = sum(fr, Fraction(0)) / n
    dev = [x - mean for x in fr]
    ss = sum((d * d for d in dev), Fraction(0))
    var = ss / (n - 1)
    sd = D(var).sqrt() if var > 0 else Decimal(0)
    if ss > 0:
        r = sum((dev[i] * dev[i + 1] for i in range(n - 1)), Fraction(0)) / ss
    else:
        r = Fraction(0)
    corrected = r > 0
    if corrected:
        n_eff = Fraction(n) * (1 - r) / (1 + r)
        dof = max(1, math.floor(n_eff - 1))
    else:
        n_eff = Fraction(n)
        dof = n - 1
    t = crit(alpha, dof)
    se = sd / D(n_eff).sqrt()
    half = Decimal(t) * se
    mean_d = D(mean)
    return {
        "n": n, "mean": mean_d, "sd": sd, "r1": r, "corrected": corrected, "n_eff": n_eff, "dof": dof, "t": t,
        "lo": mean_d - half, "hi": mean_d + half, "mde": Decimal("2.8") * sd / Decimal(n).sqrt(),
    }


def verdict_strict(lo, hi):
    if lo > EPS:
        return "PASS"
    if hi < -EPS:
        return "SLOWER"
    if lo >= LN099 - EPS and hi <= LN101 + EPS:
        return "TIE"
    return "INCONCLUSIVE"


def verdict_nonneg(lo, hi):
    if lo > LN099 + EPS:
        return "PASS"
    if hi < LN099 - EPS:
        return "SLOWER"
    return "INCONCLUSIVE"


def metric_verdict(metric, lo, hi):
    return verdict_strict(lo, hi) if metric == STRICT_METRIC else verdict_nonneg(lo, hi)


def class_of(lo, hi):
    """AC10 class of a component cell (STRA-313)."""
    if lo > EPS:
        return "FASTER"
    if hi < -EPS:
        return "SLOWER"
    if lo >= LN099 - EPS and hi <= LN101 + EPS:
        return "EQUAL"
    return "INCONCLUSIVE"


def assert_robust(label, fn, lo, hi, boundary):
    """The verdict must not change when both bounds move by +-SHIFT, unless a bound sits on a threshold on purpose."""
    base = fn(lo, hi)
    near = [abs(b - t) < Decimal("1e-9") for b in (lo, hi) for t in (Decimal(0), LN099, LN101)]
    if any(near):
        if not boundary:
            raise BuildError("%s: a bound lies on a threshold but the case is not a declared boundary case" % label)
        return base
    for s in (SHIFT, -SHIFT):
        if fn(lo + s, hi + s) != base:
            raise BuildError("%s: verdict %s is not robust to a %s shift of the bounds" % (label, base, s))
    return base


# float helpers for the generator's searches (not used for stored expected values)

def r1_float(xs):
    n = len(xs)
    m = sum(xs) / n
    ss = sum((x - m) ** 2 for x in xs)
    if ss == 0:
        return 0.0
    return sum((xs[i] - m) * (xs[i + 1] - m) for i in range(n - 1)) / ss


def ci_float(xs, alpha):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    r = r1_float(xs)
    if r > 0:
        n_eff = n * (1 - r) / (1 + r)
        dof = max(1, math.floor(n_eff - 1))
    else:
        n_eff, dof = float(n), n - 1
    half = crit(alpha, dof) * sd / math.sqrt(n_eff)
    return m, m - half, m + half


# --------------------------------------------------------------------------------------------------------------------
# Deterministic synthetic data (own LCG: the output does not depend on the Python version)
# --------------------------------------------------------------------------------------------------------------------

MASK = (1 << 64) - 1


class Lcg(object):
    def __init__(self, seed):
        self.s = (seed * 2862933555777941757 + 3037000493) & MASK

    def u(self):
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) & MASK
        return (self.s >> 11) / float(1 << 53)


def standardize(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return [(x - m) / sd for x in xs]


def zpattern(n, kind, seed0):
    """Zero-mean, unit-sample-sd pattern with a required sign of the lag-1 autocorrelation:
    neg: r1 <= -0.05 (no n_eff correction); pos: 0.35 <= r1 <= 0.60 and frac(n_eff - 1) in [0.55, 0.95] (correction, floor != round);
    ramp: a linear trend (r1 = 0.9 for n = 30)."""
    if kind == "ramp":
        return standardize([float(i) for i in range(n)]), 0
    for seed in range(seed0, seed0 + 200000):
        rng = Lcg(seed)
        if kind == "neg":
            xs = [rng.u() - 0.5 for _ in range(n)]
        elif kind == "pos":
            x, xs = 0.0, []
            for _ in range(n):
                x = 0.6 * x + (sum(rng.u() for _ in range(12)) - 6.0)
                xs.append(x)
        else:
            raise BuildError("unknown pattern kind %s" % kind)
        z = standardize(xs)
        r = r1_float(z)
        if kind == "neg" and r <= -0.05:
            return z, seed
        if kind == "pos" and 0.35 <= r <= 0.60:
            frac = (n * (1 - r) / (1 + r) - 1) % 1.0
            if 0.55 <= frac <= 0.95:
                return z, seed
    raise BuildError("no %s pattern found for n=%d from seed %d" % (kind, n, seed0))


def find_pattern(n, kind, seed0, predicate):
    seed = seed0
    for _ in range(200000):
        z, seed = zpattern(n, kind, seed)
        if predicate(z):
            return z, seed
        seed += 1
    raise BuildError("no pattern satisfies the predicate (n=%d kind=%s from %d)" % (n, kind, seed0))


def lvals(z, mean, sd):
    return [mean + sd * x for x in z]


# --------------------------------------------------------------------------------------------------------------------
# Series fixtures (INTERFACE v1 of STRA-290 plus the pair-level ours_build_id / cache_state the mixed-series cases need)
# --------------------------------------------------------------------------------------------------------------------

BASE_O = {"wall_norm": (70.0, 6.0), "ttft_sum": (55.0, 5.0), "decode_tps": (105.0, 4.0)}
PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]


def _positions(i, coincide):
    if coincide:
        order = ["ours", "vanilla_default"] if i % 2 == 0 else ["vanilla_default", "ours"]
    else:
        order = [ARMS[k] for k in PERMS[i % 6]]
    position = dict((a, order.index(a)) for a in order)
    predecessor = dict((a, order[order.index(a) - 1] if order.index(a) > 0 else None) for a in order)
    return position, predecessor


def build_series(cols, valid, N=30, coincide=False, consts=None, seed=1, build_ids=None, cache_states=None):
    """cols: {(metric, row): [l_i]} one value per listed pair (valid or not); valid: [bool]; consts: {(metric, row): (O, V)}
    overriding that column for every pair. Values are rounded to 5 decimals; the stored floats ARE the input of the oracle."""
    rows = ["vanilla_default"] if coincide else list(ROWS)
    pairs = []
    consts = consts or {}
    for i, ok in enumerate(valid):
        rng = Lcg(seed * 7919 + i)
        arms = dict((a, {}) for a in (["ours"] + rows))
        for m in METRICS:
            base, spread = BASE_O[m]
            o = round(base + spread * (2.0 * rng.u() - 1.0), 5)
            arms["ours"][m] = o
            for row in rows:
                if (m, row) in consts:
                    arms["ours"][m] = consts[(m, row)][0]
                    arms[row][m] = consts[(m, row)][1]
                    continue
                l = cols[(m, row)][i]
                arms[row][m] = round(o * math.exp(-l if m == "decode_tps" else l), 5)
        position, predecessor = _positions(i, coincide)
        pairs.append({
            "pair": i + 1, "valid": bool(ok), "reasons": [] if ok else ["POWER"],
            "ours_build_id": (build_ids or {}).get(i, BUILD_ID), "cache_state": (cache_states or {}).get(i, CACHE_STATE),
            "position": position, "predecessor": predecessor, "arms": arms,
        })
    # the oracle reads consts from the first pair of arms["ours"]; a constant column has the same O in every pair
    return {
        "machine": "server", "ours_build_id": BUILD_ID, "cache_state": CACHE_STATE, "schedule_hash": SCHEDULE_HASH,
        "N": N, "rows_coincide": bool(coincide), "pairs": pairs,
    }


def series_ls(series, metric, row):
    out = []
    for p in series["pairs"]:
        if not p["valid"]:
            continue
        o, v = p["arms"]["ours"][metric], p["arms"][row][metric]
        out.append(dln_ratio(o, v) if metric == "decode_tps" else dln_ratio(v, o))
    return out


def series_rows(series):
    return ["vanilla_default"] if series["rows_coincide"] else list(ROWS)


def scale_series(series, factor):
    out = json.loads(json.dumps(series))
    for p in out["pairs"]:
        for a in p["arms"].values():
            for m in a:
                a[m] = round(a[m] * factor, 5)
    return out


def permute_series(series, order):
    out = json.loads(json.dumps(series))
    out["pairs"] = [out["pairs"][k] for k in order]
    return out


def eval_series_final(series, boundary=False, label=""):
    """Expected output of the final evaluation (n valid pairs, CI at 95 percent) for every metric and row."""
    n_valid = sum(1 for p in series["pairs"] if p["valid"])
    final = n_valid >= series["N"]
    metrics, verdicts = {}, []
    for m in METRICS:
        metrics[m] = {}
        for row in series_rows(series):
            ls = series_ls(series, m, row)
            st = exact_stats(ls, ALPHA_FINAL)
            entry = {"n": st["n"], "mean_l": float(st["mean"]), "ci_lo": float(st["lo"]), "ci_hi": float(st["hi"]),
                     "mde": float(st["mde"])}
            if not final:
                for k in ("mde",):
                    entry.pop(k, None)
            if final and st["sd"] > 0:
                entry["r1"] = float(D(st["r1"]))
                if st["corrected"]:
                    entry["n_eff"] = float(D(st["n_eff"]))
            if final:
                v = assert_robust("%s %s/%s" % (label, m, row), lambda lo, hi, m=m: metric_verdict(m, lo, hi),
                                  st["lo"], st["hi"], boundary)
                entry["verdict"] = v
                verdicts.append(v)
            metrics[m][row] = entry
    if final:
        sv = "FAILED" if "SLOWER" in verdicts else ("MET" if all(v == "PASS" for v in verdicts) else "NOT_MET")
    else:
        sv = "SCREENING"
    return {"exit": 0, "series_verdict": sv, "rows": series_rows(series), "metrics": metrics}


def interim_alpha_ok(series, metric, row, alpha, want_slower, margin=True):
    """True when the SLOWER test (upper CI bound below the rule threshold) at two-sided level alpha gives want_slower."""
    ls = [float(x) for x in series_ls(series, metric, row)]
    _, lo, hi = ci_float(ls, alpha)
    thr = 0.0 if metric == STRICT_METRIC else float(LN099)
    slower = hi < thr
    if margin and abs(hi - thr) < 5e-5:
        return False
    return slower == want_slower


# --------------------------------------------------------------------------------------------------------------------
# Series cases
# --------------------------------------------------------------------------------------------------------------------

GOOD = {"wall_norm": (0.060, 0.020), "ttft_sum": (0.050, 0.020), "decode_tps": (0.040, 0.015)}
TOLERANCE_NOTE = ("numeric tolerances in the test: mean_l 1e-12, ci 5e-7 (a t quantile off by 1e-4 relative fails), r1 1e-9, "
                  "n_eff 1e-6, mde 1e-9; verdict thresholds are tested with EPS = 1e-12")
METHOD_NOTE = ("Method: l_i = ln of the exact quotient of the stored floats (Fraction, Decimal 60 digits); mean, sample variance, "
               "lag-1 acf and n_eff as exact Fractions; sd by Decimal sqrt; t quantile by the integrated Student-t CDF, "
               "agreeing with the published table (t(0.975,29)=2.0452, t(0.975,10)=2.2281, ...); CI = mean +- t sd / sqrt(n_eff).")


def cols_from(z, params, rows=None, row_factor=None):
    rows = rows or ROWS
    out = {}
    for m in METRICS:
        mean, sd = params[m]
        for k, row in enumerate(rows):
            f = 1.0 if (row == "vanilla_default" or row_factor is None) else row_factor
            out[(m, row)] = lvals(z, mean * f, sd)
    return out


def tcite(alpha, dof):
    p = 1.0 - alpha / 2.0
    if alpha == ALPHA_FINAL and dof in T975_4DP:
        return "t(0.975,%d)=%.4f (published table)" % (dof, T975_4DP[dof])
    if alpha == ALPHA_FINAL and dof in T975_3DP:
        return "t(0.975,%d)=%.3f (published table)" % (dof, T975_3DP[dof])
    return "t(%.5f,%d)=%.5f (integrated Student-t CDF; same integrator reproduces the published t(0.975,df) table)" % (p, dof, t_quantile(p, dof))


def series_case(name, rationale, series, argv=None, expected=None, extra=None, boundary=False, variants=None):
    exp = expected if expected is not None else eval_series_final(series, boundary, name)
    if extra:
        exp.update(extra)
    case = {"name": name, "basis": rationale + " " + METHOD_NOTE + " " + TOLERANCE_NOTE, "argv": list(argv or []), "expected": exp,
            "series": series}
    if variants:
        case.update(variants)
    return case


def all_valid(n):
    return [True] * n


def build_series_cases():
    cases = []

    # 1. all l_i = 0
    z, _ = zpattern(30, "neg", 11)
    zero = dict(((m, r), [0.0] * 30) for m in METRICS for r in ROWS)
    s = build_series(zero, all_valid(30), seed=1)
    cases.append(series_case(
        "all_zero_l",
        "Every V_i equals O_i, so every l_i = ln 1 = 0 exactly, mean = 0 (Fraction 0), sd = 0, CI = [0, 0]. Strict rule (wall_norm): "
        "lower bound 0 is not > 0, CI contains 0 and lies inside [ln 0.99, ln 1.01] -> TIE. Non-negative rule (ttft_sum, decode_tps): "
        "0 > ln 0.99 = -0.0100503 -> PASS. Series: TIE is not a PASS -> NOT_MET.", s, boundary=True))

    # 2. CI bound exactly 0 with sd = 0 on wall_norm only
    zg, _ = zpattern(30, "neg", 23)
    cols = cols_from(zg, GOOD)
    for r in ROWS:
        cols[("wall_norm", r)] = [0.0] * 30
    s = build_series(cols, all_valid(30), seed=2)
    cases.append(series_case(
        "ci_bound_exactly_zero",
        "wall_norm has V_i = O_i in every pair (sd = 0, CI = [0, 0], lower bound exactly 0): strict rule needs lower bound > 0 -> TIE, not "
        "PASS. ttft_sum and decode_tps are clear PASS. The series is NOT_MET only because of the exact boundary.", s, boundary=True))

    # 3. CI bound exactly ln(0.99), sd = 0 (ttft_sum V/O = 99/100)
    cols = cols_from(zg, GOOD)
    consts = {}
    for r in ROWS:
        consts[("ttft_sum", r)] = (100.0, 99.0)
    s = build_series(cols, all_valid(30), consts=consts, seed=3)
    cases.append(series_case(
        "ci_bound_exactly_ln099",
        "ttft_sum: O = 100, V = 99 in every pair, l = ln(99/100) = ln 0.99 (sd = 0, CI = [ln 0.99, ln 0.99]). Non-negative rule: "
        "lower bound must be > ln 0.99 for PASS (it is equal), upper bound must be < ln 0.99 for SLOWER (it is equal) -> INCONCLUSIVE. "
        "Series NOT_MET.", s, boundary=True))

    # 4./5. just inside / just outside ln(0.99)
    for name, v, word in (("ci_bound_just_inside_ln099", 9901.0, "0.9901"), ("ci_bound_just_outside_ln099", 9899.0, "0.9899")):
        consts = dict((("ttft_sum", r), (10000.0, v)) for r in ROWS)
        s = build_series(cols_from(zg, GOOD), all_valid(30), consts=consts, seed=4)
        verb = ("lower bound ln(%s) = %.7f > ln 0.99 = -0.0100503 -> PASS (ours is 0.99 percent slower, inside the 1 percent margin); series MET"
                % (word, math.log(float(word))) if "inside" in name else
                "upper bound ln(%s) = %.7f < ln 0.99 -> SLOWER; series FAILED" % (word, math.log(float(word))))
        cases.append(series_case(name, "ttft_sum V/O = %s in every pair (sd = 0): %s." % (word, verb), s))

    # 6./7. N = 29 valid (one listed pair invalid) versus N = 30
    z30, _ = zpattern(30, "neg", 31)
    cols = cols_from(z30, GOOD)
    s29 = build_series(cols, [True] * 29 + [False], seed=5)
    cases.append(series_case(
        "n29_screening",
        "30 pairs are listed but pair 30 is invalid, so 29 valid pairs < N = 30: series_verdict SCREENING (E6), the output carries N, mean and "
        "the 95 percent CI, and no PASS or TIE token anywhere (grep -c PASS prints 0).", s29,
        extra={"forbidden_tokens": ["PASS", "TIE"]}))
    s30 = build_series(cols, all_valid(30), seed=5)
    cases.append(series_case(
        "n30_final_verdict",
        "The same 30 pairs as n29_screening with pair 30 valid: N = 30, final verdict. All six (metric, row) 95 percent CIs lie above their "
        "thresholds -> every verdict PASS -> MET.", s30))

    # 8./9. mixed build ids / WARM with COLD
    s = build_series(cols, all_valid(30), seed=5, build_ids={16: "golden-synthetic-build-B"})
    cases.append(series_case(
        "mixed_build_ids",
        "Pair 17 carries ours_build_id golden-synthetic-build-B, the others golden-synthetic-build-A: pairs of two builds are never pooled "
        "(E1, E6) -> REFUSED, exit code 2, the message names ours_build_id.",
        s, expected={"exit": 2, "mention": "ours_build_id"}))
    s = build_series(cols, all_valid(30), seed=5, cache_states={16: "COLD"})
    cases.append(series_case(
        "mixed_warm_cold",
        "Pair 17 has cache_state COLD, the others WARM-OS/EMPTY-ENGINE: cold and warm are never pooled (Gate D) -> REFUSED, exit code 2, "
        "the message names cache_state.", s, expected={"exit": 2, "mention": "cache_state"}))

    # 10. permutation invariance (r1 <= -0.05 in both orders so n_eff plays no role)
    zp, _ = zpattern(30, "neg", 41)
    params = {"wall_norm": (0.012, 0.020), "ttft_sum": (0.030, 0.020), "decode_tps": (0.020, 0.015)}
    cols_p = cols_from(zp, params)
    base_s = build_series(cols_p, all_valid(30), seed=6)
    for shuffle_seed in range(77, 100000):
        rng = Lcg(shuffle_seed)
        order = list(range(30))
        for k in range(29, 0, -1):
            j = int(rng.u() * (k + 1))
            order[k], order[j] = order[j], order[k]
        shuf = permute_series(base_s, order)
        if order != sorted(order) and all(r1_float([float(x) for x in series_ls(shuf, m, r)]) <= -0.05 for m in METRICS for r in ROWS):
            break
    else:
        raise BuildError("permutation_invariance: no shuffle with r1 <= -0.05")
    e1 = eval_series_final(base_s, False, "permutation_invariance")
    e2 = eval_series_final(shuf, False, "permutation_invariance_shuffled")
    for m in METRICS:
        for r in ROWS:
            for k in ("mean_l", "ci_lo", "ci_hi", "mde"):
                if abs(e1["metrics"][m][r][k] - e2["metrics"][m][r][k]) > 1e-9 or e1["metrics"][m][r]["verdict"] != e2["metrics"][m][r]["verdict"]:
                    raise BuildError("permutation_invariance: expected values differ between orders")
    # r1 depends on the order: it is stored per variant, so only order-invariant fields are compared
    for m in METRICS:
        for r in ROWS:
            e1["metrics"][m][r].pop("r1", None)
    cases.append(series_case(
        "permutation_invariance",
        "The same 30 pairs in two different orders (series and series_b, a fixed Fisher-Yates shuffle) give the same n, mean, CI, mde and "
        "verdict because r1 <= -0.05 in both orders (no n_eff correction); r1 itself depends on the order and is not compared.",
        base_s, expected=e1, variants={"series_b": shuf, "series_b_label": "shuffled order"}))

    # 11. unit scale invariance (times x 1000)
    base_u = build_series(cols_from(zp, params), all_valid(30), seed=7)
    scaled = scale_series(base_u, 1000.0)
    e1 = eval_series_final(base_u, False, "unit_scale_invariance")
    e2 = eval_series_final(scaled, False, "unit_scale_invariance_x1000")
    for m in METRICS:
        for r in ROWS:
            for k in ("mean_l", "ci_lo", "ci_hi", "mde"):
                if abs(e1["metrics"][m][r][k] - e2["metrics"][m][r][k]) > 1e-8:
                    raise BuildError("unit_scale_invariance: expected values differ between scales")
            if e1["metrics"][m][r]["verdict"] != e2["metrics"][m][r]["verdict"]:
                raise BuildError("unit_scale_invariance: verdicts differ between scales")
    cases.append(series_case(
        "unit_scale_invariance",
        "Every time and rate value multiplied by 1000 (series_b): l_i are ratios, so n, mean, CI, mde and verdict are unchanged within "
        "1e-8 (the oracle checks that the two recomputed expectations agree).",
        base_u, expected=e1, variants={"series_b": scaled, "series_b_label": "all values x 1000"}))

    # 12. clear PASS, clear SLOWER, TIE, INCONCLUSIVE
    zc, _ = zpattern(30, "neg", 51)
    s = build_series(cols_from(zc, GOOD, row_factor=0.8), all_valid(30), seed=8)
    cases.append(series_case("clear_pass", "Means 6.2/5.1/4.1 percent with sd about 2 percent over 30 pairs: all six 95 percent CIs clear their thresholds -> PASS everywhere, MET. "
                             "Both vanilla rows are evaluated and reported (two blocks per metric).", s))
    p = dict(GOOD)
    p["wall_norm"] = (-0.050, 0.020)
    s = build_series(cols_from(zc, p), all_valid(30), seed=9)
    cases.append(series_case("clear_slower", "wall_norm mean l = -0.05 (ours 5 percent slower), sd 0.02: CI upper bound about -0.0425 < 0 -> SLOWER on both rows; the series is FAILED.", s))
    p = dict(GOOD)
    p["wall_norm"] = (0.002, 0.010)
    s = build_series(cols_from(zc, p), all_valid(30), seed=10)
    cases.append(series_case("tie", "wall_norm mean 0.2 percent, sd 1 percent: CI about [-0.17, 0.57] percent contains 0 and lies inside +-1 percent -> TIE (strict rule), not a PASS: NOT_MET.", s))
    p = dict(GOOD)
    p["wall_norm"] = (0.010, 0.040)
    s = build_series(cols_from(zc, p), all_valid(30), seed=11)
    cases.append(series_case("inconclusive", "wall_norm mean 1 percent, sd 4 percent: CI about [-0.49, 2.49] percent contains 0 and is wider than +-1 percent -> INCONCLUSIVE (never SLOWER, never PASS): NOT_MET.", s))

    # 13. metric directions
    p = dict(GOOD)
    p["decode_tps"] = (-0.030, 0.010)
    s = build_series(cols_from(zc, p), all_valid(30), seed=12)
    cases.append(series_case("decode_direction_higher_is_better", "decode_tps: l_i = ln(O_i/V_i) because higher is better; ours decodes 3 percent slower (l about -0.03, sd 0.01), "
                             "upper bound about -0.0263 < ln 0.99 = -0.01005 -> SLOWER; wall_norm and ttft_sum PASS; series FAILED.", s))
    p = dict(GOOD)
    p["ttft_sum"] = (-0.030, 0.010)
    s = build_series(cols_from(zc, p), all_valid(30), seed=13)
    cases.append(series_case("ttft_direction_lower_is_better", "ttft_sum: l_i = ln(V_i/O_i) because lower is better; ours TTFT is 3 percent higher (l about -0.03, sd 0.01) -> SLOWER; series FAILED.", s))

    # 14. both vanilla rows are required
    cols = cols_from(zc, GOOD)
    cols[("wall_norm", "vanilla_noskip")] = lvals(zc, 0.002, 0.010)
    s = build_series(cols, all_valid(30), seed=14)
    cases.append(series_case("both_rows_required_noskip_tie", "wall_norm is a clear PASS against vanilla_default but a TIE (mean 0.2 percent, sd 1 percent) against vanilla_noskip: the full rule must hold against each row (E4) -> NOT_MET.", s))
    cols = cols_from(zc, GOOD)
    cols[("wall_norm", "vanilla_noskip")] = lvals(zc, -0.040, 0.015)
    s = build_series(cols, all_valid(30), seed=15)
    cases.append(series_case("both_rows_required_noskip_slower", "wall_norm PASS against vanilla_default but SLOWER (mean -4 percent) against vanilla_noskip -> the series is FAILED even though row (a) passes.", s))

    # 15. noninferiority and any margin
    p = dict(GOOD)
    p["ttft_sum"] = (-0.004, 0.003)
    s = build_series(cols_from(zc, p), all_valid(30), seed=16)
    cases.append(series_case("nonneg_noninferiority_pass", "ttft_sum mean l = -0.4 percent (ours slightly worse) with sd 0.3 percent: lower bound about -0.51 percent > ln 0.99 = -1.005 percent -> PASS "
                             "(non-inferiority at 1 percent); the other metrics pass: MET.", s))
    p = dict(GOOD)
    p["wall_norm"] = (0.003, 0.002)
    s = build_series(cols_from(zc, p), all_valid(30), seed=17)
    cases.append(series_case("any_margin_pass", "wall_norm mean l = +0.3 percent, sd 0.2 percent: lower bound about +0.23 percent > 0 -> strict PASS for a gain far below 1 percent (the owner's 'any margin'); MET.", s))
    p = dict(GOOD)
    p["wall_norm"] = (0.050, 0.040)
    zn, _ = find_pattern(30, "neg", 61, lambda zz: sum(1 for x in zz if 0.05 + 0.04 * x <= 0) >= 3)
    s = build_series(cols_from(zn, p), all_valid(30), seed=18)
    neg = sum(1 for x in zn if 0.05 + 0.04 * x <= 0)
    cases.append(series_case("no_every_pair_condition", "wall_norm mean l = +5 percent, sd 4 percent, and %d of the 30 pairs have l_i <= 0: there is no pair-level condition, the CI lower bound "
                             "(about +3.5 percent) decides -> PASS; MET." % neg, s))

    # 16. lag-1 autocorrelation and n_eff
    zpos, _ = zpattern(30, "pos", 71)
    pa = {"wall_norm": (0.010, 0.020), "ttft_sum": (0.080, 0.020), "decode_tps": (0.080, 0.020)}
    s = build_series(cols_from(zpos, pa), all_valid(30), seed=19)
    ex = eval_series_final(s, False, "autocorr_neff_correction")
    st = exact_stats(series_ls(s, "wall_norm", "vanilla_default"), ALPHA_FINAL)
    naive_lo = float(st["mean"]) - crit(ALPHA_FINAL, 29) * float(st["sd"]) / math.sqrt(30)
    if not (st["corrected"] and naive_lo > 0 and ex["metrics"]["wall_norm"]["vanilla_default"]["verdict"] != "PASS"):
        raise BuildError("autocorr_neff_correction: the case must flip PASS (uncorrected) to not-PASS (corrected)")
    cases.append(series_case(
        "autocorr_neff_correction",
        "l_i of an AR(1)-like sequence with r1 = %.4f > 0: n_eff = n (1-r)/(1+r) = %.4f, dof = floor(n_eff - 1) = %d (%s), se = sd/sqrt(n_eff). "
        "Without the correction (dof 29, se = sd/sqrt 30) the wall_norm lower bound would be %.5f > 0 (PASS); with it the verdict is %s."
        % (float(D(st["r1"])), float(D(st["n_eff"])), st["dof"], tcite(ALPHA_FINAL, st["dof"]), naive_lo,
           ex["metrics"]["wall_norm"]["vanilla_default"]["verdict"]), s))
    zr, _ = zpattern(30, "ramp", 0)
    pr = {"wall_norm": (0.050, 0.010), "ttft_sum": (0.080, 0.010), "decode_tps": (0.080, 0.010)}
    s = build_series(cols_from(zr, pr), all_valid(30), seed=20)
    ex = eval_series_final(s, False, "neff_dof_floor")
    st = exact_stats(series_ls(s, "wall_norm", "vanilla_default"), ALPHA_FINAL)
    if not (st["n_eff"] > 1 and st["n_eff"] < 2 and st["dof"] == 1):
        raise BuildError("neff_dof_floor: expected 1 < n_eff < 2 and dof 1")
    cases.append(series_case(
        "neff_dof_floor",
        "A linear trend: r1 = %.4f (the lag-1 acf of 30 equally spaced points is 2022.75/2247.5 = 0.9), n_eff = 30 (1-r)/(1+r) = %.5f, floor(n_eff - 1) = 0, so dof = max(1, 0) = 1, "
        "%s; se = sd/sqrt(n_eff)." % (float(D(st["r1"])), float(D(st["n_eff"])), tcite(ALPHA_FINAL, 1)), s))

    # 17. interim looks
    def interim(name, n, look, mean_spec, expect, rationale, forbid=None, level_check=None, below_pocock=False):
        z, seed = find_pattern(n, "neg", 100 + n, level_check or (lambda zz: True))
        cols = cols_from(z, mean_spec)
        s = build_series(cols, all_valid(n), seed=30 + n)
        if expect == "FAILED":
            for r in ROWS:
                if not interim_alpha_ok(s, "wall_norm", r, ALPHA_SERIES_LOOK, True):
                    raise BuildError("%s: wall_norm must be SLOWER at level 0.0221 with margin (%s)" % (name, r))
            ex = {"exit": 0, "series_verdict": "FAILED", "metrics": {"wall_norm": dict(
                (r, {"n": n, "verdict": "SLOWER"}) for r in ROWS)}}
        else:
            ex = eval_series_final(s, False, name)
            ex["series_verdict"] = "SCREENING"
            if below_pocock:
                for r in ROWS:
                    if not interim_alpha_ok(s, "wall_norm", r, ALPHA_FINAL, True) or not interim_alpha_ok(s, "wall_norm", r, ALPHA_SERIES_LOOK, False):
                        raise BuildError("%s: need upper bound < 0 at 95 percent and >= 0 at level 0.0221 (%s)" % (name, r))
        if forbid:
            ex["forbidden_tokens"] = forbid
        cases.append(series_case(name, rationale, s, argv=["--look", str(look)], expected=ex))

    n12, n24 = 12, 24
    spec = dict(GOOD)
    spec["wall_norm"] = (-0.080, 0.030)
    interim("interim_look1_slower_exit", n12, 1, spec, "FAILED",
            "N = 30, --look 1 (pair 12 = 40 percent of N), 12 valid pairs: wall_norm mean l = -0.08, sd 0.03; the 0.0221-level CI (Pocock, three looks; %s) has "
            "upper bound about -0.056 < 0 -> SLOWER on both rows; an early exit is only ever FAILED." % tcite(ALPHA_SERIES_LOOK, 11))
    spec = dict(GOOD)
    spec["wall_norm"] = (-0.080, 0.030)
    interim("interim_look2_slower_exit", n24, 2, spec, "FAILED",
            "N = 30, --look 2 (pair 24 = 80 percent of N), 24 valid pairs: wall_norm mean l = -0.08, sd 0.03 -> upper bound at level 0.0221 (%s) about -0.062 < 0 "
            "-> SLOWER; FAILED." % tcite(ALPHA_SERIES_LOOK, 23))
    for name, n, look in (("interim_look1_below_pocock_level", n12, 1), ("interim_look2_below_pocock_level", n24, 2)):
        t95, tlk = crit(ALPHA_FINAL, n - 1), crit(ALPHA_SERIES_LOOK, n - 1)
        ratio = (t95 + tlk) / 2.0
        mean = -ratio * 0.030 / math.sqrt(n)
        spec = dict(GOOD)
        spec["wall_norm"] = (mean, 0.030)
        interim(name, n, look, spec, "SCREENING",
                "N = 30, --look %d, %d valid pairs: wall_norm mean l = %.5f, sd 0.03, so mean/se = %.3f lies between t(0.975,%d) = %.4f and t(0.98895,%d) = %.4f: the "
                "95 percent upper bound is below 0 but the Pocock 0.0221-level bound is not -> no early exit; the series stays SCREENING (n < N) with no PASS or TIE token."
                % (look, n, mean, ratio, n - 1, t95, n - 1, tlk), forbid=["PASS", "TIE"], below_pocock=True)
    for name, n, look in (("interim_never_pass_look1", n12, 1), ("interim_never_pass_look2", n24, 2)):
        spec = {"wall_norm": (0.20, 0.02), "ttft_sum": (0.20, 0.02), "decode_tps": (0.20, 0.02)}
        interim(name, n, look, spec, "SCREENING",
                "N = 30, --look %d, %d valid pairs, ours 22 percent better everywhere: an interim look may only end a series as SLOWER, never as PASS -> series_verdict SCREENING, "
                "no PASS or TIE token in the output (E5, E6)." % (look, n), forbid=["PASS", "TIE"])

    # 18. invalid pairs excluded
    valid = [True] * 33
    for k in (4, 15, 28):
        valid[k] = False
    zi, _ = zpattern(33, "neg", 201)
    cols = cols_from(zi, GOOD)
    for key in cols:
        for k in (4, 15, 28):
            cols[key][k] = -0.9  # a wildly bad pair that must not count
    s = build_series(cols, valid, seed=21)
    cases.append(series_case("invalid_pairs_excluded", "33 pairs are listed, pairs 5, 16 and 29 are invalid (valid=false, l = -0.9, ours 2.5 times slower) and carry reasons: only the 30 valid pairs count (n = 30), "
                             "the invalid ones change nothing -> the verdict is the one of the valid pairs.", s))

    # 19. rows coincide
    s = build_series(cols_from(zc, GOOD, rows=["vanilla_default"]), all_valid(30), coincide=True, seed=22)
    cases.append(series_case("rows_coincide_single_block", "rows_coincide = true, arms ours and vanilla_default only: E4 applies once, so each metric has exactly one row block (vanilla_default); verdicts as for a clear PASS.", s))

    # 20. blind sd
    zb, _ = zpattern(30, "neg", 301)
    cols = cols_from(zb, GOOD)
    s = build_series(cols, all_valid(30), seed=23)
    first6 = [float(x) for x in series_ls(s, "wall_norm", "vanilla_default")[:6]]
    m6 = sum(first6) / 6.0
    sd6 = math.sqrt(sum((x - m6) ** 2 for x in first6) / 5.0)
    st6 = exact_stats(series_ls(s, "wall_norm", "vanilla_default")[:6], ALPHA_FINAL)
    cases.append(series_case(
        "blind_sd_first6",
        "--blind-sd prints the sample standard deviation (n - 1) of l of the first 6 valid pairs and no mean (E1: N is fixed before any mean is looked at). The expected value "
        "for wall_norm / vanilla_default is %.12f (Fractions, exact); the output must contain that number among its numeric values and no key whose name starts with 'mean'." % float(st6["sd"]),
        s, argv=["--blind-sd"], expected={"exit": 0, "blind_sd": float(st6["sd"]), "forbidden_key_prefixes": ["mean"]}))

    # 21. null simulation
    s = build_series(cols_from(zc, dict(GOOD, wall_norm=(0.002, 0.010))), all_valid(30), seed=24)
    cases.append(series_case(
        "null_simulation",
        "--simulate-null --runs 20000 --seed 1 (E8): the evaluator's own null simulation, interim looks included, must report false_slower_rate <= %.2f, the overall false-SLOWER "
        "rate of the design (Pocock three looks at 0.0221 integrate to an overall two-sided level of 0.05: checked by --check, see 'pocock looks=3'). Acceptance threshold "
        "max_false_slower_rate=%.2f. If the evaluator's rate is higher it must say it replaced the table level by the simulated critical level (not tested here)."
        % (MAX_FALSE_SLOWER_RATE, MAX_FALSE_SLOWER_RATE),
        s, argv=["--simulate-null", "--runs", "20000", "--seed", "1"],
        expected={"exit": 0, "max_false_slower_rate": MAX_FALSE_SLOWER_RATE, "runs": 20000, "seed": 1}))

    # 22. malformed input
    cases.append({"name": "malformed_input_exit3", "basis": "A truncated JSON document is malformed input: exit code 3 (INTERFACE v1), not 0 and not 2. No statistics involved; "
                  "the expectation is the exit code of the interface.", "argv": [],
                  "raw_text": "{\"machine\": \"server\", \"N\": 30, \"pairs\": [", "expected": {"exit": 3}})
    return cases


# --------------------------------------------------------------------------------------------------------------------
# Component classifier and AC5 cases (STRA-313)
# --------------------------------------------------------------------------------------------------------------------

def cell_pairs(ls, kind, seed):
    """pairs {"v","o"}: kind time -> l = ln(v/o); kind rate -> l = ln(o/v). o is a baseline around 40 (time) or 100 (rate)."""
    out = []
    for i, l in enumerate(ls):
        rng = Lcg(seed * 104729 + i)
        o = round(40.0 + 8.0 * (2 * rng.u() - 1), 5) if kind == "time" else round(100.0 + 10.0 * (2 * rng.u() - 1), 5)
        v = round(o * math.exp(l if kind == "time" else -l), 5)
        out.append({"v": v, "o": o})
    return out


def cell_ls(cell):
    out = []
    for p in cell["pairs"]:
        out.append(dln_ratio(p["v"], p["o"]) if cell["kind"] == "time" else dln_ratio(p["o"], p["v"]))
    return out


def aa_state(cell):
    ok = True
    for key in ("ours", "vanilla"):
        ls = [Decimal(x) for x in cell["aa"][key]]
        st = exact_stats(ls, ALPHA_FINAL)
        if not (st["lo"] <= EPS and st["hi"] >= -EPS):
            ok = False
    return ok


def eval_cell(cell, confirm=None, label="", boundary=False):
    st = exact_stats(cell_ls(cell), ALPHA_FINAL)
    cls = assert_robust(label, class_of, st["lo"], st["hi"], boundary)
    prior = cell.get("prior") or {}
    aa_valid = aa_state(cell)
    if aa_valid:
        action = "OK"
    else:
        action = "OWNER" if prior.get("aa_failed_once") else "RERUN_ONCE"
    out = {"exit": 0, "n": st["n"], "mean_l": float(st["mean"]), "ci_lo": float(st["lo"]), "ci_hi": float(st["hi"]),
           "class": cls, "aa_valid": aa_valid, "action": action, "suspected": cls == "SLOWER",
           "owner_list": cls == "EQUAL" and st["mean"] < 0}
    if confirm is not None:
        cst = exact_stats(cell_ls(confirm), ALPHA_FINAL)
        ccls = assert_robust(label + " confirm", class_of, cst["lo"], cst["hi"], boundary)
        if cls != "SLOWER":
            raise BuildError("%s: --confirm only makes sense for a first SLOWER" % label)
        out["class"] = "CONFIRMED-SLOWER" if ccls == "SLOWER" else "NOT-CONFIRMED"
        out.pop("suspected")
    return out


def sd_for_halfwidth(lo, hi, n):
    return (hi - lo) / 2.0 * math.sqrt(n) / crit(ALPHA_FINAL, n - 1)


def aa_lists(valid_ours=True, valid_vanilla=True, seed=900):
    za, _ = zpattern(30, "neg", seed)
    zb, _ = zpattern(30, "neg", seed + 17)
    ours = lvals(za, 0.0 if valid_ours else 0.020, 0.010)
    vanilla = lvals(zb, 0.0 if valid_vanilla else -0.020, 0.010)
    return {"ours": ours, "vanilla": vanilla}


def cell_case(name, rationale, kind, ls, aa=None, prior=None, seed=1, confirm_ls=None, confirm_seed=2, boundary=False, drop=None, pairs=None):
    cell = {"cell_id": "golden-" + name, "kind": kind, "pairs": pairs or cell_pairs(ls, kind, seed), "aa": aa or aa_lists(), "prior": prior}
    confirm = None
    if confirm_ls is not None:
        confirm = {"cell_id": "golden-" + name + "-confirm", "kind": kind, "pairs": cell_pairs(confirm_ls, kind, confirm_seed),
                   "aa": aa or aa_lists(), "prior": None}
    ex = eval_cell(cell, confirm, name, boundary)
    for k in (drop or []):
        ex.pop(k, None)
    case = {"name": name, "basis": rationale + " " + METHOD_NOTE + " " + TOLERANCE_NOTE, "argv": ["cell"], "expected": ex, "cell": cell}
    if confirm is not None:
        case["confirm_cell"] = confirm
    return case


def eq_ls(lo_pct_ln, hi_pct_ln, n, kind_seed):
    """l values whose 95 percent CI is [lo, hi] (r1 <= -0.05 so dof = n - 1)."""
    z, _ = zpattern(n, "neg", kind_seed)
    mean = (lo_pct_ln + hi_pct_ln) / 2.0
    return lvals(z, mean, sd_for_halfwidth(lo_pct_ln, hi_pct_ln, n))


def build_component_cases():
    cases = []
    z, _ = zpattern(30, "neg", 401)
    cases.append(cell_case("cell_faster", "time cell, l mean +2 percent sd 1 percent over 30 pairs: CI lower bound about +1.6 percent > 0 -> FASTER; A/A controls contain 0 -> aa_valid, action OK; "
                           "suspected false, owner_list false.", "time", lvals(z, 0.020, 0.010), seed=1))
    z, _ = zpattern(30, "neg", 411)
    cases.append(cell_case("cell_slower_0p3pct", "time cell, l mean -0.3 percent sd 0.1 percent: CI about [-0.34, -0.26] percent, upper bound < 0 -> SLOWER even at 0.3 percent (no deadband beyond the equivalence "
                           "interval); first SLOWER -> suspected = true.", "time", lvals(z, -0.003, 0.001), seed=2))
    cases.append(cell_case("cell_equal", "time cell with 95 percent CI [-0.5 percent, +0.8 percent] (l bounds ln 0.995 and ln 1.008): contains 0 and lies inside [ln 0.99, ln 1.01] -> EQUAL; mean > 0 -> not "
                           "listed for the owner.", "time", eq_ls(math.log(0.995), math.log(1.008), 30, 421), seed=3))
    cases.append(cell_case("cell_equal_mean_negative", "time cell with CI [-0.7 percent, +0.3 percent]: contains 0, inside [ln 0.99, ln 1.01] -> EQUAL; the mean is -0.2 percent < 0 so the cell is listed for the "
                           "owner (owner_list = true).", "time", eq_ls(math.log(0.993), math.log(1.003), 30, 431), seed=4))
    cases.append(cell_case("cell_inconclusive_wide_negative", "time cell with CI [-2 percent, +0.3 percent]: contains 0 but not inside [ln 0.99, ln 1.01] -> INCONCLUSIVE (not EQUAL, an open finding), owner_list false, "
                           "suspected false. Same shape as the AC example CI [-2%, 0] (whose upper bound 0 cannot be produced by data).", "time", eq_ls(math.log(0.98), math.log(1.003), 30, 441), seed=5))
    cases.append(cell_case("cell_inconclusive_wide_positive", "time cell with CI [-0.3 percent, +2.5 percent]: contains 0, wider than 1 percent on the positive side -> INCONCLUSIVE.", "time",
                           eq_ls(math.log(0.997), math.log(1.025), 30, 451), seed=6))
    z, _ = zpattern(30, "neg", 461)
    cases.append(cell_case("cell_rate_kind_slower", "rate cell: l = ln(O/V), ours' rate 2 percent below vanilla's (l mean -0.02, sd 0.005): CI upper bound about -0.018 < 0 -> SLOWER, suspected = true. A "
                           "wrong sign convention (ln(V/O) for a rate) would report FASTER.", "rate", lvals(z, -0.020, 0.005), seed=7))
    z, _ = zpattern(30, "neg", 471)
    cases.append(cell_case("cell_rate_kind_faster", "rate cell: ours' rate 2 percent above vanilla's (l = ln(O/V) mean +0.02, sd 0.005) -> FASTER.", "rate", lvals(z, 0.020, 0.005), seed=8))
    cases.append(cell_case("cell_exact_zero_equal", "Every v equals o (l_i = 0 exactly, sd = 0): CI = [0, 0], contains 0 and inside [ln 0.99, ln 1.01] -> EQUAL; mean is not < 0 -> owner_list false. "
                           "Exact (Fraction 0) boundary of FASTER (lower bound 0 is not > 0) and of SLOWER (upper bound 0 is not < 0).", "time", [0.0] * 30, seed=9, boundary=True))
    cases.append(cell_case("cell_exact_minus_one_percent_slower", "Every pair v/o = 99/100 exactly (sd = 0): CI = [ln 0.99, ln 0.99], upper bound < 0 -> SLOWER (an exact 1 percent loss is a loss, not EQUAL).", "time",
                           [math.log(0.99)] * 30, seed=10, boundary=True,
                           pairs=[{"v": 99.0, "o": 100.0} for _ in range(30)]))
    # A/A validity
    z, _ = zpattern(30, "neg", 481)
    ls_ok = lvals(z, 0.020, 0.010)
    cases.append(cell_case("aa_ours_invalid_rerun_once", "A/A control ours-vs-ours has mean +2 percent, sd 1 percent over 30 rounds: its 95 percent CI excludes 0 -> the cell is invalid: aa_valid = false, action RERUN_ONCE "
                           "(about 5 percent of valid cells fail by construction; one pre-registered re-run).", "time", ls_ok, aa=aa_lists(False, True, 910), seed=11,
                           drop=["class", "suspected", "owner_list"]))
    cases.append(cell_case("aa_vanilla_invalid_rerun_once", "A/A control vanilla-vs-vanilla has mean -2 percent: CI excludes 0 -> aa_valid = false, action RERUN_ONCE.", "time", ls_ok,
                           aa=aa_lists(True, False, 920), seed=12, drop=["class", "suspected", "owner_list"]))
    cases.append(cell_case("aa_second_failure_owner", "The same invalid A/A control with the cell prior {aa_failed_once: true}: a second consecutive failure means a systematic order or drift effect -> action OWNER, aa_valid false.",
                           "time", ls_ok, aa=aa_lists(False, True, 910), prior={"aa_failed_once": True}, seed=11, drop=["class", "suspected", "owner_list"]))
    cases.append(cell_case("aa_valid_after_rerun_ok", "Both A/A CIs contain 0 even though the cell prior says aa_failed_once: the re-run is valid -> aa_valid true, action OK.", "time", ls_ok,
                           aa=aa_lists(), prior={"aa_failed_once": True}, seed=11, drop=["suspected", "owner_list"]))
    # SUSPECTED / CONFIRMED
    z1, _ = zpattern(30, "neg", 491)
    z2, _ = zpattern(30, "neg", 501)
    cases.append(cell_case("slower_suspected_not_blocking", "First SLOWER (mean -1 percent, sd 0.4 percent): class SLOWER, suspected = true; without --confirm the class is never CONFIRMED-SLOWER (no blocking finding).",
                           "time", lvals(z1, -0.010, 0.004), seed=13))
    cases.append(cell_case("slower_confirmed", "First SLOWER (as slower_suspected_not_blocking) plus --confirm with 30 fresh pairs that are SLOWER again (mean -0.9 percent, sd 0.4 percent) -> class CONFIRMED-SLOWER.",
                           "time", lvals(z1, -0.010, 0.004), seed=13, confirm_ls=lvals(z2, -0.009, 0.004), confirm_seed=14))
    cases.append(cell_case("slower_not_confirmed", "First SLOWER plus --confirm with 30 fresh pairs that are EQUAL (CI inside +-1 percent containing 0) -> class NOT-CONFIRMED (both results stay in the table, no finding).",
                           "time", lvals(z1, -0.010, 0.004), seed=13, confirm_ls=lvals(z2, 0.000, 0.004), confirm_seed=15))

    # AC5 alternative verdict
    def ac5_case(name, rationale, ls, expect, extra=None, seed=1):
        pairs = []
        for i, l in enumerate(ls):
            rng = Lcg(seed * 15485863 + i)
            a = round(70.0 + 6.0 * (2 * rng.u() - 1), 5)
            pairs.append({"d": round(a * math.exp(l), 5), "a": a})
        alt = {"cell_id": "golden-" + name, "N": 30, "pairs": pairs}
        lsx = [dln_ratio(p["d"], p["a"]) for p in pairs]  # recomputed from the stored floats
        st = exact_stats(lsx, ALPHA_FINAL)
        ex = {"exit": 0}
        ex.update(expect)
        ex.setdefault("n", st["n"])
        ex["mean_l"] = float(st["mean"])
        if extra == "ci95":
            ex["ci_lo"], ex["ci_hi"] = float(st["lo"]), float(st["hi"])
        case = {"name": name, "basis": rationale + " " + METHOD_NOTE + " " + TOLERANCE_NOTE, "argv": ["ac5"], "expected": ex, "alt": alt}
        return case, [float(x) for x in lsx]

    def look_his(lx):
        """upper CI bound at each Pocock look (6, 12, ..., up to len(lx) pairs, level 0.0158) over the prefix of the listed pairs."""
        return [ci_float(lx[:6 * k], ALPHA_AC5_LOOK)[2] for k in range(1, len(lx) // 6 + 1)]

    def first_exit(lx):
        for k, hi in enumerate(look_his(lx), 1):
            if hi < 0:
                return k
        return None

    def margin_ok(lx, k):
        """no exit with margin before look k; at look k the upper bound is below 0 by more than 5e-5 (k = None: no exit at any look)."""
        his = look_his(lx)
        stop = len(his) if k is None else k - 1
        if any(h < 5e-5 for h in his[:stop]):
            return False
        return k is None or his[k - 1] < -5e-5

    z, _ = zpattern(6, "neg", 601)
    c, lx = ac5_case("ac5_slower_at_look1", "6 pairs, l = ln(D/A) mean -5 percent sd 1 percent (the alternative is slower): upper bound at the Pocock level 0.0158 (%s) about -0.035 < 0 -> SLOWER at look 1."
                     % tcite(ALPHA_AC5_LOOK, 5), lvals(z, -0.050, 0.010), {"verdict": "SLOWER", "look": 1}, seed=1)
    if not margin_ok(lx, 1):
        raise BuildError("ac5_slower_at_look1: margins")
    cases.append(c)

    def search_exit(n, k, ratio_of_crit, sd, seed0, name, rationale, seed):
        t = crit(ALPHA_AC5_LOOK, n - 1)
        mean = -ratio_of_crit * t * sd / math.sqrt(n)
        seed_z = seed0
        for _ in range(100000):
            zz, seed_z = zpattern(n, "neg", seed_z)
            c_, lx_ = ac5_case(name, rationale % (ratio_of_crit * t, mean), lvals(zz, mean, sd), {"verdict": "SLOWER", "look": k}, None, seed)
            if margin_ok(lx_, k) and first_exit(lx_) == k:
                return c_
            seed_z += 1
        raise BuildError("%s: no data found" % name)

    cases.append(search_exit(12, 2, 1.25, 0.020, 610, "ac5_slower_at_look2",
                             "12 pairs, mean/se = %.3f, mean l = %.5f, sd 0.02: a searched (and fixed) pattern whose first 6 pairs do not cross the level-0.0158 boundary but whose 12 pairs do "
                             "(upper bound < 0 at level 0.0158, t(0.9921,11)): SLOWER at look 2 (the AC5(b) example, 12 arms).", 2))
    cases.append(search_exit(18, 3, 1.2, 0.020, 612, "ac5_slower_at_look3",
                             "18 pairs, mean/se = %.3f, mean l = %.5f, sd 0.02: a searched pattern whose looks at 6 and 12 pairs do not cross the 0.0158-level boundary but whose 18 pairs do "
                             "(t(0.9921,17)): SLOWER at look 3.", 4))
    cases.append(search_exit(24, 4, 1.1, 0.020, 616, "ac5_slower_at_look4",
                             "24 pairs, mean/se = %.3f, mean l = %.5f, sd 0.02: a searched pattern whose looks at 6, 12 and 18 pairs do not cross the 0.0158-level boundary but whose 24 pairs "
                             "do (t(0.9921,23)): SLOWER at look 4.", 5))
    cases.append(search_exit(30, 5, 1.04, 0.020, 620, "ac5_slower_at_look5",
                             "30 pairs, mean/se = %.3f, mean l = %.5f, sd 0.02: a searched pattern whose looks at 6, 12, 18 and 24 pairs do not cross the 0.0158-level boundary but whose 30 pairs "
                             "do (t(0.9921,29)): SLOWER at look 5 (the last look).", 3))

    # 12 pairs: the 95 percent upper bound is below 0 but the 0.0158-level bound is not
    t95, tlk = crit(ALPHA_FINAL, 11), crit(ALPHA_AC5_LOOK, 11)
    ratio = (t95 + tlk) / 2.0
    mean = -ratio * 0.030 / math.sqrt(12)
    for seed_z in range(650, 100000):
        zz, seed_z = zpattern(12, "neg", seed_z)
        c, lx = ac5_case("ac5_below_pocock_level_12", "12 pairs, mean l = %.5f, sd 0.03, mean/se = %.3f between t(0.975,11) = %.4f and t(0.9921,11) = %.4f: the 95 percent upper bound is below 0 "
                         "but the level-0.0158 bound is not (and no earlier look exits) -> no SLOWER exit, fewer than 30 pairs -> SCREENING, with N, mean and the 95 percent CI."
                         % (mean, ratio, t95, tlk), lvals(zz, mean, 0.030), {"verdict": "SCREENING"}, "ci95", 4)
        if margin_ok(lx, None) and ci_float(lx, ALPHA_FINAL)[2] < -5e-5:
            break
    else:
        raise BuildError("ac5_below_pocock_level_12: no data found")
    cases.append(c)

    for seed_z in range(700, 100000):
        zz, seed_z = zpattern(29, "neg", seed_z)
        c, lx = ac5_case("ac5_screening_29", "29 pairs, mean l = -0.3 percent, sd 2 percent, no look exits: fewer than 30 pairs and not SLOWER -> SCREENING (E6), with N, mean and the 95 percent CI; "
                         "never FASTER or TIE.", lvals(zz, -0.003, 0.020), {"verdict": "SCREENING"}, "ci95", 5)
        if margin_ok(lx, None):
            break
    else:
        raise BuildError("ac5_screening_29: no data found")
    cases.append(c)

    def final30(name, rationale, mean, sd, verdict, seed0, seed):
        for seed_z in range(seed0, 100000):
            zz, seed_z = zpattern(30, "neg", seed_z)
            c_, lx_ = ac5_case(name, rationale, lvals(zz, mean, sd), {"verdict": verdict, "n": 30}, "ci95", seed)
            if margin_ok(lx_, None):
                stx = exact_stats([Decimal(x) for x in lx_], ALPHA_FINAL)
                cls = assert_robust(name, class_of, stx["lo"], stx["hi"], False)
                if {"FASTER": "FASTER", "EQUAL": "TIE", "INCONCLUSIVE": "INCONCLUSIVE"}.get(cls) != verdict:
                    raise BuildError("%s: expected %s but the CI says %s" % (name, verdict, cls))
                return c_
        raise BuildError("%s: no data found" % name)

    cases.append(final30("ac5_faster_30", "30 pairs, l = ln(D/A) mean +2 percent, sd 2 percent: lower bound of the 95 percent CI > 0 -> FASTER (the alternative is faster; it goes to the quality gate).", 0.020, 0.020, "FASTER", 750, 6))
    cases.append(final30("ac5_tie_30", "30 pairs, mean +0.1 percent, sd 1 percent: CI about [-0.27, +0.47] percent contains 0 and lies inside +-1 percent -> TIE (the default stays).", 0.001, 0.010, "TIE", 760, 7))
    cases.append(final30("ac5_inconclusive_30", "30 pairs, mean +1 percent, sd 4 percent: CI about [-0.5, +2.5] percent contains 0 and is wider than +-1 percent -> INCONCLUSIVE (AC5 stays open for that alternative).", 0.010, 0.040, "INCONCLUSIVE", 770, 8))
    return cases


# --------------------------------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------------------------------

def fmt(o, depth, ind):
    pad = "  " * (ind + 1)
    end = "  " * ind
    if isinstance(o, dict) and o and depth <= 3:
        return "{\n" + ",\n".join(pad + json.dumps(k) + ": " + fmt(v, depth + 1, ind + 1) for k, v in o.items()) + "\n" + end + "}"
    if isinstance(o, list) and o and all(isinstance(x, dict) for x in o):
        if depth == 1:
            return "[\n" + ",\n".join(pad + fmt(x, depth + 1, ind + 1) for x in o) + "\n" + end + "]"
        if depth <= 4:
            return "[\n" + ",\n".join(pad + json.dumps(x) for x in o) + "\n" + end + "]"
    return json.dumps(o)


def document(kind, cases):
    head = {
        "schema": "golden-%s-v1" % kind,
        "generated_by": "scripts/e2e/evidence/golden/gen_exact.py --write (STRA-310, role SDET)",
        "interface": "STRA-290 INTERFACE v1 / STRA-313 INTERFACE v1; see the module docstring of gen_exact.py for the definitions the golden vectors fix",
        "tolerances": TOLERANCES,
        "cases": cases,
    }
    return json.loads(json.dumps(head))


def write_documents(series_cases, component_cases):
    for path, kind, cases in ((SERIES_FILE, "series", series_cases), (COMPONENT_FILE, "component", component_cases)):
        doc = document(kind, cases)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(fmt(doc, 0, 0) + "\n")


def load_documents():
    out = []
    for path in (SERIES_FILE, COMPONENT_FILE):
        with open(path, "r", encoding="utf-8") as fh:
            out.append(json.load(fh))
    return out


def build_all():
    return build_series_cases(), build_component_cases()


def case_names(docs):
    names = []
    for doc in docs:
        names += [c["name"] for c in doc["cases"]]
    return names


def cmd_check():
    count, bad = check_tables()
    print("table cross-check: %d published values, %d outside tolerance" % (count, len(bad)))
    for b in bad:
        print("  FAIL " + b)
    plines, pbad = check_pocock()
    for ln in plines:
        print(ln)
    q = t_quantile(0.975, 29)
    ok29 = abs(q - 2.0452) < 5e-5
    stored = load_documents()
    series_cases, component_cases = build_all()
    built = [document("series", series_cases), document("component", component_cases)]
    diffs = []
    for s_doc, b_doc in zip(stored, built):
        s_by = dict((c["name"], c) for c in s_doc["cases"])
        b_by = dict((c["name"], c) for c in b_doc["cases"])
        for name in sorted(set(s_by) | set(b_by)):
            if s_by.get(name) != b_by.get(name):
                diffs.append(name)
        for key in ("schema", "tolerances", "interface", "generated_by"):
            if s_doc.get(key) != b_doc.get(key):
                diffs.append("(header %s of %s)" % (key, s_doc.get("schema")))
    print("t(0.975,29)=%.4f %s" % (q, "OK" if ok29 else "FAIL"))
    print("differences: %d" % len(diffs))
    for d in diffs:
        print("  differs: " + d)
    return 0 if (not bad and not pbad and ok29 and not diffs) else 1


def cmd_list():
    for name in case_names(load_documents()):
        print(name)
    return 0


def cmd_check_basis():
    docs = load_documents()
    missing = [c.get("name", "?") for doc in docs for c in doc["cases"] if not str(c.get("basis", "")).strip()]
    names = case_names(docs)
    dup = sorted(set(n for n in names if names.count(n) > 1))
    total = len(names)
    print("basis: %d cases, %d without a basis, %d duplicate names" % (total, len(missing), len(dup)))
    for m in missing:
        print("  missing basis: " + m)
    return 0 if not missing and not dup else 1


def cmd_show(name):
    for doc in load_documents():
        for c in doc["cases"]:
            if c["name"] == name:
                if name == "null_simulation":
                    print("max_false_slower_rate=%s" % c["expected"]["max_false_slower_rate"])
                shown = dict(c)
                for bulk in ("series", "series_b", "cell", "confirm_cell", "alt"):
                    if bulk in shown:
                        v = shown[bulk]
                        n = len(v.get("pairs", [])) if isinstance(v, dict) else 0
                        shown[bulk] = "<input, %d pairs; see the JSON file>" % n
                print(json.dumps(shown, indent=1))
                return 0
    print("no such case: " + name, file=sys.stderr)
    return 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    g.add_argument("--list", action="store_true")
    g.add_argument("--check-basis", action="store_true")
    g.add_argument("--show", metavar="NAME")
    args = ap.parse_args(argv)
    try:
        if args.write:
            series_cases, component_cases = build_all()
            write_documents(series_cases, component_cases)
            print("wrote %d series cases and %d component/AC5 cases" % (len(series_cases), len(component_cases)))
            return 0
        if args.check:
            return cmd_check()
        if args.list:
            return cmd_list()
        if args.check_basis:
            return cmd_check_basis()
        return cmd_show(args.show)
    except BuildError as exc:
        print("BUILD ERROR: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
