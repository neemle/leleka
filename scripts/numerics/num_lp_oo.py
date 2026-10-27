import sys, statistics
N = "/home/para/work/gpu-runs/numerics"
def load(d):
    cases = []; prev = None
    for ln in open(f"{N}/{d}/serve.logpos", errors="replace"):
        f = ln.rstrip("\n").split("\t")
        if len(f) < 9 or not f[0].isdigit(): continue
        pos = int(f[0])
        if prev is None or pos < prev: cases.append({})
        prev = pos
        cases[-1][pos] = {int(a.split(":")[0]): float(a.split(":")[1]) for a in f[8:] if ":" in a}
    return cases
a, b = load(sys.argv[1]), load(sys.argv[2])
ds = []; flips = 0
for ci in range(3):
    plen = len(open(f"{N}/cases_lad/c{ci}.ids").read().strip().split(","))
    for pos in a[ci]:
        if pos < plen - 1 or pos not in b[ci]: continue   # generation rows only, as in the port comparison
        x, y = a[ci][pos], b[ci][pos]
        com = [t for t in x if t in y]
        if com: ds.append(max(abs(x[t] - y[t]) for t in com))
        flips += max(x, key=x.get) != max(y, key=y.get)
print("rows", len(ds), "median %.3f mean %.3f max %.3f top1 differs %d" % (statistics.median(ds), statistics.mean(ds), max(ds), flips))
