"""Loader and interval helpers for CUPTI trace directories written by tools/cupti-trace (libleleka_cupti_trace.so).

Pure Python (no numpy): `struct.iter_unpack` over the fixed-size record files. All times are CUPTI ns.
"""
import os
import re
import struct
from collections import namedtuple

K = namedtuple("K", "start end dev stream corr graph node name gx gy gz bx by bz sshm dshm regs launch pad")
C = namedtuple("C", "start end bytes dev stream corr graph node ckind skind dkind flags apicorr")
M = namedtuple("M", "start end bytes dev stream corr graph mkind pad")
Y = namedtuple("Y", "start end corr stream event type ctx ret")
A = namedtuple("A", "start end corr thread name ret domain pad")
G = namedtuple("G", "start end corr graph dev stream")

# struct formats mirror the C++ side's #pragma pack(1) records: 80, 56, 44, 40, 36, 32 bytes
FMT = {
    "kernel.bin": ("<QQIIIIQIiiiiiiiiHBB", K),
    "memcpy.bin": ("<QQQIIIIQBBBBI", C),
    "memset.bin": ("<QQQIIIIHH", M),
    "sync.bin": ("<QQIIIIII", Y),
    "api.bin": ("<QQIIIIB3s", A),
    "graph.bin": ("<QQIIII", G),
}
CKIND = {0: "?", 1: "H2D", 2: "D2H", 3: "H2A", 4: "A2H", 5: "A2A", 6: "A2D", 7: "D2A", 8: "D2D", 9: "H2H", 10: "P2P"}
MKIND = {0: "?", 1: "pageable", 2: "pinned", 3: "device", 4: "array", 5: "managed", 6: "dev-static", 7: "mgd-static"}
SYNCTYPE = {0: "?", 1: "event-sync", 2: "stream-wait-event", 3: "stream-sync", 4: "ctx-sync"}


class Trace:
    def __init__(self, path):
        self.path = path
        self.meta = {}
        for line in open(os.path.join(path, "meta.txt")):
            k, _, v = line.strip().partition(" ")
            self.meta[k] = v
        self.names = {}
        p = os.path.join(path, "strings.tsv")
        if os.path.exists(p):
            for line in open(p, encoding="utf-8", errors="replace"):
                i, _, n = line.rstrip("\n").partition("\t")
                if i.isdigit():
                    self.names[int(i)] = n
        self.threads = {}
        p = os.path.join(path, "threads.tsv")
        if os.path.exists(p):
            for line in open(p):
                t, _, n = line.rstrip("\n").partition("\t")
                if t.isdigit():
                    self.threads[int(t)] = n
        self.kernels = self._load("kernel.bin")
        self.copies = self._load("memcpy.bin")
        self.memsets = self._load("memset.bin")
        self.syncs = self._load("sync.bin")
        self.apis = self._load("api.bin")
        self.graphs = self._load("graph.bin")
        self.t0 = int(self.meta.get("window_start", 0)) or (min([r.start for r in self.kernels] or [0]))
        self.t1 = int(self.meta.get("window_stop", 0)) or (max([r.end for r in self.kernels] or [0]))
        self.real_off = int(self.meta.get("realtime_ns", 0)) - int(self.meta.get("cupti_ts_ns", 0))

    def _load(self, fn):
        p = os.path.join(self.path, fn)
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            return []
        fmt, nt = FMT[fn]
        sz = struct.calcsize(fmt)
        with open(p, "rb") as f:
            data = f.read()
        data = data[: len(data) // sz * sz]
        return [nt(*t) for t in struct.iter_unpack(fmt, data)]

    def kname(self, r):
        return self.names.get(r.name, "?")

    def clip(self, lo, hi):
        """Keep only records overlapping [lo, hi] (CUPTI ns) and make that the window."""
        for nm in ("kernels", "copies", "memsets", "syncs", "apis", "graphs"):
            setattr(self, nm, [r for r in getattr(self, nm) if r.end >= lo and r.start <= hi])
        self.t0, self.t1 = lo, hi


def union(intervals):
    """Merge [(a,b),...] into disjoint sorted [a,b] lists."""
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            if b > out[-1][1]:
                out[-1][1] = b
        else:
            out.append([a, b])
    return out


def total(ivs):
    return sum(b - a for a, b in ivs)


def intersect_total(u1, u2):
    """Total overlap of two disjoint sorted interval lists."""
    i = j = 0
    t = 0
    while i < len(u1) and j < len(u2):
        a = max(u1[i][0], u2[j][0])
        b = min(u1[i][1], u2[j][1])
        if b > a:
            t += b - a
        if u1[i][1] < u2[j][1]:
            i += 1
        else:
            j += 1
    return t


_fam_cache = {}


def family(name):
    """Short kernel family label: strip parameter lists, template arguments and namespaces."""
    f = _fam_cache.get(name)
    if f is not None:
        return f
    n = name
    depth = 0
    cut = len(n)
    for i, ch in enumerate(n):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif ch == "(" and depth == 0:
            cut = i
            break
    n = n[:cut]
    out, depth = [], 0
    for ch in n:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif depth == 0:
            out.append(ch)
    n = "".join(out).strip()
    n = re.sub(r"^void\s+", "", n)
    if "::" in n:
        n = n.split("::")[-1]
    n = re.sub(r"\s+", " ", n)
    _fam_cache[name] = n or name
    return _fam_cache[name]


def percentile(sorted_vals, p):
    if not sorted_vals:
        return 0.0
    return sorted_vals[min(len(sorted_vals) - 1, int(p / 100.0 * len(sorted_vals)))]
