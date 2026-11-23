#!/usr/bin/env python3
"""Fit the RSS of an e2e run (benchmarks/e2e-data/NNN-env.tsv + NNN-trace.csv) against the request count: fit_e2e_env.py ENV.tsv TRACE.csv (offline analysis)."""
import csv,sys
sys.path.insert(0,"/mnt/c/Users/pavel/work/leleka-memory/scripts/memory")
import leak_fit as lf
env=[l.rstrip("\n").split("\t") for l in open(sys.argv[1])]
hdr=env[0]; rows=[dict(zip(hdr,r)) for r in env[1:] if r[1]=="inference"]
tr=list(csv.DictReader(open(sys.argv[2])))
done=[int(r["t_done_ms"])/1000 for r in tr]
def reqs(t): return sum(1 for d in done if d<=t)
pts=[]
for r in rows:
    t=int(r["epoch"]); pts.append((reqs(t), int(r["rssanon_mib"]), int(r["vmrss_mib"]), int(r["mem_available_mib"]), t))
print(len(pts),"samples; requests",pts[0][0],"->",pts[-1][0])
for name,start_req in (("whole run",0),("last 40% of requests",int(pts[-1][0]*0.6)),("after the store is full (>= request 70)",70)):
    sel=[p for p in pts if p[0]>=start_req]
    for lbl,k in (("RssAnon",1),("VmRSS",2),("MemAvailable",3)):
        pp=[(p[0],p[k]*1048576.0) for p in sel]
        f=lf.ols(pp)
        s,lo,hi=(v*1000/1048576.0 for v in f)
        print(f"{name:<32}{lbl:<13} {s:+9.1f} MiB/1000req [{lo:+.1f},{hi:+.1f}] theil-sen {lf.theil_sen(pp)*1000/1048576.0:+.1f}  n={len(pp)} first {pp[0][1]/1048576:.0f} last {pp[-1][1]/1048576:.0f}")
