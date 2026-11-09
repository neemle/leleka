import sys,collections,statistics
sys.path.insert(0,"/data/leleka-e2e/decode/tools")
import lct as L
t=L.Trace(sys.argv[1])
byc=collections.defaultdict(list)
for k in t.kernels: byc[k.corr].append(k)
big=[c for c,v in byc.items() if len(v)>=900]
big.sort(key=lambda c:min(k.start for k in byc[c]))
big=big[2:-2]
fam=collections.defaultdict(lambda:[0,0.0])
spans=[]
for c in big:
    ks=byc[c]; spans.append((max(k.end for k in ks)-min(k.start for k in ks))/1e6)
    for k in ks:
        n=t.names.get(k.name,str(k.name)) if hasattr(t,"names") else k.name
        fam[n][0]+=1; fam[n][1]+=(k.end-k.start)/1e3
N=len(big)
print("verify graphs",N,"mean span ms %.3f"%statistics.mean(spans))
for n,(c,us) in sorted(fam.items(),key=lambda x:-x[1][1])[:45]:
    print("%-44s %6.1f/graph %8.3f ms/graph %7.2f us"%(n,c/N,us/N/1e3,us/c))
print("TOTAL kernel ms/graph %.3f count %.0f"%(sum(v[1] for v in fam.values())/N/1e3,sum(v[0] for v in fam.values())/N))
