import sys,collections,statistics
sys.path.insert(0,"/data/leleka-e2e/decode/tools")
import lct as L
t=L.Trace(sys.argv[1])
byc=collections.defaultdict(list)
for k in t.kernels: byc[k.corr].append(k)
big=[c for c,v in byc.items() if len(v)>=900]; big.sort(key=lambda c:min(k.start for k in byc[c])); big=big[2:-2]
ffn=[];mix=[];first=[];tail=[];nbell=collections.Counter()
for c in big:
    ks=byc[c]; g0=min(k.start for k in ks); g1=max(k.end for k in ks)
    db=sorted(k.start for k in ks if "doorbell_publish" in t.names.get(k.name,""))
    ah=sorted(k.end for k in ks if "add_hits" in t.names.get(k.name,""))
    nbell[(len(db),len(ah))]+=1
    if len(db)!=len(ah) or len(db)<40: continue
    first.append((db[0]-g0)/1e3); tail.append((g1-ah[-1])/1e3)
    for d,a in zip(db,ah): ffn.append((a-d)/1e3)
    for a,d in zip(ah,db[1:]): mix.append((d-a)/1e3)
n=len(big)
print("graphs",n,"(doorbells,addhits) counts",nbell.most_common(3))
print("first doorbell after graph start %.0f us, tail after last add_hits %.0f us"%(statistics.mean(first),statistics.mean(tail)))
print("FFN phase (doorbell->add_hits end): mean %.1f us (p50 %.1f p90 %.1f) x47-48 = %.3f ms"%(statistics.mean(ffn),statistics.median(ffn),sorted(ffn)[int(.9*len(ffn))],statistics.mean(ffn)*48/1e3))
print("mixer phase (add_hits end->next doorbell): mean %.1f us (p50 %.1f p90 %.1f) x47 = %.3f ms"%(statistics.mean(mix),statistics.median(mix),sorted(mix)[int(.9*len(mix))],statistics.mean(mix)*47/1e3))
