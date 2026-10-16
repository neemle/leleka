import sys, math
sys.path.insert(0, "/home/para/work/gpu-runs/numerics")
import num_lad_tools as T
N = "/home/para/work/gpu-runs/numerics"
J = "/home/para/work/gpu-runs/holder2/jobs/100-numerics-ladder.log"
frames = [int(x) for x in sys.argv[2].split(",")]
c = sys.argv[1]
truth = [int(x) for x in open(f"{N}/cases_lad/{c}.ids").read().strip().split(",")] + [int(x) for x in open(f"{N}/cases_lad/{c}.port").read().split()]
pw = T.windows_port(J, c[1:]); ow = T.windows_orig(N + "/orig_lad/serve.err", c)
pv, ov = T.valid_rows(pw, truth), T.valid_rows(ow, truth)
W = T.W
for pos in sorted(set(pv) & set(ov)):
    (pwi, pk), (owi, ok) = pv[pos], ov[pos]
    a = T.rd(f"{N}/resid_lad/l_win{pw[pwi][2]:05d}_pos{pw[pwi][0]}.f32"); b = T.rd(f"{N}/orig_lad/l_win{ow[owi][2]:05d}_pos{ow[owi][0]}.f32")
    pT, oT = len(pw[pwi][1]), len(ow[owi][1])
    out = []
    for fr in frames:
        x = a[(fr*pT+pk)*W:(fr*pT+pk+1)*W]; y = b[(fr*oT+ok)*W:(fr*oT+ok+1)*W]
        out.append("%.1e" % math.sqrt(sum((u-v)**2 for u,v in zip(x,y))/sum(v*v for v in y)))
    print(pos, "port T=%d k=%d" % (pT, pk), "orig T=%d k=%d" % (oT, ok), " ".join(out))
