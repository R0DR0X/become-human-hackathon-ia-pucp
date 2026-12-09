import sys; sys.path.insert(0,"/tmp/fable2")
from eng import *
import lib
fold=sys.argv[1]; c=Ctx(); tri,pri=c.rows(fold); z=lib.ld(fold); Y=z["Y"]; assert (c.t[pri]==z["t"]).all()
LAMS=(0.03,0.1,0.3,1.0,3.0,10.0)
t0=time.time(); M=member(c,tri,pri,sig=2.0,lams=LAMS); print(fold,"fit",round(time.time()-t0),"s",flush=True)
assert np.abs(M[0.03]-z["HLb"]).max()<0.2, np.abs(M[0.03]-z["HLb"]).max()
h=lib.hrs(z["t"]); m=h!=0
print("HL sig2 lam sweep: alone r per var (non-00) | slope U,V")
for l in LAMS:
    P=M[l]; r=np.sqrt(((P[m]-Y[m]).astype(np.float64)**2).mean((0,1,2)))/lib.C
    print(f" lam {l}: r {r.round(4)}  score(non00) {1-r.mean():.4f}")
best=np.stack([M[l] for l in LAMS]); rr=np.stack([np.sqrt(((M[l][m]-Y[m]).astype(np.float64)**2).mean((0,1,2)))/lib.C for l in LAMS])
np.save(f"/tmp/fable2/x1_{fold}.npy",best.astype(np.float16))
# replace HLb in zoo8 by lam variants (per-variable pick = pre-registered: RH .1,T .1,U 1,V 3  and uniform choices)
base=lib.c15a(z)
def blend(Pnew):
    zoo=z["zoo8"]+(Pnew-z["HLb"])/8; zoo[...,0]=np.clip(zoo[...,0],0,100); return lib.fin(0.6*z["ens"]+0.4*zoo,z)
for l in LAMS: print(lib.rep(f" zoo8 with HLb->lam{l}",blend(M[l]),base,z))
pv=M[0.1].copy(); pv[...,2]=M[1.0][...,2]; pv[...,3]=M[3.0][...,3]; print(lib.rep(" zoo8 with HLb->pervar(.1,.1,1,3)",blend(pv),base,z))
# all-hour-local-members shift proxy: scale zoo anomalies? -> add as 9th member
for l in (1.0,3.0,10.0):
    zoo=(z["zoo8"]*8+M[l])/9; zoo[...,0]=np.clip(zoo[...,0],0,100); print(lib.rep(f" zoo9 = zoo8 + lam{l}",lib.fin(0.6*z["ens"]+0.4*zoo,z),base,z))
