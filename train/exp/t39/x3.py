import sys; sys.path.insert(0,"/tmp/fable2")
from eng import *
import lib
fold=sys.argv[1]; c=Ctx(); tri,pri=c.rows(fold); z=lib.ld(fold); Y=z["Y"]; h=lib.hrs(z["t"]); m=h!=0
base=lib.c15a(z)
def alone(P): r=np.sqrt(((P[m]-Y[m]).astype(np.float64)**2).mean((0,1,2)))/lib.C; return f"alone r {r.round(4)} s {1-r.mean():.4f}"
def rp(P,old="HLb"):
    zoo=z["zoo8"]+(P-z[old])/8; zoo[...,0]=np.clip(zoo[...,0],0,100); return lib.fin(0.6*z["ens"]+0.4*zoo,z)
def add(Ps):
    zoo=(z["zoo8"]*8+sum(Ps))/(8+len(Ps)); zoo[...,0]=np.clip(zoo[...,0],0,100); return lib.fin(0.6*z["ens"]+0.4*zoo,z)
def mk(npc,D,bw,seed=0,only_rff=False):
    rng=np.random.default_rng(seed); W=rng.normal(0,1,(npc,D))/(bw*np.sqrt(npc)); b=rng.uniform(0,2*np.pi,D)
    def feat(A,c_,g,i0,j0,tri_):
        mu=A[tri_].mean(0); sd=A[tri_].std(0)+1e-6; Zs=(A-mu)/sd
        U,S,Vt=np.linalg.svd(Zs[tri_],full_matrices=False); pc=Zs@Vt[:npc].T/(S[:npc]/np.sqrt(len(tri_)))
        F=np.cos(pc@W+b)
        return F if only_rff else np.c_[A,F]
    return feat
t0=time.time()
for nm,kw,lams in (("RFF pc12 D300 bw1",dict(npc=12,D=300,bw=1.0),(0.03,0.1,0.3)),("RFF pc12 D300 bw2",dict(npc=12,D=300,bw=2.0),(0.03,0.1,0.3)),("RFFonly pc20 D400 bw1.5",dict(npc=20,D=400,bw=1.5,only_rff=True),(0.01,0.03,0.1))):
    M=member(c,tri,pri,sig=2.0,lams=lams,feat=mk(**kw))
    for l in lams:
        print(f"{nm} lam{l}: {alone(M[l])}"); print(lib.rep("    replace HLb",rp(M[l]),base,z)); print(lib.rep("    zoo9 add",add([M[l]]),base,z),flush=True)
    np.save(f"/tmp/fable2/x3_{nm.split()[0]}{kw['bw']}_{fold}.npy",M[lams[1]].astype(np.float16))
    print(round(time.time()-t0),"s",flush=True)
