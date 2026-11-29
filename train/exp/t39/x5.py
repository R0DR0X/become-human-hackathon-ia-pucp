import sys; sys.path.insert(0,"/tmp/fable2")
from eng import *
import lib
fold=sys.argv[1]; c=Ctx(); tri,pri=c.rows(fold); z=lib.ld(fold); Y=z["Y"]
def mk(npc,D,bw,seed=0):
    rng=np.random.default_rng(seed); W=rng.normal(0,1,(npc,D))/(bw*np.sqrt(npc)); b=rng.uniform(0,2*np.pi,D)
    def feat(A,c_,g,i0,j0,tri_):
        mu=A[tri_].mean(0); sd=A[tri_].std(0)+1e-6; Zs=(A-mu)/sd
        U,S,Vt=np.linalg.svd(Zs[tri_],full_matrices=False); pc=Zs@Vt[:npc].T/(S[:npc]/np.sqrt(len(tri_)))
        return np.c_[A,np.cos(pc@W+b)]
    return feat
CFG={"R1":dict(sig=2.0,feat=mk(12,300,2.0,0)),"R2":dict(sig=2.0,tau=30.,feat=mk(12,300,2.0,1)),"R3":dict(sig=1.0,feat=mk(12,300,3.0,2))}
Rm={}
for n,kw in CFG.items():
    Rm[n]=member(c,tri,pri,lams=(0.03,),**kw)[0.03]; np.save(f"/tmp/fable2/x5_{n}_{fold}.npy",Rm[n].astype(np.float16)); print(fold,n,"fit",flush=True)
Z5=["HLc5","HLd_tau30","HLg_lag6","GLtau30","HLf_lag0"]
def mean(Ps): Q=sum(Ps)/len(Ps); Q[...,0]=np.clip(Q[...,0],0,100); return Q
zoo5=mean([z[k] for k in Z5]); zoo8n=mean([z[k] for k in Z5]+list(Rm.values())); zoo11=mean([z[k] for k in ["FBn3","HLa","HLb"]+Z5]+list(Rm.values()))
PV2=np.array([[.55,.45,0],[.40,.45,.15],[.55,.30,.15],[.55,.35,.10]],np.float32); A=np.tile([.6,.4,0],(4,1)).astype(np.float32); Cc=np.tile([.55,.35,.10],(4,1)).astype(np.float32)
pv=lambda zoo,W: lib.fin(W[:,0]*z["ens"]+W[:,1]*zoo+W[:,2]*z["LGBr"],z)
a,cc=lib.c15a(z),lib.c15c(z)
for zn,zoo in (("zoo5",zoo5),("zoo8n=zoo5+3RFF",zoo8n),("zoo11=zoo8+3RFF",zoo11)):
    for wn,W in (("C15a w",A),("C15c w",Cc),("PV2 w",PV2)):
        P=pv(zoo,W); print(fold,lib.rep(f"{zn} {wn} vs C15a",P,a,z)); print(fold,lib.rep(f"{zn} {wn} vs C15c",P,cc,z),flush=True)
d=lib.days(z["t"]); ud=np.unique(d); P=pv(zoo8n,PV2)
print(fold,"zoo8n PV2 5-day blocks vs C15c:",[round(lib.sc(P[np.isin(d,ud[i:i+5])],Y[np.isin(d,ud[i:i+5])])[0]-lib.sc(cc[np.isin(d,ud[i:i+5])],Y[np.isin(d,ud[i:i+5])])[0],4) for i in range(0,len(ud),5)])
