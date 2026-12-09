from lib import *
d=load(); t=d["ttr"]; Y=d["Ytr"]
DS={}; keys=None
for f in ("V1","VM"):
    tr,va=splits(t)[f]; tv=t[va]; Yv=Y[va]; P,e,r,h=best(f,tv,parts=True)
    M={"ens":e,"FBn3":r,"zoo8":np.load(f"/tmp/fable/zoo8_{f}.npy").astype(np.float32),
       "AnEnR":np.load(f"{O}/t22a/AnEnR_{'v1' if f=='V1' else 'vmfwd'}_val.npy").astype(np.float32),
       "LGBr":np.load(f"{O}/t22b/LGBr_{f.lower()}_val.npy").astype(np.float32),"LGBb":np.load(f"{O}/t22b/LGBb_{f.lower()}_val.npy").astype(np.float32)}
    for k in M: print(f,k,M[k].shape,round(sc(M[k],Yv,tv),4))
    m0=hours(tv)==0; ms=hours(tv)%3==0; day=np.array([s[:8] for s in tv])[ms]; E=[]
    for k,v in M.items():
        v=v.copy(); v[m0]=ALPHA*h[m0]+(1-ALPHA)*v[m0]; v[...,0]=np.clip(v[...,0],0,100); E.append((v-Yv)[ms].astype(np.float32))
    keys=list(M); K=len(E); ud=np.unique(day); G=np.zeros((len(ud),4,K,K))
    for a,dd in enumerate(ud):
        Ed=np.stack([x[day==dd].reshape(-1,4) for x in E]).astype(np.float64); G[a]=np.einsum("ipv,jpv->vij",Ed,Ed)/(Ed.shape[1]*len(ud))
    DS[f]=G
np.savez("/tmp/fable/gram7.npz",V1=DS["V1"],VM=DS["VM"],keys=keys)
def S(G,w): return 1-(np.sqrt(np.einsum("i,vij,j->v",w,G,w))/C).mean()
ref=np.zeros(len(keys)); ref[0]=.8; ref[1]=.2
def fixed(dct):
    w=np.zeros(len(keys))
    for k,v in dct.items(): w[keys.index(k)]=v
    assert abs(w.sum()-1)<1e-9; out=[]
    for f in DS:
        G=DS[f]; rng=np.random.default_rng(0); D=G.shape[0]
        diffs=[S(G[s].sum(0),w)-S(G[s].sum(0),ref) for s in (rng.choice(D,10,replace=False) for _ in range(2000))]
        out.append(f"{f} {S(G.sum(0),w):.4f} ({S(G.sum(0),w)-S(G.sum(0),ref):+.4f}; p05 {np.percentile(diffs,5):+.4f})")
    print(f"{str(dct):70s} "+" | ".join(out))
fixed({"ens":.8,"FBn3":.2})
fixed({"ens":.7,"FBn3":.2,"LGBr":.1})
fixed({"ens":.6,"zoo8":.4})
fixed({"ens":.55,"zoo8":.35,"LGBr":.1})
fixed({"ens":.5,"zoo8":.3,"LGBr":.2})
fixed({"ens":.5,"zoo8":.35,"LGBr":.15})
fixed({"ens":.45,"zoo8":.3,"LGBr":.25})
fixed({"ens":.5,"zoo8":.3,"LGBr":.1,"LGBb":.1})
fixed({"ens":.5,"zoo8":.3,"LGBr":.15,"AnEnR":.05})
fixed({"ens":.4,"zoo8":.3,"LGBr":.3})
fixed({"ens":.6,"LGBr":.4})
fixed({"ens":.0,"zoo8":.6,"LGBr":.4})
