from lib import *
from scipy.optimize import minimize
d=load(); t=d["ttr"]; Y=d["Ytr"]
names=["HLa","HLb","HLc5","HLd_tau30","HLe_tau60","HLf_lag0","HLg_lag6","GLtau30","GLtau15","HLh_tau15"]
GR={}; keys=None; DS={}
for f in ("V1","VM"):
    tr,va=splits(t)[f]; tv=t[va]; Yv=Y[va]; P,e,r,h=best(f,tv,parts=True)
    M={"ens":e,"FBn3":r,"AnEnR":np.load(f"{O}/t22a/AnEnR_{"v1" if f=="V1" else "vmfwd"}_val.npy").astype(np.float32)}
    for n in names: M[n]=np.load(f"/tmp/fable/m_{n}_{f}.npy").astype(np.float32)
    m0=hours(tv)==0; ms=hours(tv)%3==0; day=np.array([s[:8] for s in tv])[ms]
    E=[]
    for k,v in M.items():
        v=v.copy(); v[m0]=ALPHA*h[m0]+(1-ALPHA)*v[m0]; v[...,0]=np.clip(v[...,0],0,100); E.append((v-Yv)[ms].astype(np.float32))
    keys=list(M); K=len(E)
    ud=np.unique(day); G=np.zeros((len(ud),4,K,K))
    for a,dd in enumerate(ud):
        Ed=np.stack([x[day==dd].reshape(-1,4) for x in E]).astype(np.float64); G[a]=np.einsum("ipv,jpv->vij",Ed,Ed)/ (Ed.shape[1]*len(ud))
    DS[f]=G; GR[f]=G.sum(0)
    print(f, "anenr shape ok", M["AnEnR"].shape)
def S(G,w): return 1-(np.sqrt(np.einsum("i,vij,j->v",w,G,w))/C).mean()
def opt(G,idx):
    k=len(idx); Gs=G[:,idx][:,:,idx]
    f=lambda z:-S(Gs,np.exp(z)/np.exp(z).sum())
    best=None
    for s in range(3):
        z0=np.random.default_rng(s).normal(0,.1,k); z0[0]+=1.5
        r=minimize(f,z0,method="L-BFGS-B");  best=r if best is None or r.fun<best.fun else best
    w=np.exp(best.x)/np.exp(best.x).sum(); full=np.zeros(G.shape[1]); full[idx]=w; return full
ix=lambda *n:[keys.index(x) for x in n]
ref=np.zeros(len(keys)); ref[0]=.8; ref[1]=.2
print("ref (0.8 ens+0.2 FBn3+h00):",{f:round(S(GR[f],ref),5) for f in GR})
sets={"ens+FBn3":ix("ens","FBn3"),"ens+FBn3+AnEnR":ix("ens","FBn3","AnEnR"),"ens+FBn3+HLb":ix("ens","FBn3","HLb"),
 "ens+FBn3+HLd":ix("ens","FBn3","HLd_tau30"),"ens+FBn3+AnEnR+HLb+HLd":ix("ens","FBn3","AnEnR","HLb","HLd_tau30"),
 "ens+FBn3+AnEnR+HLa+HLb+HLd+GLtau30":ix("ens","FBn3","AnEnR","HLa","HLb","HLd_tau30","GLtau30"),"all":list(range(len(keys)))}
for nm,idx in sets.items():
    w={f:opt(GR[f],idx) for f in GR}
    print(f"{nm:38s} infold V1 {S(GR['V1'],w['V1'])-S(GR['V1'],ref):+.4f} VM {S(GR['VM'],w['VM'])-S(GR['VM'],ref):+.4f} | xfit V1 {S(GR['V1'],w['VM'])-S(GR['V1'],ref):+.4f} VM {S(GR['VM'],w['V1'])-S(GR['VM'],ref):+.4f}")
    print("      wV1",dict(zip([keys[i] for i in idx],w['V1'][idx].round(2))),"\n      wVM",dict(zip([keys[i] for i in idx],w['VM'][idx].round(2))))
def fixed(nm,dct):
    w=np.zeros(len(keys))
    for k,v in dct.items(): w[keys.index(k)]=v
    assert abs(w.sum()-1)<1e-9
    out=[]
    for f in GR:
        G=DS[f]; rng=np.random.default_rng(0); D=G.shape[0]; diffs=[]
        for _ in range(2000):
            s=rng.choice(D,10,replace=False); g=G[s].sum(0); diffs.append(S(g,w)-S(g,ref))
        out.append(f"{f} {S(GR[f],w)-S(GR[f],ref):+.4f} (10-day p05 {np.percentile(diffs,5):+.4f})")
    print(f"FIXED {nm:46s} "+" | ".join(out))
zoo=["FBn3","HLa","HLb","HLc5","HLd_tau30","HLg_lag6","GLtau30","HLf_lag0"]
for we in (.8,.7,.65,.6,.55,.5):
    fixed(f"ens{we} + equal zoo8(no AnEnR)",{"ens":we,**{k:(1-we)/len(zoo) for k in zoo}})
    fixed(f"ens{we} + equal zoo8+AnEnR",{"ens":we,**{k:(1-we)/(len(zoo)+1) for k in zoo+["AnEnR"]}})
fixed("ens.7 FBn3.3",{"ens":.7,"FBn3":.3})
fixed("ens.7 FBn3.2 AnEnR.1",{"ens":.7,"FBn3":.2,"AnEnR":.1})
fixed("ens.8 AnEnR.2",{"ens":.8,"AnEnR":.2})
fixed("ens.7 FBn3.15 HLb.15",{"ens":.7,"FBn3":.15,"HLb":.15})
fixed("ens.65 HLb.15 HLd.1 GLtau30.1",{"ens":.65,"HLb":.15,"HLd_tau30":.1,"GLtau30":.1})
