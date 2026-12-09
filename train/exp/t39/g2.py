from lib import *
g=np.load("gram.npz"); MEM=list(g["mem"]); K=len(MEM)
T=np.zeros((4,K)); T[0,0]=1; T[1,1:9]=1/8; T[2,9]=1; T[3,10]=1     # ens, zoo8, LGBr, AnEnR
D={}
for f in ("V1","VM"):
    z=ld(f); P0=c15a(z); m0=hrs(z["t"])==0
    D[f]=dict(G=np.einsum("ai,dhvij,bj->dvab",T,g[f][:,1:],T), s00=np.stack([((P0[m0&(days(z["t"])==u)].astype(np.float64)-z["Y"][m0&(days(z["t"])==u)])**2).sum((0,1,2)) for u in np.unique(days(z["t"]))]), nd=np.array([(days(z["t"])==u).sum()*2450. for u in np.unique(days(z["t"]))]))
def sse(f,W):  # W (4 vars, 4 members) -> per-day SSE (D,4)
    return np.einsum("va,dvab,vb->dv",W,D[f]["G"],W)+D[f]["s00"]
def sc_(s,n): return 1-(np.sqrt(s.sum(0)/n.sum())/C).mean()
def ev(name,W):
    W=np.array(W,float); assert np.allclose(W.sum(1),1); out=[]
    for f in ("V1","VM"):
        s=sse(f,W); s0=sse(f,np.tile([.6,.4,0,0],(4,1))); n=D[f]["nd"]; rng=np.random.default_rng(0); Dn=len(n)
        df=[]; 
        for _ in range(3000):
            k=rng.choice(Dn,10,replace=False); df.append(sc_(s[k],n[k])-sc_(s0[k],n[k]))
        out.append(f"{f} {sc_(s,n)-sc_(s0,n):+.5f} (p5 {np.percentile(df,5):+.5f}) dr {np.round((np.sqrt(s.sum(0)/n.sum())-np.sqrt(s0.sum(0)/n.sum()))/C,4)}")
    print(f"{name:44s}",*out,sep=" | ")
ev("C15c (.55,.35,.10)",np.tile([.55,.35,.10,0],(4,1)))
ev("C15e all (.50,.40,.10)",np.tile([.50,.40,.10,0],(4,1)))
ev("all (.50,.35,.15)",np.tile([.50,.35,.15,0],(4,1)))
ev("all (.45,.40,.15)",np.tile([.45,.40,.15,0],(4,1)))
ev("all (.50,.50,0)",np.tile([.50,.50,0,0],(4,1)))
ev("PV1: T(.40,.45,.15) others C15c",[[.55,.35,.10,0],[.40,.45,.15,0],[.55,.35,.10,0],[.55,.35,.10,0]])
ev("PV2: RH(.55,.45,0) T(.40,.45,.15) U(.55,.30,.15) V(.55,.35,.10)",[[.55,.45,0,0],[.40,.45,.15,0],[.55,.30,.15,0],[.55,.35,.10,0]])
ev("PV3: RH(.50,.50,0) T(.35,.45,.20) U(.55,.30,.15) V(.50,.35,.15)",[[.50,.50,0,0],[.35,.45,.20,0],[.55,.30,.15,0],[.50,.35,.15,0]])
ev("PV4: PV2 + AnEnR .05 from zoo for T,V",[[.55,.45,0,0],[.40,.40,.15,.05],[.55,.30,.15,0],[.55,.30,.10,.05]])
# zoo composition: drop FBn3/HLa/HLb (zero weight in both folds' per-var fits)
T2=np.zeros((4,K)); T2[0,0]=1; T2[1,[4,5,6,7,8]]=1/5; T2[2,9]=1; T2[3,10]=1
for f in D: D[f]["G"]=np.einsum("ai,dhvij,bj->dvab",T2,g[f][:,1:],T2)
print("--- zoo5 = mean(HLc5,HLd_tau30,HLg_lag6,GLtau30,HLf_lag0) in place of zoo8 (reference stays C15a with zoo8: recomputed below)")
S5={f:sse(f,np.tile([.6,.4,0,0],(4,1))) for f in D}; S5c={f:sse(f,np.tile([.55,.35,.1,0],(4,1))) for f in D}
S5p={f:sse(f,np.array([[.55,.45,0,0],[.40,.45,.15,0],[.55,.30,.15,0],[.55,.35,.10,0]])) for f in D}
for f in D: D[f]["G"]=np.einsum("ai,dhvij,bj->dvab",T,g[f][:,1:],T)
for f in D:
    s0=sse(f,np.tile([.6,.4,0,0],(4,1))); n=D[f]["nd"]
    print(f, "zoo5 as C15a %+.5f | zoo5 as C15c %+.5f | zoo5 as PV2 %+.5f"%(sc_(S5[f],n)-sc_(s0,n),sc_(S5c[f],n)-sc_(s0,n),sc_(S5p[f],n)-sc_(s0,n)))
