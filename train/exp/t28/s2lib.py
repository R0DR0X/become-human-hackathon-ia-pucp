from lib import *
import pandas as pd
d=load(); t=d["ttr"]; Y=d["Ytr"]; X=d["Xtr"]; N=len(t)
hh=hours(t); day=np.array([s[:8] for s in t]); udays=np.unique(day)
LAMS=[0.01,0.03,0.1,0.3,1,3,10,30]
def pcs(M,fit,k):
    mu=M[fit].mean(0); sd=M[fit].std(0)+1e-6; Z=(M-mu)/sd
    U,S,Vt=np.linalg.svd(Z[fit],full_matrices=False)
    return (Z@Vt[:k].T)/ (S[:k]/np.sqrt(fit.sum()))  # whitened scores
def fold_setup(f):
    tr,va=splits(t)[f]
    z=np.load(f"{O}/t23/FBn3oof_{f.lower()}.npz"); assert (z["t"][:N]==t).all()
    Roof=(Y-z["P"][:N].astype(np.float32)).reshape(N,-1)
    return tr,va,Roof
def stage2(F,tr,va,R,win=1,lams=LAMS,nblk=5,perhour=True):
    """per-target-hour ridge R~F. returns dict lam->pred on va rows (nva, 9800), and CV sse (lam,4) on train"""
    k=F.shape[1]; out={l:np.zeros((va.sum(),R.shape[1]),np.float32) for l in lams}
    trd=np.unique(day[tr]); blk=np.array_split(trd,nblk); cv=np.zeros((len(lams),4))
    vi=np.flatnonzero(va)
    groups=range(24) if perhour else [None]
    for h in groups:
        if h is None: fm=tr.copy(); pm=np.ones(N,bool)
        else:
            dh=np.minimum((hh-h)%24,(h-hh)%24); fm=tr&(dh<=win); pm=hh==h
        def solve(fitm):
            A=np.c_[F[fitm],np.ones(fitm.sum())].astype(np.float64); B=R[fitm].astype(np.float64)
            G=A.T@A; AB=A.T@B; n=fitm.sum()
            res=[]
            for l in lams:
                reg=l*n*np.eye(k+1); reg[-1,-1]=0
                res.append(np.linalg.solve(G+reg,AB))
            return res
        for b in blk:
            fitm=fm&~np.isin(day,b); tst=tr&pm&np.isin(day,b)&(hh%3==0)
            if tst.sum()==0: continue
            W=solve(fitm); At=np.c_[F[tst],np.ones(tst.sum())]
            for i,w in enumerate(W):
                e=(At@w-R[tst]).reshape(tst.sum(),-1,4); cv[i]+=(e**2).sum((0,1))
        W=solve(fm); pv=va&pm; At=np.c_[F[pv],np.ones(pv.sum())]
        loc=np.searchsorted(vi,np.flatnonzero(pv))
        for l,w in zip(lams,W): out[l][loc]=(At@w).astype(np.float32)
    # baseline cv sse (zero correction)
    tst=tr&(hh%3==0); base=(R[tst].reshape(tst.sum(),-1,4).astype(np.float64)**2).sum((0,1))
    return out,cv,base
def report(name,f,out,cv,base,va,tr,ret=False):
    tv=t[va]; Yv=Y[va]; P,e,r,h=best(f,tv,parts=True)
    s_r=sc(r,Yv,tv); s_b=sc(P,Yv,tv)
    li=[int(np.argmin(cv[:,v])) for v in range(4)]
    S=np.stack([out[LAMS[li[v]]].reshape(va.sum(),70,35,4)[...,v] for v in range(4)],-1)
    cvgain=[round(float(1-np.sqrt(cv[li[v],v]/base[v])),4) for v in range(4)]
    def blend(S,c=1.0):
        r2=r+c*S; r2[...,0]=np.clip(r2[...,0],0,100); Pn=0.8*e+0.2*r2; m=hours(tv)==0; Pn[m]=ALPHA*h[m]+(1-ALPHA)*Pn[m]; Pn[...,0]=np.clip(Pn[...,0],0,100); return Pn
    def add(S,c):
        Pn=P+c*S; m=hours(tv)==0; Pn[m]=P[m]; Pn[...,0]=np.clip(Pn[...,0],0,100); return Pn
    rs=np.clip(r+S,[0,-1e9,-1e9,-1e9],[100,1e9,1e9,1e9])
    line=f"{name:28s} {f} lamCV={[LAMS[i] for i in li]} cvRMSEred={cvgain} | ridge+S {sc(rs,Yv,tv)-s_r:+.4f} | blend(w.2) {sc(blend(S),Yv,tv)-s_b:+.4f} | best+c*S: " + " ".join(f"c{c}:{sc(add(S,c),Yv,tv)-s_b:+.4f}" for c in (0.2,0.4,0.6,1.0))
    print(line,flush=True)
    if ret: return S
