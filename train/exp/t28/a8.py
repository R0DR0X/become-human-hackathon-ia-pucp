from gr import *
import gr
# regime-local weighting: extra per-sample weights from similarity in domain-wide GFS PCs. Implemented by clustering val samples
# into regimes (k-means on whitened top PCs of lag-0 GFS incl. hour harmonics) and fitting one weighted hour-local ridge per regime.
def run_regime(fold,kreg=6,npc=8,bw=1.5,sig=2.0,lam=0.1,lags=(-2,-1,0,1,2),seed=0):
    tr,va=splits(t)[fold]; tri=np.flatnonzero(tr); vai=np.flatnonzero(va); li=lag_index(t,list(lags))
    Xf=X.reshape(N,-1); mu=Xf[tri].mean(0); sd=Xf[tri].std(0)+1e-6; Z=(Xf-mu)/sd
    U,S,Vt=np.linalg.svd(Z[tri],full_matrices=False); Sc=(Z@Vt[:npc].T)/(S[:npc]/np.sqrt(len(tri)))
    rng=np.random.default_rng(seed); cen=Sc[rng.choice(tri,kreg,replace=False)]
    for _ in range(20):
        lab=((Sc[:,None]-cen[None])**2).sum(-1).argmin(1); cen=np.stack([Sc[tri][lab[tri]==k].mean(0) if (lab[tri]==k).any() else cen[k] for k in range(kreg)])
    P=G[vai].copy(); off=(-1,0,1)
    D2=((Sc[tri][:,None]-cen[None])**2).sum(-1)/npc   # (ntr,kreg) mean sq dist
    for g in groups:
        pix=np.flatnonzero(gid==g); i0,j0=PI[pix[0]],PJ[pix[0]]
        A=np.concatenate([X[li[:,l]][:,np.clip(i0+di,0,16),np.clip(j0+dj,0,12)] for l in range(len(lags)) for di in off for dj in off],1).astype(np.float64)
        R=(Yf[:,pix]-G[:,pix]).reshape(N,-1).astype(np.float64)
        for h in range(0,24,3):
            dh=np.minimum((hh[tri]-h)%24,(h-hh[tri])%24); wh=np.exp(-0.5*(dh/sig)**2)
            for k in range(kreg):
                pm=(hh[vai]==h)&(lab[vai]==k)
                if not pm.any(): continue
                w=wh*np.exp(-0.5*D2[:,k]/bw**2); sel=w>1e-4*w.max(); ww=w[sel]; At=A[tri][sel]; Rt=R[tri][sel]
                sw=ww.sum(); m_=(ww[:,None]*At).sum(0)/sw; s_=np.sqrt((ww[:,None]*(At-m_)**2).sum(0)/sw)+1e-6
                Zt=(At-m_)/s_; rm=(ww[:,None]*Rt).sum(0)/sw; Zw=Zt*ww[:,None]
                coef=np.linalg.solve(Zw.T@Zt+lam*sw*np.eye(Zt.shape[1]),Zw.T@(Rt-rm))
                P[np.ix_(np.flatnonzero(pm),pix)]+=(((A[vai][pm]-m_)/s_)@coef+rm).reshape(pm.sum(),len(pix),4)
    P=P.reshape(len(vai),70,35,4); P[...,0]=np.clip(P[...,0],0,100); return P
for fold in ("V1","VM"):
    Z8=np.load(f"/tmp/fable/zoo8_{fold}.npy").astype(np.float32)
    ev(fold,Z8,"zoo8")
    for nm,c in {"RLa":dict(kreg=6,bw=1.5,lam=0.1),"RLb":dict(kreg=10,bw=1.0,lam=0.3,seed=1),"RLc":dict(kreg=4,bw=2.0,lam=0.1,seed=2,sig=3.0)}.items():
        P=run_regime(fold,**c); np.save(f"/tmp/fable/m_{nm}_{fold}.npy",P.astype(np.float16)); ev(fold,P,nm+str(c))
        tv,Yv,Pb,e,r,h=gr._cache[fold]
        Zn=(8*Z8+P)/9; print("     zoo8+this alone",round(sc(Zn,Yv,tv),4))
