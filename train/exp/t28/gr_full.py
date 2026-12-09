"""Reference implementation of the hour-local grouped ridge zoo (T28). Fits on `fit` rows, predicts `pred` rows of train+test.
Usage: python gr_full.py            -> checks one member against the V1 validation file, then writes zoo7 test predictions."""
from lib import *
import pandas as pd
d=load(); ntr=len(d["ttr"]); Xall=np.concatenate([d["Xtr"],d["Xte"]]); tall=np.concatenate([d["ttr"],d["tte"]]); NA=len(tall)
hh=hours(tall); G=gfs_to_wrf(Xall,d).reshape(NA,-1,4); Yf=d["Ytr"].reshape(ntr,-1,4)
gi=np.abs(d["wlat"][:,None]-d["glat"][None]).argmin(1); gj=np.abs(d["wlon"][:,None]-d["glon"][None]).argmin(1)
PI,PJ=[a.ravel() for a in np.meshgrid(gi,gj,indexing="ij")]; gid=PI*13+PJ; groups=np.unique(gid)
tsd=(pd.to_datetime(tall,format="%Y%m%d%H")-pd.Timestamp("2024-02-18")).total_seconds().values/86400.
ang=2*np.pi*hh/24; harm=np.stack([f(k*ang) for k in (1,2,3) for f in (np.sin,np.cos)],1)
ZOO={"HLa":dict(sig=1.0,lam=0.1),"HLb":dict(sig=2.0,lam=0.03),"HLc5":dict(sig=2.0,lam=0.1,ns=5),"HLd_tau30":dict(sig=2.0,lam=0.1,tau=30.),
     "HLg_lag6":dict(sig=2.0,lam=0.1,lags=(-6,-3,-1,0,1,3,6)),"GLtau30":dict(lam=0.03,tau=30.),"HLf_lag0":dict(sig=2.0,lam=0.03,lags=(0,))}
def member(tri,pri,lags=(-2,-1,0,1,2),ns=3,sig=None,tau=None,lam=0.03):
    li=np.concatenate([lag_index(d["ttr"],list(lags)),lag_index(d["tte"],list(lags))+ntr])
    P=G[pri].copy(); rec=np.ones(len(tri)) if tau is None else np.exp(-(tsd[tri].max()-tsd[tri])/tau); off=range(-(ns//2),ns//2+1)
    for g in groups:
        pix=np.flatnonzero(gid==g); i0,j0=PI[pix[0]],PJ[pix[0]]
        A=np.concatenate([Xall[li[:,l]][:,np.clip(i0+di,0,16),np.clip(j0+dj,0,12)] for l in range(len(lags)) for di in off for dj in off],1).astype(np.float64)
        if sig is None: A=np.c_[A,harm]
        Rt_all=(Yf[np.ix_(tri,pix)]-G[np.ix_(tri,pix)]).reshape(len(tri),-1).astype(np.float64)
        for h in ([None] if sig is None else range(0,24,3)):
            if h is None: w=rec; pm=np.ones(len(pri),bool)
            else:
                dh=np.minimum((hh[tri]-h)%24,(h-hh[tri])%24); w=rec*np.exp(-0.5*(dh/sig)**2); pm=hh[pri]==h
            if not pm.any(): continue
            sel=w>1e-4*w.max(); ww=w[sel]; At=A[tri][sel]; Rt=Rt_all[sel]
            sw=ww.sum(); mu=(ww[:,None]*At).sum(0)/sw; sd=np.sqrt((ww[:,None]*(At-mu)**2).sum(0)/sw)+1e-6
            Z=(At-mu)/sd; rm=(ww[:,None]*Rt).sum(0)/sw; Zw=Z*ww[:,None]
            coef=np.linalg.solve(Zw.T@Z+lam*sw*np.eye(Z.shape[1]),Zw.T@(Rt-rm))
            P[np.ix_(np.flatnonzero(pm),pix)]+=(((A[pri][pm]-mu)/sd)@coef+rm).reshape(pm.sum(),len(pix),4)
    P=P.reshape(len(pri),70,35,4); P[...,0]=np.clip(P[...,0],0,100); return P
if __name__=="__main__":
    tr,va=splits(d["ttr"])["V1"]; P=member(np.flatnonzero(tr),np.flatnonzero(va),**ZOO["HLb"]); ref=np.load("/tmp/fable/m_HLb_V1.npy").astype(np.float32)
    m=hours(d["ttr"][va])%3==0; print("check HLb V1 max|diff| on scored hours",np.abs(P[m]-ref[m]).max(0).max(0).max(0))
    tri=np.arange(ntr); pri=np.arange(ntr,NA); acc=np.load(O+"/fam2/FBn3_full_test.npy").astype(np.float32); acc[...,0]=np.clip(acc[...,0],0,100)
    for n,c in ZOO.items():
        Pm=member(tri,pri,**c); acc+=Pm; print(n,"done",Pm.mean((0,1,2)).round(3),flush=True)
    Z=acc/8; np.save("/tmp/fable/zoo8_full_test.npy",Z.astype(np.float32))
    ms=hours(d["tte"])%3==0; F=np.load(O+"/fam2/FBn3_full_test.npy").astype(np.float32)
    print("zoo8 test saved",Z.shape,"mean|zoo8-FBn3| scored hours",np.abs(Z-F)[ms].mean((0,1,2)).round(3),"means zoo",Z[ms].mean((0,1,2)).round(3),"FBn3",F[ms].mean((0,1,2)).round(3))
