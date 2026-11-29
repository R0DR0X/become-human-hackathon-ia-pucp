import os, sys, time, numpy as np, pandas as pd
R="/home/rodrigo/become-human-hackathon-ia-pucp/train"; os.chdir(R); sys.path[:0]=[R]
from common import load, splits, gfs_to_wrf, hours, lag_index
SC=tuple(range(0,24,3))
class Ctx:
    def __init__(s):
        d=load(); s.d=d; s.t=d["ttr"]; s.X=d["Xtr"]; s.n=len(s.t); s.hh=hours(s.t)
        s.G=gfs_to_wrf(s.X,d).reshape(s.n,-1,4); s.Yf=d["Ytr"].reshape(s.n,-1,4)
        gi=np.abs(d["wlat"][:,None]-d["glat"][None]).argmin(1); gj=np.abs(d["wlon"][:,None]-d["glon"][None]).argmin(1)
        s.PI,s.PJ=[a.ravel() for a in np.meshgrid(gi,gj,indexing="ij")]; s.gid=s.PI*13+s.PJ; s.groups=np.unique(s.gid)
        s.tsd=(pd.to_datetime(s.t,format="%Y%m%d%H")-pd.Timestamp("2024-02-18")).total_seconds().values/86400.
        s.day=np.array([x[:8] for x in s.t]); s._l={}
        del d["Xte"]
    def lag(s,lags):
        lags=tuple(lags)
        if lags not in s._l: s._l[lags]=lag_index(s.t,list(lags))
        return s._l[lags]
    def rows(s,fold):
        tr,va=splits(s.t)[fold]; return np.flatnonzero(tr), np.flatnonzero(va&(s.hh%3==0))
def design(c,g_i0,g_j0,lags,ns):
    li=c.lag(lags); off=range(-(ns//2),ns//2+1)
    return np.concatenate([c.X[li[:,l]][:,np.clip(g_i0+di,0,16),np.clip(g_j0+dj,0,12)] for l in range(len(lags)) for di in off for dj in off],1).astype(np.float64)
def member(c,tri,pri,lags=(-2,-1,0,1,2),ns=3,sig=2.0,tau=None,lams=(0.03,),feat=None,wthr=1e-4,hoursel=SC,roww=None):
    """hour-local grouped ridge; returns {lam: P (len(pri),2450,4) float32} (pri must be scored rows). feat(A,c,g,i0,j0)->extra/replace design.
    roww: optional extra per-row weights (len n) or callable(h)->weights"""
    out={l:c.G[pri].copy() for l in lams}
    rec=np.ones(len(tri)) if tau is None else np.exp(-(c.tsd[tri].max()-c.tsd[tri])/tau)
    for g in c.groups:
        pix=np.flatnonzero(c.gid==g); i0,j0=c.PI[pix[0]],c.PJ[pix[0]]
        A=design(c,i0,j0,lags,ns)
        if feat is not None: A=feat(A,c,g,i0,j0,tri)
        Rt_all=(c.Yf[np.ix_(tri,pix)]-c.G[np.ix_(tri,pix)]).reshape(len(tri),-1).astype(np.float64)
        for h in hoursel:
            dh=np.minimum((c.hh[tri]-h)%24,(h-c.hh[tri])%24); w=rec*np.exp(-0.5*(dh/sig)**2)
            if roww is not None: w=w*roww[tri]
            pm=c.hh[pri]==h
            if not pm.any(): continue
            sel=w>wthr*w.max(); ww,At,Rt=w[sel],A[tri][sel],Rt_all[sel]; sw=ww.sum()
            mu=(ww[:,None]*At).sum(0)/sw; sd=np.sqrt((ww[:,None]*(At-mu)**2).sum(0)/sw)+1e-6
            Z=(At-mu)/sd; rm=(ww[:,None]*Rt).sum(0)/sw; Zw=Z*ww[:,None]
            e,Q=np.linalg.eigh(Zw.T@Z); QB=Q.T@(Zw.T@(Rt-rm)); ZpQ=((A[pri][pm]-mu)/sd)@Q
            for l in lams:
                out[l][np.ix_(np.flatnonzero(pm),pix)]+=((ZpQ/(np.maximum(e,0)+l*sw))@QB+rm).reshape(pm.sum(),len(pix),4)
    for l in lams:
        out[l]=out[l].reshape(len(pri),70,35,4); out[l][...,0]=np.clip(out[l][...,0],0,100)
    return out
