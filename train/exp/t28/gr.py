from lib import *
import pandas as pd, time
d=load(); t=d["ttr"]; Y=d["Ytr"]; X=d["Xtr"]; N=len(t)
hh=hours(t); G=gfs_to_wrf(X,d).reshape(N,-1,4); Yf=Y.reshape(N,-1,4)
gi=np.abs(d["wlat"][:,None]-d["glat"][None]).argmin(1); gj=np.abs(d["wlon"][:,None]-d["glon"][None]).argmin(1)
PI,PJ=[a.ravel() for a in np.meshgrid(gi,gj,indexing="ij")]; gid=PI*13+PJ; groups=np.unique(gid)
tsd=(pd.to_datetime(t,format="%Y%m%d%H")-pd.Timestamp("2024-02-18")).total_seconds().values/86400.
def run(fold,lags=(-2,-1,0,1,2),ns=3,sig=None,tau=None,lam=0.03,hrs=range(0,24,3),extra=None,lamv=None,nl=0):
    """returns pred on val rows for scored hours only (others = interp GFS). sig: hour kernel width (None=global). tau: recency e-fold days"""
    tr,va=splits(t)[fold]; li=lag_index(t,list(lags)); tri=np.flatnonzero(tr); vai=np.flatnonzero(va)
    P=G[vai].copy()
    rec=np.ones(len(tri)) if tau is None else np.exp(-(tsd[tri].max()-tsd[tri])/tau)
    off=range(-(ns//2),ns//2+1)
    ang=2*np.pi*hh/24; harm=np.stack([f(k*ang) for k in (1,2,3) for f in (np.sin,np.cos)],1)
    for g in groups:
        pix=np.flatnonzero(gid==g); i0,j0=PI[pix[0]],PJ[pix[0]]
        cols=[X[li[:,l]][:,np.clip(i0+di,0,16),np.clip(j0+dj,0,12)] for l in range(len(lags)) for di in off for dj in off]
        A=np.concatenate(cols,1).astype(np.float64)
        A=np.c_[A,harm] if sig is None else A
        if extra is not None: A=np.c_[A,extra]
        if nl:
            c=X[:,i0,j0].astype(np.float64); c=(c-c[tri].mean(0))/c[tri].std(0); sp=np.sqrt(c[:,2]**2+c[:,3]**2)
            q=[c[:,i]*c[:,j] for i in range(4) for j in range(i,4)]+[sp,sp*c[:,2],sp*c[:,3],sp*c[:,0],sp*c[:,1]]
            if nl>1:
                m9=np.stack([X[:,np.clip(i0+di,0,16),np.clip(j0+dj,0,12)] for di in (-1,0,1) for dj in (-1,0,1)],1).astype(np.float64)
                gx=m9[:,[2,5,8]].mean(1)-m9[:,[0,3,6]].mean(1); gy=m9[:,[0,1,2]].mean(1)-m9[:,[6,7,8]].mean(1)
                gx=(gx-gx[tri].mean(0))/gx[tri].std(0); gy=(gy-gy[tri].mean(0))/gy[tri].std(0)
                q+=[gx[:,i]*c[:,j] for i in range(4) for j in (2,3)]+[gy[:,i]*c[:,j] for i in range(4) for j in (2,3)]
            A=np.c_[A,np.stack(q,1)]
        R=(Yf[:,pix]-G[:,pix]).reshape(N,-1).astype(np.float64)
        for h in ([None] if sig is None else hrs):
            if h is None: w=rec; pm=np.ones(len(vai),bool)
            else:
                dh=np.minimum((hh[tri]-h)%24,(h-hh[tri])%24); w=rec*np.exp(-0.5*(dh/sig)**2); pm=hh[vai]==h
            sel=w>1e-4*w.max(); ww=w[sel]; At=A[tri][sel]; Rt=R[tri][sel]
            sw=ww.sum(); mu=(ww[:,None]*At).sum(0)/sw; sd=np.sqrt((ww[:,None]*(At-mu)**2).sum(0)/sw)+1e-6
            Z=(At-mu)/sd; rm=(ww[:,None]*Rt).sum(0)/sw
            Zw=Z*ww[:,None]; Gm=Zw.T@Z; B=Zw.T@(Rt-rm)
            Zp=(A[vai][pm]-mu)/sd
            if lamv is None:
                coef=np.linalg.solve(Gm+lam*sw*np.eye(Gm.shape[0]),B); pr=Zp@coef+rm
            else:
                e,Q=np.linalg.eigh(Gm); QB=Q.T@B; pr=np.empty((pm.sum(),B.shape[1]))
                for v in range(4):
                    coef=Q@(QB[:,v::4]/(np.maximum(e,0)+lamv[v]*sw)[:,None]); pr[:,v::4]=Zp@coef+rm[v::4]
            P[np.ix_(np.flatnonzero(pm),pix)]+=pr.reshape(pm.sum(),len(pix),4)
    P=P.reshape(len(vai),70,35,4); P[...,0]=np.clip(P[...,0],0,100); return P
_cache={}
def ev(fold,Pn,name,ws=(0.2,0.3)):
    if fold not in _cache:
        tr,va=splits(t)[fold]; tv=t[va]; Yv=Y[va]; P,e,r,h=best(fold,tv,parts=True); _cache[fold]=(tv,Yv,P,e,r,h)
    tv,Yv,P,e,r,h=_cache[fold]; m=hours(tv)==0
    def bl(members,w):
        Pb=sum(wi*mi for wi,mi in zip(w,members)); Pb[m]=ALPHA*h[m]+(1-ALPHA)*Pb[m]; Pb[...,0]=np.clip(Pb[...,0],0,100); return sc(Pb,Yv,tv)
    s0=sc(P,Yv,tv)
    _,rr=score(Pn,Yv,tv)
    print(f"{name:34s} {fold} alone {sc(Pn,Yv,tv):.4f} (FBn3 {sc(r,Yv,tv):.4f}) r={[round(float(rr[v]/C[k]),3) for k,v in enumerate(['RH','T','U','V'])]} | repl w.2 {bl([e,Pn],[.8,.2])-s0:+.4f} w.3 {bl([e,Pn],[.7,.3])-s0:+.4f} w.4 {bl([e,Pn],[.6,.4])-s0:+.4f} | .7e+.15F+.15new {bl([e,r,Pn],[.7,.15,.15])-s0:+.4f} | FBn3 w.3 {bl([e,r],[.7,.3])-s0:+.4f}",flush=True)
if __name__=="__main__":
    for fold in ("V1","VM"):
        t0=time.time()
        ev(fold,run(fold),"global lam.03"); print(time.time()-t0)
        for sig in (1.0,2.0,3.0):
            for lam in (0.03,0.1,0.3):
                ev(fold,run(fold,sig=sig,lam=lam),f"hourlocal sig{sig} lam{lam}")
