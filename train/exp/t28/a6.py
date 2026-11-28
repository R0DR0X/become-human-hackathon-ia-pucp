from lib import *
d=load(); t=d["ttr"]; Y=d["Ytr"]
zoo=["HLa","HLb","HLc5","HLd_tau30","HLg_lag6","GLtau30","HLf_lag0"]
for f in ("V1","VM"):
    tr,va=splits(t)[f]; tv=t[va]; Yv=Y[va]; P,e,r,h=best(f,tv,parts=True)
    Z=(r+sum(np.load(f"/tmp/fable/m_{n}_{f}.npy").astype(np.float32) for n in zoo))/8
    np.save(f"/tmp/fable/zoo8_{f}.npy",Z.astype(np.float16))
    m0=hours(tv)==0
    def fin(Pb):
        Pb=Pb.copy(); Pb[m0]=ALPHA*h[m0]+(1-ALPHA)*Pb[m0]; Pb[...,0]=np.clip(Pb[...,0],0,100); return Pb
    N=fin(0.6*e+0.4*Z); np.save(f"/tmp/fable/new_{f}.npy",N)
    print(f,"zoo8 alone",round(sc(Z,Yv,tv),4),"ens",round(sc(e,Yv,tv),4),"ref",round(sc(P,Yv,tv),4),"new",round(sc(N,Yv,tv),4))
    hh=hours(tv); day=np.array([s[:8] for s in tv])
    r_=lambda A,m:np.sqrt(((A-Yv)[m].astype(np.float64)**2).mean((0,1,2)))/C
    ms=hh%3==0; print("  per-var r ref",r_(P,ms).round(4),"new",r_(N,ms).round(4),"rel",(r_(N,ms)/r_(P,ms)-1).round(4))
    for k in range(3,24,3): print(f"  h{k:02d} rel change",(r_(N,hh==k)/r_(P,hh==k)-1).round(3), " ens-vs-zoo err corr",[round(float(np.corrcoef((e-Yv)[hh==k][...,v].ravel(),(Z-Yv)[hh==k][...,v].ravel())[0,1]),2) for v in range(4)])
    ud=np.unique(day)
    for a in range(0,len(ud),5):
        m=ms&np.isin(day,ud[a:a+5]); print(f"  days {ud[a]} ref {1-r_(P,m).mean():.4f} new {1-r_(N,m).mean():.4f} d {r_(P,m).mean()-r_(N,m).mean():+.4f}")
    # is the gain bias or variance? decompose fold hour x pixel bias for ens and zoo
    E_e=(e-Yv)[ms]; E_z=(Z-Yv)[ms]; h3=hh[ms]
    be=np.stack([E_e[h3==k].mean(0) for k in range(0,24,3)]); bz=np.stack([E_z[h3==k].mean(0) for k in range(0,24,3)])
    print("  fold hour-pixel bias RMS / C: ens",(np.sqrt((be[1:]**2).mean((0,1,2)))/C).round(3),"zoo",(np.sqrt((bz[1:]**2).mean((0,1,2)))/C).round(3),"corr",[round(float(np.corrcoef(be[1:,...,v].ravel(),bz[1:,...,v].ravel())[0,1]),2) for v in range(4)])
