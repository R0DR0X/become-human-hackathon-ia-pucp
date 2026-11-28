from lib import *
d=load(); t=d["ttr"]; Y=d["Ytr"]
print(d["Xtr"].shape,Y.shape,d["Xte"].shape,t[0],t[-1],d["tte"][0],d["tte"][-1])
for f in ("V1","VM"):
    tr,va=splits(t)[f]; tv=t[va]; Yv=Y[va]
    P,e,r,h=best(f,tv,parts=True)
    print(f,va.sum(),"ens",sc(e,Yv,tv),"ridge",sc(r,Yv,tv),"best",sc(P,Yv,tv), h.shape, np.isnan(h).mean())
    np.save(f"/tmp/fable/best_{f}.npy",P)
    # table hour x var normalized RMSE
    hh=hours(tv); E=(P-Yv).astype(np.float64)
    print("hour  "+"  ".join(["RH","T","U","V"])+"   | ens-only")
    for k in range(24):
        m=hh==k; rr=np.sqrt((E[m]**2).mean((0,1,2)))/C; re=np.sqrt(((e[m]-Yv[m]).astype(np.float64)**2).mean((0,1,2)))/C
        print(f"{k:02d}{'*' if k%3==0 else ' '} "+" ".join(f"{x:.3f}" for x in rr)+"  | "+" ".join(f"{x:.3f}" for x in re))
    m=hh%3==0; mse=(E[m]**2).mean((0,1,2)); print("share of MSE by scored hour (per var):")
    for k in range(0,24,3):
        mk=hh==k; print(k, ((E[mk]**2).mean((0,1,2))/8/mse).round(3))
