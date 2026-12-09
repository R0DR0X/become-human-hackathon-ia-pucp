from gr import *
cfgs={
 "HLa":dict(sig=1.0,lam=0.1),
 "HLb":dict(sig=2.0,lam=0.03),
 "HLc5":dict(sig=2.0,lam=0.1,ns=5),
 "HLd_tau30":dict(sig=2.0,lam=0.1,tau=30.),
 "HLe_tau60":dict(sig=2.0,lam=0.1,tau=60.),
 "HLf_lag0":dict(sig=2.0,lam=0.03,lags=(0,)),
 "HLg_lag6":dict(sig=2.0,lam=0.1,lags=(-6,-3,-1,0,1,3,6)),
 "GLtau30":dict(lam=0.03,tau=30.),
 "GLtau15":dict(lam=0.1,tau=15.),
 "HLh_tau15":dict(sig=3.0,lam=0.3,tau=15.),
}
for fold in ("V1","VM"):
    for n,c in cfgs.items():
        P=run(fold,**c); np.save(f"/tmp/fable/m_{n}_{fold}.npy",P.astype(np.float16)); ev(fold,P,n+str(c))
