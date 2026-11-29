from lib import *
np.set_printoptions(linewidth=200,precision=3,suppress=True)
Z5=["HLc5","HLd_tau30","HLg_lag6","GLtau30","HLf_lag0"]
PV2=np.array([[.55,.45,0],[.40,.45,.15],[.55,.30,.15],[.55,.35,.10]],np.float32)
for fold in ("V1","VM"):
    z=ld(fold); Y=z["Y"]; t=z["t"]; h=hrs(t); m=h!=0; hm=h[m]
    zoo5=sum(z[k] for k in Z5)/5; zoo5[...,0]=np.clip(zoo5[...,0],0,100)
    def pv(zoo,W): return fin(W[:,0]*z["ens"]+W[:,1]*zoo+W[:,2]*z["LGBr"],z)
    a,c=c15a(z),c15c(z)
    for nm,P in (("C17a PV2+zoo8",pv(z["zoo8"],PV2)),("C17b PV2+zoo5",pv(zoo5,PV2)),("C15c with zoo5",pv(zoo5,np.tile([.55,.35,.10],(4,1)).astype(np.float32)))):
        print(fold,rep(nm+" vs C15a",P,a,z)); print(fold,rep(nm+" vs C15c",P,c,z))
        d=days(t); ud=np.unique(d); bl=[]
        for i in range(0,len(ud),5):
            k=np.isin(d,ud[i:i+5]); bl.append(round(sc(P[k],Y[k])[0]-sc(c[k],Y[k])[0],4))
        print("     5-day blocks vs C15c:",bl)
    # mean/anomaly budget of C15a and error correlation ens vs zoo8 (anomaly part)
    def split(P):
        P=P.astype(np.float64)[m]; mu=np.zeros_like(P)
        for hh in range(3,24,3): mu[hm==hh]=P[hm==hh].mean(0)
        return mu,P-mu
    ym,ya=split(Y); bm,ba=split(a); em,ea=split(z["ens"]); zm,za=split(z["zoo8"])
    tot=((a.astype(np.float64)[m]-Y[m])**2).mean((0,1,2))
    print(fold,"C15a non-00: share of MSE in period-mean part",((bm-ym)**2).mean((0,1,2))/tot,"| anomaly-part err corr ens~zoo8",[(lambda x,y:round(float((x*y).mean()/np.sqrt((x**2).mean()*(y**2).mean())),3))((ea-ya)[...,v],(za-ya)[...,v]) for v in range(4)],"| mean-part err corr ens~zoo8",[(lambda x,y:round(float((x*y).mean()/np.sqrt((x**2).mean()*(y**2).mean())),3))((em-ym)[...,v],(zm-ym)[...,v]) for v in range(4)])
    # noise expectation of the period-mean share if errors were pure day noise: 1/ndays * (1+2*rho1) approx
    nd=len(np.unique(days(t))); print("   n days",nd,"-> pure-noise expectation of mean share with lag-1 day autocorr 0.2:",round((1+2*0.2)/nd,3))
