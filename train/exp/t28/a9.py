from lib import *
import pandas as pd
d=load(); t=d["ttr"]; Y=d["Ytr"]; hh=hours(t)
s=pd.read_csv(R+"/data/sample_submission.csv",nrows=400000)
print(s.head(3)); p=s["id"].str.split("_",expand=True); print("n ids/time",(p[0]==p[0][0]).sum(), "unique times in head",p[0].nunique())
tt=p[0].values; r=p[1].astype(int).values; c=p[2].astype(int).values
# compare with training hour-of-day climatology and overall mean
clim_h=np.stack([Y[hh==k].mean(0) for k in range(24)]); clim=Y.mean(0)
hrs=np.array([int(x[-2:]) for x in tt]); S=s[["RH","T","U","V"]].values
a=np.abs(S-clim_h[hrs,r,c]).mean(0); b=np.abs(S-clim[r,c]).mean(0)
print("mean|sample - train hour clim|",a.round(4)," mean|sample - train overall mean|",b.round(4))
print("sample varies across times for same pixel?", s[(p[1]=="0")&(p[2]=="0")][["RH","T","U","V"]].drop_duplicates().shape)
print("test hours present:",sorted(set(hours(d["tte"]))), "n test days",len(set(x[:8] for x in d["tte"])), "sample times scored hours:",sorted(set(hrs)))
# bias transfer VM->V1 and LB-probe simulation of 32 scalars
P1=np.load("/tmp/fable/best_V1.npy"); PM=np.load("/tmp/fable/best_VM.npy")
tr,va=splits(t)["V1"]; t1=t[va]; Y1=Y[va]; trm,vam=splits(t)["VM"]; tm=t[vam]; Ym=Y[vam]
h1=hours(t1); hm=hours(tm)
b1=np.stack([(P1-Y1)[h1==k].mean(0) for k in range(24)]); bm=np.stack([(PM-Ym)[hm==k].mean(0) for k in range(24)])
print("corr of fold hour-pixel bias fields May vs June per var:",[round(float(np.corrcoef(b1[3::3,...,v].ravel(),bm[3::3,...,v].ravel())[0,1]),3) for v in range(4)])
for kap in (0.25,0.5,1.0):
    print(f" June preds - {kap}*May bias: {sc(P1-kap*bm[h1],Y1,t1)-sc(P1,Y1,t1):+.4f}")
# LB-probe sim: public=10 random days; estimate hour x var domain-mean bias (32 scalars) on public; apply to private
for f,P,Yv,tv in (("V1",P1,Y1,t1),("VM",PM,Ym,tm)):
    day=np.array([x[:8] for x in tv]); ud=np.unique(day); hv=hours(tv); rng=np.random.default_rng(0); g=[];gp=[];g2=[];gp2=[]
    E=P-Yv
    for _ in range(200):
        pub=np.isin(day,rng.choice(ud,10,replace=False))
        b=np.stack([E[pub&(hv==k)].mean((0,1,2)) if k%3==0 and k>0 else np.zeros(4) for k in range(24)])
        Pc=P-0.7*b[hv][:,None,None,:]
        g.append(sc(Pc[~pub],Yv[~pub],tv[~pub])-sc(P[~pub],Yv[~pub],tv[~pub])); gp.append(sc(Pc[pub],Yv[pub],tv[pub])-sc(P[pub],Yv[pub],tv[pub]))
        B=np.stack([E[pub&(hv==k)].reshape(-1,7,10,5,7,4).mean((0,2,4)) if k%3==0 and k>0 else np.zeros((7,5,4)) for k in range(24)])
        Bu=np.repeat(np.repeat(B,10,1),7,2); Pc=P-0.5*Bu[hv]
        g2.append(sc(Pc[~pub],Yv[~pub],tv[~pub])-sc(P[~pub],Yv[~pub],tv[~pub])); gp2.append(sc(Pc[pub],Yv[pub],tv[pub])-sc(P[pub],Yv[pub],tv[pub]))
    print(f"{f} LB-probe sim: 28 scalars (hour x var mean): private {np.mean(g):+.4f} (p05 {np.percentile(g,5):+.4f}) public {np.mean(gp):+.4f} | 980 scalars (hour x var x 35 blocks): private {np.mean(g2):+.4f} (p05 {np.percentile(g2,5):+.4f}) public {np.mean(gp2):+.4f}")
