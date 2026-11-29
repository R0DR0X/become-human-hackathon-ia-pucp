from lib import *
np.set_printoptions(linewidth=200,precision=3,suppress=True)
MEM=["ens","FBn3","HLa","HLb","HLc5","HLd_tau30","HLg_lag6","GLtau30","HLf_lag0","LGBr","AnEnR"]
FAM={"ens":["ens"],"zooNR":["FBn3","HLa","HLb","HLc5","HLg_lag6","HLf_lag0"],"HLd_tau30":["HLd_tau30"],"GLtau30":["GLtau30"],"LGBr":["LGBr"],"zoo8":MEM[1:9]}
RES={}
for fold in ("V1","VM"):
    z=ld(fold); Y=z["Y"].astype(np.float64); t=z["t"]; h=hrs(t); m=h!=0; hm=h[m]; Ym=Y[m]
    def split(P):
        P=P.astype(np.float64)[m]; mu=np.zeros_like(P)
        for hh in range(3,24,3): mu[hm==hh]=P[hm==hh].mean(0)
        return mu,P-mu
    ym,ya=split(Y)
    F={k:sum(np.clip(z[n].astype(np.float64),[0,-1e9,-1e9,-1e9],[100,1e9,1e9,1e9]) for n in v)/len(v) for k,v in FAM.items()}
    S={k:split(v) for k,v in F.items()}
    keys=list(FAM)
    print(f"\n=== {fold}: per family: MEAN-part error r (per-var, sqrt(mean (m_i - ybar)^2)/C) and ANOMALY-part r")
    for k in keys:
        print(f"  {k:10s} mean-part {(np.sqrt(((S[k][0]-ym)**2).mean((0,1,2)))/C)}  anom-part {(np.sqrt(((S[k][1]-ya)**2).mean((0,1,2)))/C)}")
    def comb(wm,wa):
        mu=sum(w*S[k][0] for k,w in wm.items()); an=sum(w*S[k][1] for k,w in wa.items())
        Q=c15a(z).astype(np.float64); Q[m]=mu+an; Q[...,0]=np.clip(Q[...,0],0,100); return Q.astype(np.float32)
    base=c15a(z); A={"ens":.6,"zoo8":.4}
    print(rep("  check (same weights)",comb(A,A),base,z))
    for nm,wm in (("mean: ens.4 zoo8.6",{"ens":.4,"zoo8":.6}),("mean: ens.2 zoo8.8",{"ens":.2,"zoo8":.8}),("mean: zoo8",{"zoo8":1}),("mean: ens.4 zoo8.3 GLtau30.3",{"ens":.4,"zoo8":.3,"GLtau30":.3}),("mean: ens.3 GL.35 HLd.35",{"ens":.3,"GLtau30":.35,"HLd_tau30":.35}),("mean: GL.5 HLd.5",{"GLtau30":.5,"HLd_tau30":.5}),("mean: ens.5 GL.25 HLd.25",{"ens":.5,"GLtau30":.25,"HLd_tau30":.25}),("mean: ens.4 GL.2 HLd.2 LGBr.2",{"ens":.4,"GLtau30":.2,"HLd_tau30":.2,"LGBr":.2}),("mean: ens.8 zoo8.2",{"ens":.8,"zoo8":.2})):
        print(rep(f"  {nm:32s} anom C15a",comb(wm,A),base,z))
    for nm,wa in (("anom: ens.7 zoo8.3",{"ens":.7,"zoo8":.3}),("anom: ens.5 zoo8.5",{"ens":.5,"zoo8":.5}),("anom: ens.55 zoo8.35 LGBr.1",{"ens":.55,"zoo8":.35,"LGBr":.1})):
        print(rep(f"  {nm:32s} mean C15a",comb(A,wa),base,z))
    RES[fold]=(S,ym,ya)
