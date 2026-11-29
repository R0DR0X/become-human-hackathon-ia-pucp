from lib import *
os.chdir(R)
from common import load, splits, hours
d=load(); t=d["ttr"]; Yall=d["Ytr"]; hall=hours(t)
np.set_printoptions(linewidth=200,precision=2,suppress=True)
for fold in ("V1","VM"):
    tr,va=splits(t)[fold]; z=ld(fold); Y=z["Y"].astype(np.float64); h=hrs(z["t"]); P=c15a(z).astype(np.float64)
    print(f"\n=== {fold}: per hour, V and U: r if we predicted the fold's own hour-pixel mean (oracle clim) vs C15a r; train-clim r")
    for v in (3,2):
        row=[]
        for hh in range(3,24,3):
            k=h==hh; Yh=Y[k][...,v]; trm=Yall[tr&(hall==hh)][...,v].mean(0)
            row.append((hh,round(float(Yh.std(0).mean()*0+np.sqrt(((Yh-Yh.mean(0))**2).mean())/C[v]),2),round(float(np.sqrt(((Yh-trm)**2).mean())/C[v]),2),round(float(np.sqrt(((P[k][...,v]-Yh)**2).mean())/C[v]),2)))
        print(VARS[v],"(hour, oracle-clim r, train-clim r, C15a r):",row)
    # EOFs of training V at 21 UTC
    for hh in (21,12):
        Yt=Yall[tr&(hall==hh)][...,3].reshape(-1,2450).astype(np.float64); mu=Yt.mean(0); U,S,Vt=np.linalg.svd(Yt-mu,full_matrices=False)
        k=h==hh; ya=Y[k][...,3].reshape(-1,2450)-mu; pa=P[k][...,3].reshape(-1,2450)-mu; ty=ya@Vt[:20].T; tp=pa@Vt[:20].T
        tot=((pa-ya)**2).sum()
        print(f" V {hh:02d} UTC train EOF var frac (top10) {(S[:10]**2/(S**2).sum())}; cum20 {(S[:20]**2).sum()/(S**2).sum():.2f}")
        print(f"   val: share of truth var (about train mean) in top 5/20 EOFs {((ty[:,:5]**2).sum()/(ya**2).sum()):.2f}/{((ty**2).sum()/(ya**2).sum()):.2f}; share of ERROR in top 5/20 EOFs {(((tp-ty)[:,:5]**2).sum()/tot):.2f}/{(((tp-ty)**2).sum()/tot):.2f}")
        print("   per-EOF corr(pred PC, true PC) top10:",np.array([np.corrcoef(ty[:,i],tp[:,i])[0,1] for i in range(10)]), " lag-1-day autocorr of true PC:",np.array([np.corrcoef(ty[1:,i],ty[:-1,i])[0,1] for i in range(5)]), " of PC error:",np.array([np.corrcoef((tp-ty)[1:,i],(tp-ty)[:-1,i])[0,1] for i in range(5)]))
