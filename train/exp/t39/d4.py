from lib import *
import glob
st=np.load(glob.glob("/home/rodrigo/become-human-hackathon-ia-pucp/data/**/static.npz",recursive=True)[0]); dem=st["dem"]
np.set_printoptions(linewidth=220,precision=2,suppress=True)
TOP={}
for fold in ("V1","VM"):
    z=ld(fold); Y=z["Y"].astype(np.float64); t=z["t"]; h=hrs(t); P=c15a(z).astype(np.float64); m=h!=0; hm=h[m]
    for v in (2,3):
        E=(P-Y)[m][...,v]; mse=(E**2).mean(0); o=np.argsort(mse.ravel())[::-1]; cs=np.cumsum(mse.ravel()[o])/mse.sum()
        Ya=Y[m][...,v].copy(); Pa=P[m][...,v].copy()
        for hh in range(3,24,3): mu=Ya[hm==hh].mean(0); Ya[hm==hh]-=mu; Pa[hm==hh]-=mu
        vy=(Ya**2).mean(0); 
        print(f"{fold} {VARS[v]}: SSE share of top 1%/2%/5%/10%/20% pixels: {cs[[24,48,122,244,489]].round(3)}; truth-anom var share of same pixels: {(np.cumsum(vy.ravel()[o])/vy.sum())[[24,48,122,244,489]].round(3)}")
        top=o[:122]; TOP[(fold,v)]=set(top.tolist())
        k=np.zeros(2450,bool); k[top]=True; k=k.reshape(70,35)
        e=E[:,k]; ya=Ya[:,k]; pa=Pa[:,k]
        print(f"    top5% pixels: mean elev {dem[k].mean():.0f} (all {dem.mean():.0f}); rmse {np.sqrt((e**2).mean()):.2f}; truth anom sd {ya.std():.2f}; pred anom sd {pa.std():.2f}; corr {np.corrcoef(ya.ravel(),pa.ravel())[0,1]:.2f}; bias^2 share {(e.mean(0)**2).mean()/(e**2).mean():.2f}; truth mean {Y[m][...,v][:,k].mean():.2f} pred mean {P[m][...,v][:,k].mean():.2f}; truth abs max {np.abs(Y[m][...,v][:,k]).max():.1f}")
        print("    by hour (h, truth mean, pred mean, truth sd, rmse):",[(hh,round(float(Y[m][...,v][hm==hh][:,k].mean()),1),round(float(P[m][...,v][hm==hh][:,k].mean()),1),round(float(Y[m][...,v][hm==hh][:,k].std()),1),round(float(np.sqrt((e[hm==hh]**2).mean())),1)) for hh in range(3,24,3)])
        # score gain if those pixels were replaced by fold-hour-mean (oracle clim) / if error there was scaled to domain-average r
        print("    rows(south=0)/cols of top pixels: rows",np.bincount(top//35//7,minlength=10),"cols",np.bincount(top%35//5,minlength=7))
for v in (2,3): print(VARS[v],"overlap of top5% pixel sets V1 vs VM:",len(TOP[("V1",v)]&TOP[("VM",v)]),"/122")
