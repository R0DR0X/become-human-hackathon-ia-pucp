from lib import *
d=load(); t=d["ttr"]; Y=d["Ytr"]
for f in ("V1","VM"):
    tr,va=splits(t)[f]; tv=t[va]; Yv=Y[va]; P=np.load(f"/tmp/fable/best_{f}.npy")
    hh=hours(tv); day=np.array([s[:8] for s in tv]); m=hh%3==0
    E=(P-Yv)[m].astype(np.float64); dd=day[m]; h3=hh[m]
    tot=(E**2).mean((0,1,2))
    base=1-(np.sqrt(tot)/C).mean()
    def gain(Erem,lab):
        s=1-(np.sqrt((Erem**2).mean((0,1,2)))/C).mean(); print(f"{f} oracle remove {lab:38s} +{s-base:.4f}  frac MSE removed {(1-(Erem**2).mean((0,1,2))/tot).round(3)}")
    gain(E-E.mean((1,2),keepdims=True),"frame domain-mean")
    # frame linear plane + low-order (4x2 block means)
    B=E.reshape(E.shape[0],7,10,5,7,4).mean((2,4)); Bu=np.repeat(np.repeat(B,10,1),7,2); gain(E-Bu,"frame 7x5 block means(30x21km)")
    B=E.reshape(E.shape[0],14,5,7,5,4).mean((2,4)); Bu=np.repeat(np.repeat(B,5,1),5,2); gain(E-Bu,"frame 14x7 block means(15km)")
    Em=E.copy()
    for x in np.unique(dd): Em[dd==x]-=E[dd==x].mean(0,keepdims=True)
    gain(Em,"day-mean per pixel")
    Em=E.copy()
    for x in np.unique(dd): Em[dd==x]-=E[dd==x].mean((0,1,2),keepdims=True)
    gain(Em,"day-mean domain-mean (4 scalars/day)")
    Em=E.copy()
    for k in range(0,24,3): Em[h3==k]-=E[h3==k].mean(0,keepdims=True)
    gain(Em,"hour x pixel fold bias")
    Em=E.copy()
    for k in range(0,24,3): Em[h3==k]-=E[h3==k].mean((0,1,2),keepdims=True)
    gain(Em,"hour x var fold bias (32 scalars)")
    # EOF spectrum of error per variable: fraction of error variance in top k EOFs
    for v in range(4):
        A=E[...,v].reshape(E.shape[0],-1); s=np.linalg.svd(A,compute_uv=False)**2; c=np.cumsum(s)/s.sum()
        print(f"   {f} var{v} err EOF cumfrac k=1,2,3,5,10,20,50:",c[[0,1,2,4,9,19,49]].round(3))
    # hour-to-hour error correlation within day (lag 3h,6h,12h) on scored frames
    for lag in (1,2,4):
        cs=[]
        for x in np.unique(dd):
            A=E[dd==x]
            if len(A)==8: cs.append([(A[:-lag,...,v]*A[lag:,...,v]).sum()/np.sqrt((A[:-lag,...,v]**2).sum()*(A[lag:,...,v]**2).sum()) for v in range(4)])
        print(f"   {f} within-day err corr lag {3*lag}h:",np.mean(cs,0).round(3))
    # day-to-day: corr of day-mean error fields day d vs d+1
    ud=np.unique(dd); DM=np.stack([E[dd==x].mean(0) for x in ud]); 
    print(f"   {f} day-mean err corr lag1d:",[(round(float(np.mean([(DM[i,...,v]*DM[i+1,...,v]).sum()/np.sqrt((DM[i,...,v]**2).sum()*(DM[i+1,...,v]**2).sum()) for i in range(len(ud)-1)])),3)) for v in range(4)])
    # week trend of score
    for a in range(0,len(ud),5):
        sel=np.isin(dd,ud[a:a+5]); print(f"   {f} days {ud[a]}..: score {1-(np.sqrt((E[sel]**2).mean((0,1,2)))/C).mean():.4f}  r={ (np.sqrt((E[sel]**2).mean((0,1,2)))/C).round(3)}")
