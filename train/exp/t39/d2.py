from lib import *
st=np.load("/home/rodrigo/become-human-hackathon-ia-pucp/data/static.npz") if os.path.exists("/home/rodrigo/become-human-hackathon-ia-pucp/data/static.npz") else None
import glob
dem=np.load(glob.glob("/home/rodrigo/become-human-hackathon-ia-pucp/data/**/static.npz",recursive=True)[0])["dem"].astype(np.float64)
def bands(e):
    """e (n,70,35) -> list of band fields: domain mean, 30km blocks (10x7 px) - dm, 15km (5x5 px...use 5x7->5x5?) , rest"""
    n=e.shape[0]; dm=e.mean((1,2),keepdims=True)+0*e
    b30=np.repeat(np.repeat(e.reshape(n,7,10,5,7).mean((2,4)),10,1),7,2)
    b9=np.repeat(np.repeat(e[:,:,:35].reshape(n,14,5,7,5).mean((2,4)),5,1),5,2)   # 15x15 km
    return [dm,b30-dm,b9-b30,e-b9]
for fold in ("V1","VM"):
    z=ld(fold); Y=z["Y"].astype(np.float64); t=z["t"]; h=hrs(t); d=days(t); P=c15a(z).astype(np.float64)
    print(f"\n=== {fold}: per band (domain mean | 30km blocks | 15km blocks | <15km): share of truth-anomaly var, share of err var, corr(pred anom, truth anom), err/truth var")
    for v in (2,3,1,0):
        m=h!=0; hm=h[m]
        Ya=Y[m][...,v].copy(); Pa=P[m][...,v].copy()
        for hh in range(3,24,3):   # anomalies vs fold hour-pixel mean of TRUTH (same removed from both -> error unchanged)
            mu=Ya[hm==hh].mean(0); Ya[hm==hh]-=mu; Pa[hm==hh]-=mu
        E=Pa-Ya; by,bp,be=bands(Ya),bands(Pa),bands(E); ty=(Ya**2).mean(); te=(E**2).mean()
        print(f" {VARS[v]}: truth-var share {[round((b**2).mean()/ty,2) for b in by]} err share {[round((b**2).mean()/te,2) for b in be]} corr {[round((a*b).mean()/np.sqrt((a**2).mean()*(b**2).mean()),2) for a,b in zip(bp,by)]} unexplained {[round((b**2).mean()/(a**2).mean(),2) for a,b in zip(by,be)]}  | total err/truth-anom var {te/ty:.2f}, truth anom sd {np.sqrt(ty):.2f}")
        if v in (2,3):
            # persistence of truth anomaly & error: lag 3h within day, lag 24h same hour, per band
            ud=np.unique(d[m]); idx={(dd,hh):i for i,(dd,hh) in enumerate(zip(d[m],hm))}
            def ac(F,lagh):
                num=den=0.
                for (dd,hh),i in idx.items():
                    if lagh==3: j=idx.get((dd,hh+3))
                    else:
                        k=np.searchsorted(ud,dd); j=idx.get((ud[k+1],hh)) if k+1<len(ud) else None
                    if j is None: continue
                    num+=(F[i]*F[j]).sum(); den+=np.sqrt((F[i]**2).sum()*(F[j]**2).sum())
                return round(num/den,2)
            print(f"    truth-anom autocorr lag3h {[ac(b,3) for b in by]} lag24h {[ac(b,24) for b in by]} | error autocorr lag3h {[ac(b,3) for b in be]} lag24h {[ac(b,24) for b in be]}")
    # terrain classes for wind error (non-00)
    m=h!=0; E=(P-Y)[m]; gy,gx=np.gradient(dem,3000.,3000.); slope=np.hypot(gx,gy)
    sm=dem.copy()
    from scipy.ndimage import uniform_filter
    tpi=dem-uniform_filter(dem,7,mode="nearest")
    for nm,F in (("elev",dem),("slope",slope),("TPI(21km)",tpi)):
        q=np.quantile(F,[0,.25,.5,.75,1]); q[-1]+=1
        out=[]
        for a,b in zip(q[:-1],q[1:]):
            k=(F>=a)&(F<b); out.append((round(float(np.sqrt((E[:,k][...,2]**2).mean())/C[2]),3),round(float(np.sqrt((E[:,k][...,3]**2).mean())/C[3]),3), round(float(Y[m][:,k][...,2].std()),2)))
        print(f"  r(U),r(V),sd(U) by {nm} quartile: {out}")
    # east-west halves
    print("  west half rU,rV",np.sqrt((E[:,:,:17,2:]**2).mean((0,1,2)))/C[2:],"east",np.sqrt((E[:,:,17:,2:]**2).mean((0,1,2)))/C[2:], " south",np.sqrt((E[:,:35,:,2:]**2).mean((0,1,2)))/C[2:]," north",np.sqrt((E[:,35:,:,2:]**2).mean((0,1,2)))/C[2:])
