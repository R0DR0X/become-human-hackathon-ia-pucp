from lib import *
for fold in ("V1","VM"):
    z=ld(fold); Y=z["Y"]; t=z["t"]; h=hrs(t); P=c15a(z); Pc=c15c(z)
    s,r=sc(P,Y); s2,r2=sc(Pc,Y); print(f"\n=== {fold} C15a {s:.5f} r={r.round(4)} | C15c {s2:.5f} r={r2.round(4)} | ens {sc(z['ens'],Y)[0]:.4f} zoo8 {sc(z['zoo8'],Y)[0]:.4f}")
    E=(P-Y).astype(np.float64)
    print("r by hour (rows 00..21) RH T U V ; share of var SSE U V")
    tot=(E**2).sum((0,1,2))
    for hh in range(0,24,3):
        m=h==hh; rr=np.sqrt((E[m]**2).mean((0,1,2)))/C; sh=(E[m]**2).sum((0,1,2))/tot
        # amplitude: std ratio & slope of Y on P (anomalies wrt hour mean per pixel)
        Pa=P[m]-P[m].mean(0); Ya=Y[m]-Y[m].mean(0)
        slope=(Pa*Ya).sum((0,1,2))/(Pa**2).sum((0,1,2)); sdr=np.sqrt((Pa**2).sum((0,1,2))/(Ya**2).sum((0,1,2))); cor=(Pa*Ya).sum((0,1,2))/np.sqrt((Pa**2).sum((0,1,2))*(Ya**2).sum((0,1,2)))
        bias=(E[m].mean(0)**2).mean((0,1))/(E[m]**2).mean((0,1,2))
        print(f"{hh:02d} r {rr.round(3)} shareUV {sh[2:].round(3)} | sd(P)/sd(Y) U {sdr[2]:.2f} V {sdr[3]:.2f} corr U {cor[2]:.2f} V {cor[3]:.2f} slope U {slope[2]:.2f} V {slope[3]:.2f} | pixbias share U {bias[2]:.2f} V {bias[3]:.2f}")
    # speed/direction decomposition, non-00 hours
    m=h!=0; pu,pv,yu,yv=P[m][...,2].astype(np.float64),P[m][...,3].astype(np.float64),Y[m][...,2].astype(np.float64),Y[m][...,3].astype(np.float64)
    sp,sy=np.hypot(pu,pv),np.hypot(yu,yv); mse=((pu-yu)**2+(pv-yv)**2).mean(); spd=((sp-sy)**2).mean(); dirn=mse-spd
    print(f"vector MSE {mse:.3f}: speed term {spd/mse:.2f}, direction term {dirn/mse:.2f}; mean speed pred {sp.mean():.2f} true {sy.mean():.2f}; true speed sd {sy.std():.2f}; mean speed bias by true-speed quartile:",
          [round(float((sp-sy)[(sy>=a)&(sy<b)].mean()),2) for a,b in zip(np.quantile(sy,[0,.25,.5,.75]),np.quantile(sy,[.25,.5,.75,1]))])
    q=np.quantile(sy,[0,.5,.8,.95,1]); q[-1]+=1; print(" share of vector SSE by true-speed class (0-50,50-80,80-95,95-100%):",[round(float((((pu-yu)**2+(pv-yv)**2)[(sy>=a)&(sy<b)]).sum()/(mse*sy.size)),3) for a,b in zip(q[:-1],q[1:])])
    # scale decomposition of error (non-00): domain mean, 10x7-pixel blocks (30x21km), residual
    for v in (2,3):
        e=E[m][...,v]; dm=e.mean((1,2),keepdims=True); bl=e.reshape(-1,7,10,5,7).mean((2,4)); blf=np.repeat(np.repeat(bl,10,1),7,2)
        daym=np.stack([e[days(t[m])==u].mean(0) for u in np.unique(days(t[m]))]); 
        print(f" {VARS[v]} err var shares: domain-mean {(dm**2).mean()/(e**2).mean():.2f}, 30km blocks(incl dm) {(blf**2).mean()/(e**2).mean():.2f}, fold pixel-hour bias {np.mean([ (e[h[m]==hh].mean(0)**2).mean()*(h[m]==hh).sum() for hh in range(3,24,3)])*7/len(e)/(e**2).mean():.2f}, day-mean per pixel {(daym**2).mean()/(e**2).mean():.2f}")
    # per-day share
    d=days(t); ud=np.unique(d); ds=np.stack([(E[d==u]**2).sum((0,1,2)) for u in ud])/tot
    print(" per-day SSE share: U top5 days", np.sort(ds[:,2])[::-1][:5].round(3), "V top5", np.sort(ds[:,3])[::-1][:5].round(3), "uniform", round(1/len(ud),3))
    np.save(f"/tmp/fable2/dayshare_{fold}.npy",ds)
