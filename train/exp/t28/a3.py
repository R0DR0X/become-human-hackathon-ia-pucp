from s2lib import *
Xf=X.reshape(N,-1)
# lag helper on full train timeline
def lagged(M,lags):
    li=lag_index(t,lags); return np.concatenate([M[li[:,j]] for j in range(len(lags))],1)
# day cube: for each row, GFS of same UTC day at hours 0,3,..,21 (nearest available)
ts=pd.to_datetime(t,format="%Y%m%d%H"); pos={k:i for i,k in enumerate(t)}
def dayfeat(hours_list,shift=0):
    out=[]
    for i,s in enumerate(t):
        d0=pd.Timestamp(s[:8])+pd.Timedelta(days=shift); row=[]
        for h in hours_list:
            key=(d0+pd.Timedelta(hours=h)).strftime("%Y%m%d%H"); row.append(Xf[pos.get(key,i)])
        out.append(np.concatenate(row))
    return np.array(out,np.float32)
D8=dayfeat(range(0,24,3)); Dm=np.stack([Xf[day==dd].mean(0) for dd in day[np.arange(N)]]) if False else None
dm={dd:Xf[day==dd].mean(0) for dd in udays}; Dmean=np.stack([dm[x] for x in day])
for f in ("V1","VM"):
    tr,va,R=fold_setup(f)
    feats={
     "cur_glob_pc20":pcs(Xf,tr,20), "cur_glob_pc50":pcs(Xf,tr,50),
     "cur+-3,6_pc50":pcs(lagged(Xf,[-6,-3,0,3,6]),tr,50),
     "daymean_pc10":pcs(Dmean,tr,10), "daymean_pc20":pcs(Dmean,tr,20),
     "day8_pc10":pcs(D8,tr,10),"day8_pc20":pcs(D8,tr,20),"day8_pc40":pcs(D8,tr,40),
    }
    feats["cur20+day8_20"]=np.c_[feats["cur_glob_pc20"],feats["day8_pc20"]]
    for nm,F in feats.items():
        out,cv,base=stage2(F,tr,va,R); report(nm,f,out,cv,base,va,tr)
