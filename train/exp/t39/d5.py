from lib import *
os.chdir(R)
from common import load, splits, hours
d=load(); t=d["ttr"]; Yall=d["Ytr"]; hall=hours(t)
np.set_printoptions(linewidth=220,precision=3,suppress=True)
SL={}
for fold in ("V1","VM"):
    tr,va=splits(t)[fold]; z=ld(fold); Y=z["Y"].astype(np.float64); tt=z["t"]; h=hrs(tt); m=h!=0; hm=h[m]
    # training-period day-to-day variance per pixel (scored non-00 hours)
    var=np.zeros((70,35,4))
    for hh in range(3,24,3):
        k=tr&(hall==hh); var+=Yall[k].var(0)
    var/=7
    mem={"ens":z["ens"],"zoo8":z["zoo8"],"LGBr":z["LGBr"],"AnEnR":z["AnEnR"],"C15a":c15a(z),"GLtau30":z["GLtau30"],"HLb":z["HLb"]}
    for v in (2,3):
        q=np.quantile(var[...,v],[0,.5,.8,.95,1]); q[-1]+=1
        print(f"\n{fold} {VARS[v]} pixel classes by TRAINING variance (0-50,50-80,80-95,95-100%); per member: r | slope of truth-anom on pred-anom | corr")
        for nm,P in mem.items():
            P=P.astype(np.float64)[m][...,v]; Yv=Y[m][...,v]; out=[]
            Pa=P.copy(); Ya=Yv.copy()
            for hh in range(3,24,3): Pa[hm==hh]-=Pa[hm==hh].mean(0); Ya[hm==hh]-=Ya[hm==hh].mean(0)
            for a,b in zip(q[:-1],q[1:]):
                k=(var[...,v]>=a)&(var[...,v]<b)
                out.append(f"{np.sqrt(((P-Yv)[:,k]**2).mean())/C[v]:.3f}|{(Pa[:,k]*Ya[:,k]).sum()/(Pa[:,k]**2).sum():.2f}|{np.corrcoef(Pa[:,k].ravel(),Ya[:,k].ravel())[0,1]:.2f}")
            print(f"  {nm:8s}",out)
        k=var[...,v]>=q[3]; E=(mem["C15a"].astype(np.float64)-Y)[m][...,v]
        print("  SSE share of the 4 classes (C15a):",[round(float((E[:,(var[...,v]>=a)&(var[...,v]<b)]**2).sum()/(E**2).sum()),3) for a,b in zip(q[:-1],q[1:])])
    # per-pixel-variable slope map for C15a (anomalies vs own eval-period hour mean), all 4 vars
    P=c15a(z).astype(np.float64)[m]; Ym=Y[m]; Pa=P.copy(); Ya=Ym.copy()
    for hh in range(3,24,3): Pa[hm==hh]-=Pa[hm==hh].mean(0); Ya[hm==hh]-=Ya[hm==hh].mean(0)
    SL[fold]=dict(num=(Pa*Ya).sum(0),den=(Pa**2).sum(0),P=P,Pa=Pa,Y=Ym,hm=hm,var=var,z=z)
def apply(fold,b):
    s=SL[fold]; Pm=s["P"]-s["Pa"]; Q=Pm+b*s["Pa"]
    z=s["z"]; full=c15a(z).astype(np.float64); full[hrs(z["t"])!=0]=Q; full[...,0]=np.clip(full[...,0],0,100); return full
from scipy.ndimage import uniform_filter
print("\nspatially varying shrink b(pixel,var) fitted on the other fold, applied to this fold (anomalies vs the prediction's own period hour-mean)")
for fold,other in (("V1","VM"),("VM","V1")):
    z=SL[fold]["z"]; base=c15a(z)
    for nm,shr in (("raw",0),("shrunk to 1 (k=den median)",1),("smoothed 5x5",2)):
        s=SL[other]
        if shr==0: b=s["num"]/s["den"]
        elif shr==1: kk=np.median(s["den"],axis=(0,1)); b=(s["num"]+kk)/(s["den"]+kk)
        else: b=uniform_filter(s["num"],(5,5,1))/uniform_filter(s["den"],(5,5,1))
        for clipn,cl in (("clip[0,1]",(0,1)),("clip[.3,1.2]",(.3,1.2))):
            bb=np.clip(b,*cl)
            print(f" {fold}<-{other} {nm} {clipn}: "+rep("",apply(fold,bb).astype(np.float32),base,z), "| mean b U,V",bb[...,2].mean().round(2),bb[...,3].mean().round(2))
        bw=np.clip(b,0,1).copy(); bw[...,:2]=1
        print(f" {fold}<-{other} {nm} wind only: "+rep("",apply(fold,bw).astype(np.float32),base,z))
    s=SL[fold]; bi=np.clip(s["num"]/s["den"],0,1.5)
    print(f" {fold} in-fold oracle slope: "+rep("",apply(fold,bi).astype(np.float32),base,z))
    print("  corr of slope maps between folds U,V:",[round(float(np.corrcoef((SL['V1']['num']/SL['V1']['den'])[...,v].ravel(),(SL['VM']['num']/SL['VM']['den'])[...,v].ravel())[0,1]),2) for v in (2,3)])
