import os, sys, numpy as np
R="/home/rodrigo/become-human-hackathon-ia-pucp/train"; os.chdir(R)
sys.path[:0]=[R, R+"/exp", R+"/exp/fam2", R+"/exp/t25"]
from common import load, splits, hours, score, gfs_to_wrf
from t8_eval import BASE, mean_of
O=R+"/exp/out"
d=load(); t=d["ttr"]; Y=d["Ytr"]
print("Y T range", Y[...,1].min(), Y[...,1].max(), "X", d["Xtr"].shape, d["Xte"].shape, d["dem"].shape)
for fold in ("V1","VM"):
    tr,va=splits(t)[fold]; tv=t[va]; ms=hours(tv)%3==0
    tag=fold.lower()
    out={"t":tv[ms],"Y":Y[va][ms]}
    out["ens"]=mean_of(BASE[fold])[ms]
    for n in BASE[fold]:
        out["u_"+n]=np.load(f"{O}/{n}_val.npy")[ms].astype(np.float16)
    out["FBn3"]=np.load(f"{O}/fam2/FBn3_{tag}_val.npy")[ms].astype(np.float32)
    for n in ["HLa","HLb","HLc5","HLd_tau30","HLg_lag6","GLtau30","HLf_lag0"]:
        out[n]=np.load(f"{O}/t29/m_{n}_{fold}.npy")[ms].astype(np.float32)
    out["zoo8"]=np.load(f"{O}/t29/zoo8_{fold}.npy")[ms]
    out["LGBr"]=np.load(f"{O}/t22b/LGBr_{tag}_val.npy")[ms].astype(np.float32)
    out["AnEnR"]=np.load(f"{O}/t22a/AnEnR_{'v1' if fold=='V1' else 'vmfwd'}_val.npy")[ms].astype(np.float32)
    out["H00"]=np.load(f"{O}/t25/H00_{fold}_val.npy")[ms].astype(np.float32)
    out["G"]=gfs_to_wrf(d["Xtr"][va][ms],d)
    for k,v in out.items():
        if k not in("t",) and v.dtype!=np.float16: 
            if k!="H00": assert np.isfinite(v).all(),k
    np.savez(f"/tmp/fable2/c_{fold}.npz",**out)
    print(fold,{k:(v.shape,str(v.dtype)) for k,v in list(out.items())[:4]}, len(out))
