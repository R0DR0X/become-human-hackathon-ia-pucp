import sys, os, numpy as np
R="/home/rodrigo/become-human-hackathon-ia-pucp"
sys.path.insert(0,R+"/train"); sys.path.insert(0,R+"/train/exp")
os.chdir(R)
from common import load, splits, gfs_to_wrf, C, hours, score, scored, lag_index
O=R+"/train/exp/out"
BASE = {"V1": ["B_lag5_bias","B_s1","B_s2","E_lag7_bias","B_drop2","B_w64","W64_lr1e3","W64_lr1e3_s1","TH_v1","HD_v1","DO_v1","NL_v1","ALL_v1","SW2_v1","M_v1"],
        "VM": ["B_vm","TH_vm","HD_vm","DO_vm","NL_vm","ALL_vm"]}
ALPHA=np.array([0.56,0.97,0.97,0.96],np.float32)
def ens(fold):
    P=sum(np.load(f"{O}/{n}_val.npy").astype(np.float32) for n in BASE[fold])/len(BASE[fold]); P[...,0]=np.clip(P[...,0],0,100); return P
def best(fold,t_val,w=0.2,parts=False):
    e=ens(fold); tag=fold.lower()
    r=np.load(f"{O}/fam2/FBn3_{tag}_val.npy").astype(np.float32); r[...,0]=np.clip(r[...,0],0,100)
    h=np.load(f"{O}/t25/H00_{fold}_val.npy").astype(np.float32)
    P=(1-w)*e+w*r
    m=hours(t_val)==0
    P[m]=ALPHA*h[m]+(1-ALPHA)*P[m]
    P[...,0]=np.clip(P[...,0],0,100)
    return (P,e,r,h) if parts else P
def sc(P,Y,t):
    s,_=score(P,Y,t); return s
