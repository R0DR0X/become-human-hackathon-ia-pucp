import os, sys, numpy as np
R="/home/rodrigo/become-human-hackathon-ia-pucp/train"
sys.path[:0]=[R, R+"/exp", R+"/exp/t25"]
C=np.array([25.360,2.0652,2.6776,2.0876])
ALPHA=np.array([0.5615,0.9740,0.9719,0.9602],np.float32)
VARS=["RH","T","U","V"]
def ld(fold):
    z=np.load(f"/tmp/fable2/c_{fold}.npz"); return z
def hrs(t): return np.array([int(s[-2:]) for s in t])
def days(t): return np.array([s[:8] for s in t])
def fin(B,z):
    """apply 00 UTC model + RH clip to a blend B (scored frames)"""
    B=B.astype(np.float32).copy(); m0=hrs(z["t"])==0
    B[m0]=ALPHA*z["H00"][m0]+(1-ALPHA)*B[m0]; B[...,0]=np.clip(B[...,0],0,100); return B
def c15a(z): return fin(0.6*z["ens"]+0.4*z["zoo8"],z)
def c15c(z): return fin(0.55*z["ens"]+0.35*z["zoo8"]+0.10*z["LGBr"],z)
def sc(P,Y):
    r=np.sqrt(((P.astype(np.float64)-Y)**2).mean((0,1,2)))/C; return 1-r.mean(), r
def boot(P,Q,Y,t,k=10,draws=4000,seed=0):
    """paired day bootstrap of score(P)-score(Q)"""
    d=days(t); ud=np.unique(d)
    sa=np.stack([((P[d==u].astype(np.float64)-Y[d==u])**2).sum((0,1,2)) for u in ud]); sb=np.stack([((Q[d==u].astype(np.float64)-Y[d==u])**2).sum((0,1,2)) for u in ud])
    nd=np.array([(d==u).sum()*2450. for u in ud]); rng=np.random.default_rng(seed); D=len(ud)
    sel=np.argsort(rng.random((draws,D)),1)[:,:k]; S=np.zeros((draws,D)); np.put_along_axis(S,sel,1.0,1); nn=S@nd
    f=lambda s:1-(np.sqrt((S@s)/nn[:,None])/C).mean(1); df=f(sa)-f(sb)
    return float(np.percentile(df,5)), float((df>0).mean())
def rep(name,P,Q,z):
    s,r=sc(P,z["Y"]); s0,r0=sc(Q,z["Y"]); p5,pp=boot(P,Q,z["Y"],z["t"])
    return f"{name}: {s:.5f} ({s-s0:+.5f}, p5 {p5:+.5f}, P>0 {pp:.2f}) dr={np.round(r-r0,4)}"
