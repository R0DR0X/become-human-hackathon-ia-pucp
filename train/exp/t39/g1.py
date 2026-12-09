from lib import *
from scipy.optimize import minimize
MEM=["ens","FBn3","HLa","HLb","HLc5","HLd_tau30","HLg_lag6","GLtau30","HLf_lag0","LGBr","AnEnR"]
K=len(MEM); GR={}; S00={}; NN={}
for fold in ("V1","VM"):
    z=ld(fold); Y=z["Y"]; t=z["t"]; h=hrs(t); d=days(t); ud=np.unique(d)
    P0=c15a(z); m0=h==0; S00[fold]=((P0[m0].astype(np.float64)-Y[m0])**2).sum((0,1,2)); NN[fold]=len(t)*2450.
    G=np.zeros((len(ud),8,4,K,K))
    Es=[(np.clip(z[k],0,100) if False else z[k]).astype(np.float64)-Y for k in MEM]
    for k in range(K): Es[k][...,0]=np.clip(z[MEM[k]][...,0],0,100)-Y[...,0]
    for a,u in enumerate(ud):
        for b,hh in enumerate(range(3,24,3)):
            r=np.flatnonzero((d==u)&(h==hh))
            if len(r)==0: continue
            E=np.stack([e[r].reshape(-1,4) for e in Es]); G[a,b+1]=np.einsum("ipv,jpv->vij",E,E)
    GR[fold]=G; print(fold,"gram done",flush=True)
np.savez("/tmp/fable2/gram.npz",V1=GR["V1"],VM=GR["VM"],mem=MEM)
def score(fold,W,days_=None):
    """W (8,4,K) weights (hour idx 1..7 used)."""
    G=GR[fold] if days_ is None else GR[fold][days_]
    sse=np.einsum("hvi,dhvij,hvj->v",W[1:],G[:,1:],W[1:])+S00[fold]
    return 1-(np.sqrt(sse/NN[fold])/C).mean(), np.sqrt(sse/NN[fold])/C
def Wfix(dct):
    w=np.zeros(K)
    for k,v in dct.items():
        if k=="zoo8":
            for n in MEM[1:9]: w[MEM.index(n)]+=v/8
        else: w[MEM.index(k)]+=v
    return np.broadcast_to(w,(8,4,K)).copy()
REF={f:score(f,Wfix({"ens":.6,"zoo8":.4})) for f in GR}; print("C15a",{f:round(REF[f][0],5) for f in GR})
print("C15c",{f:round(score(f,Wfix({"ens":.55,"zoo8":.35,"LGBr":.1}))[0]-REF[f][0],5) for f in GR})
def qp(Gm,idx):
    """simplex-constrained min w'Gw over members idx"""
    Gs=Gm[np.ix_(idx,idx)]; k=len(idx)
    f=lambda zz:(lambda w:(w@Gs@w))(np.exp(zz-zz.max())/np.exp(zz-zz.max()).sum())
    best=None
    for s in range(3):
        r=minimize(f,np.random.default_rng(s).normal(0,.3,k),method="L-BFGS-B"); best=r if best is None or r.fun<best.fun else best
    w=np.exp(best.x-best.x.max()); w/=w.sum(); full=np.zeros(K); full[idx]=w; return full
def fit(fold,idx,mode):
    G=GR[fold].sum(0); W=np.zeros((8,4,K))
    if mode=="var":
        for v in range(4): W[:,v]=qp(G[1:,v].sum(0),idx)
    elif mode=="hourvar":
        for hh in range(1,8):
            for v in range(4): W[hh,v]=qp(G[hh,v],idx)
    elif mode=="daynight_var":
        for v in range(4):
            for hs in ([1,2,3,4],[5,6,7]):
                w=qp(G[hs,v].sum(0),idx)
                for hh in hs: W[hh,v]=w
    return W
ix=lambda *n:[MEM.index(x) for x in n]
sets={"ens+zoo members(9)":list(range(9)),"ens+zoo+LGBr(10)":list(range(10)),"all11":list(range(11))}
# equal-zoo restricted: need combos => build pseudo-members by transforming G
def collapse(G):
    T=np.zeros((4,K)); T[0,0]=1; T[1,1:9]=1/8; T[2,9]=1; T[3,10]=1
    return np.einsum("ai,...ij,bj->...ab",T,G,T),T
for nm,idx in sets.items():
    for mode in ("var","daynight_var","hourvar"):
        W={f:fit(f,idx,mode) for f in GR}
        print(f"{nm:20s} {mode:12s} infold V1 {score('V1',W['V1'])[0]-REF['V1'][0]:+.4f} VM {score('VM',W['VM'])[0]-REF['VM'][0]:+.4f} | xfit V1<-VM {score('V1',W['VM'])[0]-REF['V1'][0]:+.4f} VM<-V1 {score('VM',W['V1'])[0]-REF['VM'][0]:+.4f} | avgW V1 {score('V1',(W['V1']+W['VM'])/2)[0]-REF['V1'][0]:+.4f} VM {score('VM',(W['V1']+W['VM'])/2)[0]-REF['VM'][0]:+.4f}")
        if mode=="var":
            for f in GR: print("     ",f,"\n      "+"\n      ".join(VARS[v]+" "+str(dict(zip([MEM[i] for i in idx],W[f][1,v][idx].round(2)))) for v in range(4)))
# collapsed (ens, zoo8, LGBr, AnEnR): per-variable grid, report surface per variable
print("\nper-variable r (x1000) vs (w_ens, w_lgb) with zoo8=1-w_ens-w_lgb; rows w_ens .3...8")
for f in GR:
    Gc,T=collapse(GR[f].sum(0)[1:].sum(0))  # (4,4,4)
    for v in range(4):
        print(f, VARS[v])
        for wl in (0,.1,.2,.3):
            row=[]
            for we in (.3,.4,.5,.55,.6,.7,.8):
                w=np.array([we,1-we-wl,wl,0]); row.append(np.sqrt((w@Gc[v]@w+S00[f][v])/NN[f])/C[v])
            print(f"   lgb {wl}: "+" ".join(f"{x*1000:.1f}" for x in row))
