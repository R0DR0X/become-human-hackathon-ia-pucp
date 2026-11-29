import sys; sys.path.insert(0,"/tmp/fable2")
from eng import *
import lib
fold=sys.argv[1]; c=Ctx(); tri,pri=c.rows(fold); z=lib.ld(fold); Y=z["Y"]; h=lib.hrs(z["t"]); m=h!=0
base=lib.c15a(z)
def alone(P): r=np.sqrt(((P[m]-Y[m]).astype(np.float64)**2).mean((0,1,2)))/lib.C; return f"alone r {r.round(4)} s {1-r.mean():.4f}"
def rp(P,old="HLb"):
    zoo=z["zoo8"]+(P-z[old])/8; zoo[...,0]=np.clip(zoo[...,0],0,100); return lib.fin(0.6*z["ens"]+0.4*zoo,z)
def add(Ps):
    zoo=(z["zoo8"]*8+sum(Ps))/(8+len(Ps)); zoo[...,0]=np.clip(zoo[...,0],0,100); return lib.fin(0.6*z["ens"]+0.4*zoo,z)
t0=time.time()
# (1) smaller lambda
M=member(c,tri,pri,sig=2.0,lams=(0.003,0.01,0.03))
for l in (0.003,0.01): print(lib.rep(f"HLb->lam{l} [{alone(M[l])}]",rp(M[l]),base,z),flush=True)
full=M[0.03]
# (2) learning curve: random halves of training days
ud=np.unique(c.day[tri]); rng=np.random.default_rng(0); perm=rng.permutation(len(ud)); halves=[]
for k in range(2):
    sel=np.isin(c.day[tri],ud[perm[k::2]]); halves.append(member(c,tri[sel],pri,sig=2.0,lams=(0.03,0.1))) 
print("LEARNING CURVE HLb full:",alone(full)); 
for l in (0.03,0.1):
    print(f"  half A lam{l}:",alone(halves[0][l]),"| half B:",alone(halves[1][l]),"| mean of halves:",alone((halves[0][l]+halves[1][l])/2))
    print(lib.rep(f"  HLb->bag of 2 halves lam{l}",rp((halves[0][l]+halves[1][l])/2),base,z))
print(lib.rep("  HLb->half A lam.03 (half data in blend)",rp(halves[0][0.03]),base,z),flush=True)
# recent half vs old half
med=np.median(c.tsd[tri]); 
for nm,sel in (("old half",c.tsd[tri]<med),("recent half",c.tsd[tri]>=med)):
    P=member(c,tri[sel],pri,sig=2.0,lams=(0.03,))[0.03]; print(f"  {nm}:",alone(P)); print(lib.rep(f"  HLb->{nm}",rp(P),base,z),flush=True)
# (3) covariate-shift (density-ratio) day weights: logistic on daily GFS summaries, train days vs target-period days (transductive)
from sklearn.linear_model import LogisticRegression
def dayfeat(rows):
    dd=c.day[rows]; u=np.unique(dd); F=[]
    for x in u:
        r=rows[dd==x]; Xd=c.X[r]; F.append(np.r_[Xd.mean((0,1,2)),Xd.std(0).mean((0,1)),Xd[:,:,:6].mean((0,1,2))-Xd[:,:,7:].mean((0,1,2))])
    return u,np.array(F)
_,va=splits(c.t)[fold]; var=np.flatnonzero(va)
ut,Ft=dayfeat(tri); uv,Fv=dayfeat(var); mu,sd=Ft.mean(0),Ft.std(0)
for Cc in (0.03,0.3):
    lr=LogisticRegression(C=Cc,max_iter=2000,class_weight="balanced").fit(np.r_[(Ft-mu)/sd,(Fv-mu)/sd],np.r_[np.zeros(len(ut)),np.ones(len(uv))])
    p=lr.predict_proba((Ft-mu)/sd)[:,1]; w=np.clip(p/(1-p),0.05,20); w/=w.mean()
    roww=np.zeros(c.n); roww[tri]=w[np.searchsorted(ut,c.day[tri])]
    ess=w.sum()**2/(w**2).sum()
    for lam in (0.03,0.1):
        P=member(c,tri,pri,sig=2.0,lams=(lam,),roww=roww)[lam]
        print(f"SHIFT-W C={Cc} ESS {ess:.0f}/{len(w)} days, lam {lam}:",alone(P)); print(lib.rep("   HLb->shiftw",rp(P),base,z)); print(lib.rep("   zoo9 add shiftw",add([P]),base,z),flush=True)
    np.save(f"/tmp/fable2/x2_shiftw{Cc}_{fold}.npy",P.astype(np.float16))
print("done",round(time.time()-t0),"s")
