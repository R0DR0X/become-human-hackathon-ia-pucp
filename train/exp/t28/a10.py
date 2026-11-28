from gr import *
import gr
for fold in ("V1","VM"):
    Z8=np.load(f"/tmp/fable/zoo8_{fold}.npy").astype(np.float32); ev(fold,Z8,"zoo8")
    acc=[]
    for nm,c in {"NLa":dict(sig=2.0,lam=0.1,nl=1),"NLb":dict(sig=2.0,lam=0.1,nl=2),"NLc":dict(sig=1.0,lam=0.1,nl=2,tau=45.)}.items():
        P=run(fold,**c); np.save(f"/tmp/fable/m_{nm}_{fold}.npy",P.astype(np.float16)); ev(fold,P,nm+str(c)); acc.append(P)
    tv,Yv,Pb,e,r,h=gr._cache[fold]
    Zn=(8*Z8+sum(acc))/11; ev(fold,Zn,"zoo11 (zoo8+3 NL)")
