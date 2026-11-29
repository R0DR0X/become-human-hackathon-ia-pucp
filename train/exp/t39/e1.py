from lib import *
# ensemble-size extrapolation for the U-Net family, inside the C15a blend, per variable
for fold in ("V1","VM"):
    z=ld(fold); Y=z["Y"]; t=z["t"]; h=hrs(t); m=h!=0
    names=[k for k in z.files if k.startswith("u_")]; M=len(names)
    Zr=(z["zoo8"][m]-Y[m]).reshape(-1,4).astype(np.float64)
    E=np.stack([(z[k][m].astype(np.float32)-Y[m]).reshape(-1,4) for k in names]).astype(np.float32)   # (M,N,4)
    G=np.einsum("inv,jnv->vij",E,E,optimize=True)/E.shape[1]   # (4,M,M)
    gz=np.einsum("inv,nv->vi",E,Zr)/E.shape[1]; zz=(Zr**2).mean(0)
    out=[]
    for v in range(4):
        dv=np.diag(G[v]).mean(); off=(G[v].sum()-np.trace(G[v]))/(M*(M-1)); cz=gz[v].mean()
        f=lambda n,w=0.6:np.sqrt(w*w*(off+(dv-off)/n)+2*w*(1-w)*cz+(1-w)**2*zz[v])/C[v]
        out.append((f(M),f(20),f(40),f(1e9),np.sqrt(dv)/C[v],np.sqrt(off)/C[v]))
    out=np.array(out)
    print(f"{fold} M={M}: blend r(non-00 hours) at n=M/20/40/inf per var:\n",out[:,:4].round(4),"\n single-member r, sqrt(mean pairwise cov)/C:",out[:,4:].round(4))
    print(f"   score gain n=20->40: {-(out[:,2]-out[:,1]).mean()*7/8:+.5f}; 20->inf: {-(out[:,3]-out[:,1]).mean()*7/8:+.5f}; M->20: {-(out[:,1]-out[:,0]).mean()*7/8:+.5f}")
    # optimal blend weight with infinite members
