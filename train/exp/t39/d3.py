from lib import *
import glob
st=np.load(glob.glob("/home/rodrigo/become-human-hackathon-ia-pucp/data/**/static.npz",recursive=True)[0])
dem=st["dem"]; print("lat",st["wrf_lats"][[0,-1]],"lon",st["wrf_lons"][[0,-1]],"gfs lat",st["gfs_lats"][[0,-1]],"lon",st["gfs_lons"][[0,-1]])
np.set_printoptions(linewidth=200,precision=2,suppress=True)
blk=lambda F:F.reshape(10,7,7,5).mean((1,3))[::-1]   # north on top
print("DEM (km), north on top, west left\n",blk(dem)/1000)
for fold in ("V1","VM"):
    z=ld(fold); Y=z["Y"].astype(np.float64); t=z["t"]; h=hrs(t); P=c15a(z).astype(np.float64); m=h!=0; hm=h[m]
    for v in (2,3):
        E=(P-Y)[m][...,v]; Ya=Y[m][...,v].copy()
        for hh in range(3,24,3): Ya[hm==hh]-=Ya[hm==hh].mean(0)
        print(f"{fold} {VARS[v]} MSE/C^2 map (mean = r^2)\n",blk((E**2).mean(0))/C[v]**2)
        print(f"{fold} {VARS[v]} unexplained fraction of day-to-day var (err var / truth anom var)\n",blk((E**2).mean(0))/blk((Ya**2).mean(0)))
    E=(P-Y)[...,3]
    print(fold,"V  r by hour: lowest elev quartile vs rest", [(hh,round(float(np.sqrt((E[h==hh][:,dem<np.quantile(dem,.25)]**2).mean())/C[3]),2),round(float(np.sqrt((E[h==hh][:,dem>=np.quantile(dem,.25)]**2).mean())/C[3]),2)) for hh in range(3,24,3)])
