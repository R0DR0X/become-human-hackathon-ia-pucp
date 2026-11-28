from lib import *
for f in ("v1","vm","full"):
    z=np.load(f"{O}/t23/FBn3oof_{f}.npz")
    print(f,{k:(z[k].shape,z[k].dtype) for k in z.files})
import json; print(open(f"{O}/t23/ridge_oof_v1_vm_full.json").read()[:1500])
