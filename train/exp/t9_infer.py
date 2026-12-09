"""T9: CPU inference of saved U-Net weights on any period, with the exact unet.py input pipeline.

The setup part of unet.py (data, base, normalization from the model's own training split, features, model class)
is executed verbatim with the args stored in the model's .json; the training loop is cut off, the saved EMA
weights are loaded, and unet.py's own `predict` is used.

  .venv/bin/python train/exp/t9_infer.py B_vm V1          # VM-trained B_vm predicting June -> out/t9/B_vm_onV1.npy
  .venv/bin/python train/exp/t9_infer.py B_vm VM --check  # reproduce its saved _val.npy (pipeline check, no file)
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
name, period = sys.argv[1], sys.argv[2]
check = "--check" in sys.argv
args = json.load(open(f"{OUT}/{name}.json"))["args"]
src = open(os.path.join(HERE, "unet.py")).read()
cut = src.index("\nva_i = np.where(va)[0]\nhist = []")
head = src[:cut]
old = "a = p.parse_args()"
assert head.count(old) == 1
head = head.replace(old, "a = p.parse_args(['--name', _ARGS['name']])\nfor _k, _v in _ARGS.items(): setattr(a, _k, _v)\na.out = _OUTDIR")
args = dict(args, out=os.path.join(OUT, "t9"))
g = {"__name__": "unet_infer", "__file__": os.path.join(HERE, "unet.py"), "_ARGS": args, "_OUTDIR": os.path.join(OUT, "t9")}
t0 = time.time()
exec(compile(head, "unet.py", "exec"), g)
import torch
sd = torch.load(f"{OUT}/{name}.pt", map_location="cpu")
g["ema"].load_state_dict(sd)
g["ema"].eval()
torch.set_num_threads(os.cpu_count())
from common import splits  # on sys.path after unet.py's insert
ttr, ntr, tall = g["d"]["ttr"], g["ntr"], g["tall"]
if period == "test":
    ii = np.arange(ntr, len(tall))
else:
    ii = np.where(splits(ttr)[period][1])[0]
P = g["predict"](g["ema"], ii)
if check:
    ref = np.load(f"{OUT}/{name}_{'val' if period == args['split'] else 'test'}.npy").astype(np.float32)
    dif = np.abs(P - ref).max((0, 1, 2))
    print(f"CHECK {name} {period}: max|P - saved| per var {np.round(dif, 4).tolist()}  ({time.time() - t0:.0f}s)")
else:
    dst = f"{OUT}/t9/{name}_on{period}.npy"
    assert not os.path.exists(dst), f"refuse to overwrite {dst}"
    np.save(dst, P.astype(np.float16))
    print(f"SAVED {dst} {P.shape} ({time.time() - t0:.0f}s)")
