"""T10: prove that the opt-in flags leave the default unet.py path unchanged.

Runs the given unet.py on CPU with the given args up to the first training step and prints, as JSON, sha256 digests
of the prepared tensors, of the features of EVERY sample (make_batch without noise), of the first training batch
(with its noise), of the initial weights, and the exact first-batch loss. Run it once with the old file and once
with the new one (separate processes) and diff the output. Pass --out to a temp dir: nothing is written to the repo.

  python train/exp/t10_check.py /tmp/old/exp/unet.py --name chk --out /tmp/chk_out [unet args...]
"""
import hashlib, json, os, sys
import numpy as np
import torch


class Stop(Exception):
    pass


path = os.path.abspath(sys.argv[1])
sys.argv = [path] + sys.argv[2:]
rec, NS = {}, {"__name__": "__main__", "__file__": path}


def dig(x):
    x = x.detach().cpu().contiguous().numpy() if torch.is_tensor(x) else np.ascontiguousarray(x)
    return hashlib.sha256(x.tobytes()).hexdigest()[:16] + str(tuple(x.shape))


def pre_hook(mod, args):
    if type(mod).__name__ == "UNet" and "batch_fine" not in rec:
        rec["batch_fine"], rec["batch_coarse"] = dig(args[0]), dig(args[1])


_orig_backward = torch.Tensor.backward


def first_backward(self, *a, **k):
    rec["first_loss"] = repr(self.item())
    for n in ("Gn_t", "Xn_t", "base_t", "corr_t", "S_t", "Y_t", "idx_t", "h_t", "wts_t", "GRID", "tr_i", "va_i"):
        rec[n] = dig(NS[n])
    hw = hashlib.sha256()
    for v in NS["model"].state_dict().values():
        hw.update(v.detach().cpu().contiguous().numpy().tobytes())
    rec["init_weights"] = hw.hexdigest()[:16]
    hf, n = hashlib.sha256(), NS["Gn_t"].shape[0]
    with torch.no_grad():
        for k0 in range(0, n, 256):
            f, c = NS["make_batch"](torch.arange(k0, min(n, k0 + 256)))
            hf.update(f.numpy().tobytes()); hf.update(c.numpy().tobytes())
    rec["all_features"] = hf.hexdigest()[:16]
    raise Stop


torch.Tensor.backward = first_backward
torch.nn.modules.module.register_module_forward_pre_hook(pre_hook)
try:
    exec(compile(open(path).read(), path, "exec"), NS)
except Stop:
    pass
print(json.dumps(rec, indent=1, sort_keys=True))
