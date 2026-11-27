"""T9 information probe C7 = C1.csv + lam * domain-mean wind delta (full-data members minus their V1-trained twins,
mean over all test samples and pixels, U and V separately).  RH and T are copied as text from C1.csv (byte-identical).
Refuses to overwrite.

  .venv/bin/python train/exp/t9_build_c7.py
"""
import hashlib, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import pandas as pd
from common import find

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
SRC, OUT = f"{D}/cands/C1.csv", f"{D}/cands/C7.csv"
LAM = 0.75
PAIRS = [("F64lr_s0", "W64_lr1e3"), ("FTH_s0", "TH_v1"), ("FHD_s0", "HD_v1"),
         ("FDO_s0", "DO_v1"), ("FNL_s0", "NL_v1"), ("FALL_s0", "ALL_v1")]       # (full, V1 twin)
assert not os.path.exists(OUT), f"{OUT} exists; write a new name"
for full, v1 in PAIRS:
    assert json.load(open(f"{D}/{full}.json"))["args"]["split"] == "full"
    assert json.load(open(f"{D}/{v1}.json"))["args"].get("split", "V1") == "V1"
delta = np.mean([np.load(f"{D}/{f}_test.npy")[..., 2:4].astype(np.float64).mean((0, 1, 2))
                 - np.load(f"{D}/{v}_test.npy")[..., 2:4].astype(np.float64).mean((0, 1, 2)) for f, v in PAIRS], 0)
off = LAM * delta
c1 = pd.read_csv(SRC, dtype={"id": str, "RH": str, "T": str})
assert c1["U"].dtype.kind == "f" and c1["V"].dtype.kind == "f"
c7 = c1.copy()
c7["U"] = (c1["U"] + off[0]).round(3)
c7["V"] = (c1["V"] + off[1]).round(3)
c7.to_csv(OUT, index=False)

s = pd.read_csv(find("sample_submission.csv"))
c = pd.read_csv(OUT)
r1 = pd.read_csv(SRC, dtype=str); r7 = pd.read_csv(OUT, dtype=str)
checks = {
    "columns": list(c.columns) == list(s.columns),
    "rows": len(c) == len(s) == 646800,
    "ids": bool((c["id"].values == s["id"].values).all()),
    "no_nan": not c.isna().any().any(),
    "RH_T_identical_to_C1_text": bool((r1["RH"] == r7["RH"]).all() and (r1["T"] == r7["T"]).all()),
    "UV_shift_matches": bool(np.allclose(c["U"] - c1["U"], off[0], atol=6e-4) and np.allclose(c["V"] - c1["V"], off[1], atol=6e-4)),
}
sha = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
meta = {"base": "cands/C1.csv", "base_sha256": hashlib.sha256(open(SRC, "rb").read()).hexdigest(),
        "pairs_full_v1": PAIRS, "lambda": LAM, "delta_UV": delta.round(5).tolist(), "offset_UV": off.round(5).tolist(),
        "checks": checks, "sha256": sha}
json.dump(meta, open(OUT.replace(".csv", ".json"), "w"), indent=1)
print(json.dumps(meta, indent=1))
assert all(checks.values())
