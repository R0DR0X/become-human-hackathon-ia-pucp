# T59: notebook TARGET C18a (S5, S31)

**Result:** `train/submission_notebook.ipynb` now defaults to TARGET C18a. On a private Kaggle CPU kernel it reproduces
`train/exp/out/cands/C18a.zip` within one float16 step of one Da seed. C15a is still reproduced byte for byte (same
submission sha256 as L67). Nothing was submitted or made public.

## What changed

- `train/nb/make_notebook.py` regenerates the notebook (`.venv/bin/python train/nb/make_notebook.py`).
  - TARGET `"C18a"` is the default. C17b, C15a, C10 and C1 are kept.
  - New section 5b runs Da and builds the U-Net slot: 0.5 ens20 + 0.5 × the float32 mean of the 3 Da seeds' float16
    test predictions, on the scored hours.
  - Sections 6–8 run the C17b pipeline for C18a too, with the stored C17b coefficients.
  - Section 8 keeps the cell that starts `if TARGET == "C17b":\n    H0 = R.predict_h00(` as it was, and adds an
    `elif TARGET == "C18a"` branch. `train/exp/t52/t52_build.py` cuts the notebook at that cell, so it still works.
  - Section 11 also looks for a reference `<TARGET>.csv` or `<TARGET>.zip` in the Kaggle inputs and checks its sha256
    against the manifest. It writes `compare_<TARGET>.json`.
- `train/nb/da_repro.py` (new) holds the minimal predict path of `train/exp/t46/dualnet.py`.
  - `prepare` is the data part of `main()` for `--split full`, copied verbatim (no training targets).
  - `predict_da` is `make_batch` plus `predict()` for `--single-head` (00 UTC comes from the model), then the RH clip and
    the float16 storage.
  - `DualNet`, `derived_fields`, `make_grid` and `head_of_hour` are imported from the unchanged `dualnet.py`.
  - `find_da` locates the weights and checks their sha256.
  - `train_da` is the train mode. It runs `dualnet.py` with the stored args and fixed seeds 0, 1 and 2 through
    `bh_repro.train_members` (needs a GPU, about 16 min per seed on a T4).
- `train/nb/bh_repro.py`:
  - `train_members` takes an optional `script` (default `unet.py`, so existing behaviour is unchanged);
  - new `find_reference`.
- `train/nb/kaggle_push.py`:
  - `--target C18a` is the new default;
  - in predict mode C18a attaches the kernel sources `bh-t22b-full` and `bh-t52-da`;
  - new `--extra-dataset` option;
  - the bootstrap also writes `train/exp/t46/dualnet.py` and `train/nb/da_repro.py`.
- `train/nb/build_c18a.py` (new) added the `"c18a"` entry to `models/manifest.json`. The entry holds:
  - the slot;
  - the Da args and seeds;
  - the sha256 of each `.pt` file;
  - the source kernel;
  - the sha256 of each seed's `*_test_scored.npy`;
  - the sha256 of the C18a csv and zip.

  The existing manifest content is unchanged (only lines were added).

## Where the Da weights come from

They are the private kernel output `rodrigopiantoanton/bh-t52-da`, attached as a kernel source (Add Input → Your Work),
the same way as LGBr's `bh-t22b-full`. They are not in a dataset and not in `models/`.

| File | Bytes | sha256 |
|---|---|---|
| `T52Da_full_s0.pt` | 35,122,887 | `ed594e73a16539883c4f4fab0471036b680f74fc58affa83f8fd211e46ead7be` |
| `T52Da_full_s1.pt` | 35,122,887 | `bf5f29922b5e18516ea641bdd27468e62fea703b1a34cb773bc8ed7fe830dd56` |
| `T52Da_full_s2.pt` | 35,122,887 | `d0a3764ac36e6d58c40800f41c03f70e760a5308831b80cad236cab20035d0a1` |

I computed these sha256 values from a transient download (a Python tempfile, removed on exit). The notebook asserts
them on Kaggle.

## Kaggle runs

All runs are private CPU kernels in predict mode with 4 CPUs. Their inputs are:
- the competition data;
- `bh-weights`;
- for C18a, also `bh-t22b-full` and `bh-t52-da`;
- for the full runs, also the private dataset `bh-t59-ref` (C18a.zip and C15a.zip; Kaggle extracted them to CSV).

| Kernel | TARGET | Wall time | Result |
|---|---|---|---|
| `bh-t59-c18a-smoke-cpu` | C18a, SMOKE (1 U-Net) | 10.6 min | code path OK |
| `bh-t59-c18a-cpu` | C18a | 30.3 min: U-Nets 20.7, Da 1.1, FBn3 2.0, zoo5 2.1, LGBr 3.6 | reproduces C18a |
| `bh-t59-c15a-cpu` | C15a | 26.1 min: U-Nets 20.6, FBn3 2.0, zoo 2.7 | reproduces C15a byte for byte |

**Da CPU inference vs the GPU predictions saved by bh-t52-da.** The values are the same for every seed:

| | RH | T | U | V |
|---|---|---|---|---|
| max \|Δ\| | 0.0625 | 0.25 | 0.0078 | 0.0078 |
| mean \|Δ\| | 1.1–1.4e-5 | 1–2e-6 | 2e-6 | 2e-6 |

Each maximum is one float16 step at that magnitude (T ≈ 282 K has a step of 0.25), on a handful of values.

**C18a: the notebook's submission vs `C18a.csv`** (the reference csv sha256 `d679ae6d…` was checked in the kernel):

| | RH | T | U | V |
|---|---|---|---|---|
| max \|Δ\| | 0.006 | 0.017 | 0.001 | 0.001 |
| mean \|Δ\| | 3.2e-6 | 2.3e-7 | 6.0e-7 | 5.5e-7 |
| share of values that differ | 0.12 % | 0.0014 % | 0.06 % | 0.06 % |

- These are within the float16-step agreement of L84 and L98 (RH 0.009, T 0.010, U 0.003, V 0.002).
- T's maximum of 0.017 is one float16 step of one Da seed (0.25 × 0.5 slot × 1/3 seed × 0.40 T weight). It occurs on
  9 of 646,800 values.
- The ens20, zoo5 and LGBr parts match the T52 build exactly, because the build ran the same notebook path on Kaggle
  CPU.
- Submission sha256 `593e91b1…`. Format checks pass.

**C15a: the notebook's submission vs `C15a.csv`** (reference csv sha256 `187239ee…`):

| | RH | T | U | V |
|---|---|---|---|---|
| max \|Δ\| | 0.010 | 0.016 | 0.003 | 0.002 |

- The submission sha256 is `fea99d16…`, the same as L67, so the result is byte-identical to the earlier Kaggle
  reproduction.

## Not run

- Train mode for C18a (Da retraining on a GPU, LightGBM retraining). It is implemented and documented, but was not run.
  The GPU queue can take hours (T57), and the predict path is the deliverable check.
- C17b, C10 and C1 were not re-run on Kaggle.
  - Their code paths are unchanged, except that section 11 now looks up the reference through `find_reference`. In
    the development repo that function still finds `train/exp/out/cands/<TARGET>.csv` first.
  - C17b shares every cell with C18a except the slot and the section-8 branch, which kept its text.

## Commands

```
.venv/bin/python train/nb/build_c18a.py                 # once: "c18a" entry in models/manifest.json
.venv/bin/python train/nb/make_notebook.py              # regenerate the notebook
.venv/bin/python train/exp/t59/kaggle_t59.py ref        # private dataset bh-t59-ref (reference submissions)
.venv/bin/python train/exp/t59/kaggle_t59.py push c18a-smoke | c18a | c15a
.venv/bin/python train/exp/t59/kaggle_t59.py status <slug>
.venv/bin/python train/exp/t59/kaggle_t59.py fetch <slug> '.*\.(log|json)$'
```
