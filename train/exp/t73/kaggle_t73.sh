#!/usr/bin/env bash
# T73: norm-free S nets (snet.py: S64, S96, S6) and Da-NF (dualnet_nf.py --single-head) in the C19 slot, all on PRIVATE
# Kaggle kernels (S25).  This PC only pushes kernels and fetches small result files and zips.  Nothing is ever submitted
# or made public.
#   bash train/exp/t73/kaggle_t73.sh smoke       # CPU bh-t73-smoke: 4 tiny net runs + eval self-test + build self-test
#   bash train/exp/t73/kaggle_t73.sh gpu         # GPU bh-t73-gpu (T4 x2): 2 seeds x V1/VM x {S64, S96, S6, DaNF}
#   bash train/exp/t73/kaggle_t73.sh eval        # CPU bh-t73-eval: C19 analog (PREREG.md), writes the pass choice
#   FULL=S64,DaNF bash train/exp/t73/kaggle_t73.sh full     # GPU bh-t73-full: 3 full-data seeds of passing variants
#   BUILD=S64:ii,DaNF:nf bash train/exp/t73/kaggle_t73.sh build   # CPU bh-t73-build: C19/C20dm checks, C23_<V>dm
#   bash train/exp/t73/kaggle_t73.sh status <slug>
#   bash train/exp/t73/kaggle_t73.sh fetch <slug> [pattern]     # into train/exp/t73/out/<slug>/ (default json/log/txt)
# DRY=1 builds and parses the runner without pushing.  t46/dualnet.py is shipped byte for byte (sha256 asserted).
set -euo pipefail
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
MODE="$1"
U=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')
[ -n "$U" ] || { echo "no kaggle user" >&2; exit 2; }
DUALNET_SHA=21fbdd4acbaa6000a5e77e7af933417446508c2e4d54de2c6f7da13b99fbf72b

if [ "$MODE" = status ]; then
  for i in 1 2 3; do timeout 120 kaggle kernels status "$U/$2" 2>&1 | tail -1 && break; sleep 10; done; exit 0
fi
if [ "$MODE" = fetch ]; then
  K="$U/$2"; PAT="${3:-.*(\.json|\.log|\.txt)$}"; DEST="train/exp/t73/out/$2"
  mkdir -p "$DEST"
  work=$(mktemp -d); trap 'rm -rf "$work"' EXIT          # /tmp is RAM-backed: removed on exit
  for i in 1 2 3 4; do
    timeout 500 kaggle kernels output "$K" -p "$work" --file-pattern "$PAT" > "$work/.fetch.err" 2>&1 && break
    tail -2 "$work/.fetch.err" >&2; sleep 20
  done
  rm -rf "$work/bh" "$work/.fetch.err"                     # the shipped code copy is not needed
  cp -r "$work/." "$DEST/"
  find "$DEST" -type f | head -80
  exit 0
fi

[ "$(sha256sum train/exp/t46/dualnet.py | cut -d' ' -f1)" = "$DUALNET_SHA" ] || { echo "t46/dualnet.py changed" >&2; exit 2; }
C="train/common.py"
NETF="train/exp/t46/dualnet.py train/exp/t73/snet.py train/exp/t73/dualnet_nf.py"
EVALF="train/exp/t29/zoo.py train/exp/t25/h00.py train/exp/t25/fitter.py train/exp/t50/t50_lib.py
       train/exp/t50/inputs_sha256.json train/exp/t58/t54_lib.py train/exp/t58/t58_lib.py train/exp/t58/da_sha256.json
       train/exp/t43/zoo43.py train/exp/t71/t71_eval.py train/exp/t71/dval_sha256.json train/exp/t73/t73_eval.py"
BUILDF="train/nb/bh_repro.py train/exp/t71/t71_build.py train/exp/t73/t73_build.py"
EVAL_SRC="\"$U/bh-sweep1\",\"$U/bh-unet6k\",\"$U/bh-unet7\",\"$U/bh-t22b-v1\",\"$U/bh-t22b-vm\""
EVAL_DS="\"$U/bh-t50-v1members\",\"$U/bh-t58-da\""
BUILD_SRC="\"$U/bh-t62-build\",\"$U/bh-t52-da\",\"$U/bh-t66-build\""
ARG=""
case "$MODE" in
  smoke) GPU=false; FILES="$C $NETF $EVALF $BUILDF"; SRC="[$EVAL_SRC,$BUILD_SRC]"; DS="[$EVAL_DS]"; SLUG=bh-t73-smoke ;;
  gpu)   GPU=true; FILES="$C $NETF"; SRC="[]"; DS="[]"; SLUG=bh-t73-gpu ;;
  eval)  GPU=false; FILES="$C $EVALF"; SRC="[$EVAL_SRC,\"$U/bh-t73-gpu\"]"; DS="[$EVAL_DS]"; SLUG=bh-t73-eval ;;
  full)  GPU=true; FILES="$C $NETF"; SRC="[]"; DS="[]"; SLUG=bh-t73-full
         [ -n "${FULL:-}" ] || { echo "full needs FULL=<comma list of passing variants>" >&2; exit 2; }; ARG="$FULL" ;;
  build) GPU=false; FILES="$C $BUILDF"; SRC="[$BUILD_SRC,\"$U/bh-t73-full\"]"; DS="[]"; SLUG=bh-t73-build
         [ -n "${BUILD:-}" ] || { echo "build needs BUILD=V:cfg,... (bh-t73-eval choice)" >&2; exit 2; }; ARG="$BUILD" ;;
  *) echo "mode: smoke | gpu | eval | full | build | status <slug> | fetch <slug> [pattern]" >&2; exit 2 ;;
esac
K="$U/$SLUG"
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
sha256sum $FILES | cut -c1-16,65-

python - "$MODE" "$ARG" "$work/runner.py" $FILES <<'PY'
import base64, hashlib, sys
mode, arg, out, *files = sys.argv[1:]
blob = {f: base64.b64encode(open(f, "rb").read()).decode() for f in files}
sha = {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}
head = f'''import base64, glob, hashlib, json, os, queue, subprocess, sys, threading, time
W = "/kaggle/working/bh"
for k, v in {blob!r}.items():
    os.makedirs(os.path.dirname(f"{{W}}/{{k}}"), exist_ok=True)
    open(f"{{W}}/{{k}}", "wb").write(base64.b64decode(v))
SHA = {sha!r}
for k, v in SHA.items():
    assert hashlib.sha256(open(f"{{W}}/{{k}}", "rb").read()).hexdigest() == v, k
print("code files", {{k: v[:12] for k, v in SHA.items()}}, flush=True)
O = "/kaggle/working/out"
os.makedirs(O, exist_ok=True)
T0 = time.time()
MODE, ARG = {mode!r}, {arg!r}
print("start", time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "UTC | cpus", os.cpu_count(), "| mode", MODE, flush=True)

def step(tag, cmd, env_extra):
    env = dict(os.environ, **env_extra)
    print("### STEP", tag, " ".join(cmd[1:]), flush=True)
    t = time.time()
    with open(f"{{O}}/{{tag}}.log", "w") as lf:
        p = subprocess.run(cmd, cwd=W, env=env, stdout=lf, stderr=subprocess.STDOUT)
    print(open(f"{{O}}/{{tag}}.log").read()[-6000:], flush=True)
    print("### STEP EXIT", tag, p.returncode, f"{{(time.time() - t) / 60:.1f}} min", flush=True)
    return p.returncode

BLAS1 = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
FLAGS = {{"S64": ["train/exp/t73/snet.py", "--width", "64", "--dil", "1,2,4,1"],
          "S96": ["train/exp/t73/snet.py", "--width", "96", "--dil", "1,2,4,1"],
          "S6": ["train/exp/t73/snet.py", "--width", "64", "--dil", "1,2,4,8,2,1"],
          "DaNF": ["train/exp/t73/dualnet_nf.py", "--single-head"]}}
def cmd_of(v, split, s, extra=()):
    name = f"T73{{v}}_{{split.lower()}}_s{{s}}"
    return name, [sys.executable] + FLAGS[v] + ["--name", name, "--split", split, "--seed", str(s), "--out", O] + \\
        ([] if split == "full" else ["--light"]) + list(extra)
'''
body = '''
if MODE == "smoke":
    rc = {}
    for v, split in (("S64", "V1"), ("S96", "VM"), ("S6", "full"), ("DaNF", "V1")):
        name, cmd = cmd_of(v, split, 9, ["--max-train", "64", "--epochs", "1"])
        rc[name] = step(name, cmd, {})
    rc["eval_selftest"] = step("t73_eval_selftest", [sys.executable, "train/exp/t73/t73_eval.py", "--out", O,
                                                     "--self-test"], BLAS1)
    subprocess.run("rm -rf /kaggle/working/t73tmp", shell=True)
    rc["build_selftest"] = step("t73_build_selftest", [sys.executable, "train/exp/t73/t73_build.py", "--out", O,
                                                       "--build", "S64:i,S96:ii,DaNF:nf", "--self-test"], {})
    subprocess.run(f"rm -f {O}/*.pt {O}/*.npy", shell=True)
    print("ALL", rc, f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
    sys.exit(max(rc.values()))
if MODE == "eval":
    r = step("t73_eval", [sys.executable, "train/exp/t73/t73_eval.py", "--out", O], BLAS1)
    subprocess.run("rm -rf /kaggle/working/t73tmp", shell=True)
    sys.exit(r)
if MODE == "build":
    sys.exit(step("t73_build", [sys.executable, "train/exp/t73/t73_build.py", "--out", O, "--build", ARG], {}))

import torch
subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
ngpu = torch.cuda.device_count()
assert ngpu >= 1, "no GPU"
if MODE == "gpu":                      # Da-NF first (the longest runs), then S96, S6, S64
    JOBS = [(v, f, s) for v in ("DaNF", "S96", "S6", "S64") for f in ("V1", "VM") for s in (0, 1)]
else:                                  # full: 3 full-data seeds of each passing variant
    vs = ARG.split(",")
    assert vs and all(v in FLAGS for v in vs), vs
    JOBS = [(v, "full", s) for v in sorted(vs, key=lambda v: v != "DaNF") for s in (0, 1, 2)]
q = queue.Queue()
for j in JOBS:
    q.put(j)
rc = {}
def worker(w):
    while True:
        try:
            v, split, s = q.get_nowait()
        except queue.Empty:
            return
        name, cmd = cmd_of(v, split, s)
        env = dict(os.environ, OMP_NUM_THREADS="2", CUDA_VISIBLE_DEVICES=str(w % ngpu))
        t = time.time()
        print("### RUN", f"w{w}", " ".join(cmd[1:]), flush=True)
        with open(f"{O}/{name}.log", "w") as lf:
            p = subprocess.run(cmd, cwd=W, env=env, stdout=lf, stderr=subprocess.STDOUT)
        rc[name] = [p.returncode, round((time.time() - t) / 60, 1)]
        tail = [l for l in open(f"{O}/{name}.log") if l.startswith(("params", "RESULT", "Traceback")) or "Error" in l]
        print("### DONE", name, "exit", p.returncode, f"{(time.time() - t) / 60:.1f} min", "".join(tail)[-2500:], flush=True)
ts = [threading.Thread(target=worker, args=(w,)) for w in range(2 * ngpu)]
[t.start() for t in ts]; [t.join() for t in ts]
json.dump({"rc": rc, "wall_min": round((time.time() - T0) / 60, 1), "ngpu": ngpu}, open(f"{O}/t73_{MODE}_rc.json", "w"))
print("ALL", rc, f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
# exit 0 even if a run failed, so the finished runs stay mountable as a kernel source (T67); the eval asserts files
sys.exit(0)
'''
open(out, "w").write(head + body)
PY

cat > "$work/kernel-metadata.json" <<EOF
{"id": "$K", "title": "$SLUG", "code_file": "runner.py", "language": "python",
 "kernel_type": "script", "is_private": "true", "enable_gpu": "$GPU", "enable_internet": "false",
 "competition_sources": ["hackathon-ia-pucp-2026"], "dataset_sources": $DS, "kernel_sources": $SRC}
EOF
python -c "import ast; ast.parse(open('$work/runner.py').read()); print('runner.py parses')"
python -c "import json; json.load(open('$work/kernel-metadata.json')); print('metadata parses')"
if [ "${DRY:-0}" = 1 ]; then
  sed -n '/^MODE, ARG/,/^def step/p' "$work/runner.py"; sed -n '/^FLAGS/,/^body/p' "$work/runner.py" | head -12
  cat "$work/kernel-metadata.json"; exit 0
fi
for i in 1 2 3; do
  if [ "$GPU" = true ]; then
    timeout 580 kaggle kernels push -p "$work" --accelerator NvidiaTeslaT4 && break
  else
    timeout 580 kaggle kernels push -p "$work" && break
  fi
  echo "push retry $i"; sleep 20
done
echo "pushed $K $(date -u +%H:%M)"
