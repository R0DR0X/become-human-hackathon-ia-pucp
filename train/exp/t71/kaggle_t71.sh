#!/usr/bin/env bash
# T71: hour-head dual-grid net D (train/exp/t46/dualnet.py default mode) in the C19 slot, all on PRIVATE Kaggle kernels
# (S25).  This PC only pushes kernels, relays the 4 T46 validation files and fetches small result files and zips.
# Nothing is ever submitted or made public.
#   bash train/exp/t71/kaggle_t71.sh dval        # private dataset bh-t71-dval: the 4 T46 D validation runs (Colab)
#   bash train/exp/t71/kaggle_t71.sh gpu         # GPU bh-t71-d (T4 x2): D seed 2 on V1/VM + D seeds 0,1,2 --split full
#   bash train/exp/t71/kaggle_t71.sh smoke       # CPU bh-t71-smoke: eval self-test + build self-test
#   bash train/exp/t71/kaggle_t71.sh eval        # CPU bh-t71-eval: C19 analog with (a) / (b) (PREREG.md)
#   CHOICE=a|b bash train/exp/t71/kaggle_t71.sh build   # CPU bh-t71-build: C19 / C20dm rebuild checks, C22, C22dm
#   bash train/exp/t71/kaggle_t71.sh status <slug>
#   bash train/exp/t71/kaggle_t71.sh fetch <slug> [pattern]     # into train/exp/t71/out/<slug>/ (default json/log/txt)
# DRY=1 builds and parses the runner without pushing.  dualnet.py is shipped byte for byte (sha256 asserted below).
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
  K="$U/$2"; PAT="${3:-.*(\.json|\.log|\.txt)$}"; DEST="train/exp/t71/out/$2"
  mkdir -p "$DEST"
  work=$(mktemp -d); trap 'rm -rf "$work"' EXIT          # /tmp is RAM-backed: removed on exit
  for i in 1 2 3 4; do
    timeout 500 kaggle kernels output "$K" -p "$work" --file-pattern "$PAT" > "$work/.fetch.err" 2>&1 && break
    tail -2 "$work/.fetch.err" >&2; sleep 20
  done
  rm -rf "$work/bh" "$work/.fetch.err"                     # the shipped code copy is not needed
  cp -r "$work/." "$DEST/"
  find "$DEST" -type f | head -60
  exit 0
fi
if [ "$MODE" = dval ]; then
  work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
  for f in v1_s0 v1_s1 vm_s0 vm_s1; do
    cp "train/exp/out/t46/T46D_${f}_val_scored.npy" "train/exp/out/t46/T46D_${f}.json" "$work/"
  done
  cat > "$work/dataset-metadata.json" <<EOF
{"title": "bh-t71-dval", "id": "$U/bh-t71-dval", "licenses": [{"name": "unknown"}], "isPrivate": true}
EOF
  mkdir -p train/exp/t71/out
  (cd "$work" && sha256sum T46D* | tee "$OLDPWD/train/exp/t71/out/bh-t71-dval_sha256.txt")
  for i in 1 2 3; do
    timeout 580 kaggle datasets create -p "$work" --dir-mode skip && break
    echo "retry $i"; sleep 20
  done
  echo "created $U/bh-t71-dval $(date -u +%H:%M)"
  exit 0
fi

[ "$(sha256sum train/exp/t46/dualnet.py | cut -d' ' -f1)" = "$DUALNET_SHA" ] || { echo "t46/dualnet.py changed" >&2; exit 2; }
C="train/common.py"
EVALF="train/exp/t29/zoo.py train/exp/t25/h00.py train/exp/t25/fitter.py train/exp/t50/t50_lib.py
       train/exp/t50/inputs_sha256.json train/exp/t58/t54_lib.py train/exp/t58/t58_lib.py train/exp/t58/da_sha256.json
       train/exp/t43/zoo43.py train/exp/t71/t71_eval.py train/exp/t71/dval_sha256.json"
BUILDF="train/nb/bh_repro.py train/exp/t71/t71_build.py"
EVAL_SRC="\"$U/bh-sweep1\",\"$U/bh-unet6k\",\"$U/bh-unet7\",\"$U/bh-t22b-v1\",\"$U/bh-t22b-vm\""
EVAL_DS="\"$U/bh-t50-v1members\",\"$U/bh-t58-da\",\"$U/bh-t71-dval\""
BUILD_SRC="\"$U/bh-t62-build\",\"$U/bh-t52-da\",\"$U/bh-t66-build\""
ARG=""
case "$MODE" in
  gpu)   GPU=true; FILES="$C train/exp/t46/dualnet.py"; SRC="[]"; DS="[]"; SLUG=bh-t71-d ;;
  smoke) GPU=false; FILES="$C $EVALF $BUILDF"; SRC="[$EVAL_SRC,$BUILD_SRC]"; DS="[$EVAL_DS]"; SLUG=bh-t71-smoke ;;
  eval)  GPU=false; FILES="$C $EVALF"; SRC="[$EVAL_SRC,\"$U/bh-t71-d\"]"; DS="[$EVAL_DS]"; SLUG=bh-t71-eval ;;
  build) GPU=false; FILES="$C $BUILDF"; SRC="[$BUILD_SRC,\"$U/bh-t71-d\"]"; DS="[]"; SLUG=bh-t71-build
         case "${CHOICE:-}" in a|b) ARG="$CHOICE" ;; *) echo "build needs CHOICE=a|b (the bh-t71-eval choice)" >&2; exit 2 ;; esac ;;
  *) echo "mode: dval | gpu | smoke | eval | build | status <slug> | fetch <slug> [pattern]" >&2; exit 2 ;;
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
'''
body = '''
if MODE == "smoke":
    r1 = step("t71_eval_selftest", [sys.executable, "train/exp/t71/t71_eval.py", "--out", O, "--self-test"], BLAS1)
    subprocess.run("rm -rf /kaggle/working/t71tmp", shell=True)
    r2 = step("t71_build_selftest_a", [sys.executable, "train/exp/t71/t71_build.py", "--out", O, "--choice", "a",
                                       "--self-test"], {})
    r3 = step("t71_build_selftest_b", [sys.executable, "train/exp/t71/t71_build.py", "--out", O, "--choice", "b",
                                       "--self-test"], {})
    print("ALL eval selftest", r1, "build selftest a", r2, "b", r3, f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
    sys.exit(max(r1, r2, r3))
if MODE == "eval":
    r = step("t71_eval", [sys.executable, "train/exp/t71/t71_eval.py", "--out", O], BLAS1)
    subprocess.run("rm -rf /kaggle/working/t71tmp", shell=True)
    sys.exit(r)
if MODE == "build":
    sys.exit(step("t71_build", [sys.executable, "train/exp/t71/t71_build.py", "--out", O, "--choice", ARG], {}))

# GPU: D = t46/dualnet.py default mode (no --single-head, no --keep-hours)
import torch
subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
ngpu = torch.cuda.device_count()
assert ngpu >= 1, "no GPU"
JOBS = [("full", 0), ("full", 1), ("full", 2), ("V1", 2), ("VM", 2)]
q = queue.Queue()
for j in JOBS:
    q.put(j)
rc = {}
def worker(w):
    while True:
        try:
            split, s = q.get_nowait()
        except queue.Empty:
            return
        name = f"T71D_{split.lower()}_s{s}"
        cmd = [sys.executable, "train/exp/t46/dualnet.py", "--name", name, "--split", split, "--seed", str(s),
               "--out", O] + ([] if split == "full" else ["--light"])
        env = dict(os.environ, OMP_NUM_THREADS="2", CUDA_VISIBLE_DEVICES=str(w % ngpu))
        t = time.time()
        print("### RUN", f"w{w}", " ".join(cmd[1:]), flush=True)
        with open(f"{O}/{name}.log", "w") as lf:
            p = subprocess.run(cmd, cwd=W, env=env, stdout=lf, stderr=subprocess.STDOUT)
        rc[name] = p.returncode
        tail = [l for l in open(f"{O}/{name}.log") if l.startswith(("params", "RESULT", "Traceback")) or "Error" in l]
        print("### DONE", name, "exit", p.returncode, f"{(time.time() - t) / 60:.1f} min", "".join(tail)[-2500:], flush=True)
ts = [threading.Thread(target=worker, args=(w,)) for w in range(2 * ngpu)]
[t.start() for t in ts]; [t.join() for t in ts]
json.dump(rc, open(f"{O}/t71_gpu_rc.json", "w"))
print("ALL", rc, f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
# exit 0 even if a run failed, so the finished runs stay mountable as a kernel source (T67); downstream asserts files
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
  sed -n '/^MODE, ARG/,$p' "$work/runner.py" | head -12; cat "$work/kernel-metadata.json"; exit 0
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
