#!/usr/bin/env bash
# T92: L1->MSE W64 U-Nets for the ens20 half of the slot, all on PRIVATE Kaggle kernels (S25).  This PC only pushes
# kernels and fetches small result files and zips.  Nothing is ever submitted or made public.  (Pattern of
# train/exp/t90/kaggle_t90.sh, not edited.)
#   bash train/exp/t92/kaggle_t92.sh smoke        # CPU bh-t92-smoke: check92 + eval self-test + build self-test
#   bash train/exp/t92/kaggle_t92.sh gpu          # GPU bh-t92 (T4 x2): {V1, VM} x {P, UL} x seeds 0-2 (12 runs)
#   bash train/exp/t92/kaggle_t92.sh eval         # CPU bh-t92-eval: C28l analogs, PREREG decision
#   bash train/exp/t92/kaggle_t92.sh full         # GPU bh-t92-full: 6 full-data UL seeds (only if UL passed)
#   UV=item|base bash train/exp/t92/kaggle_t92.sh build   # CPU bh-t92-build: C26/C28l checks + C29u / C29um2 zips
#   RUNSRC=colab bash ... eval / FULLSRC=colab bash ... build   # use the Colab runs (private datasets bh-t92-cval /
#                                                  bh-t92-cfull from colab_t92.sh fetch) instead of bh-t92 / bh-t92-full
#   bash train/exp/t92/kaggle_t92.sh status <slug>
#   bash train/exp/t92/kaggle_t92.sh fetch <slug> [pattern]  # into train/exp/t92/out/<slug>/ (default json/log/txt)
# DRY=1 builds and parses the runner without pushing.  GPU runners always exit 0 (Kaggle does not mount the output of a
# failed kernel version, T67); per-run exit codes are in t92_gpu_rc.json and the eval / build check every file.
set -euo pipefail
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
MODE="$1"
U=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')
[ -n "$U" ] || { echo "no kaggle user" >&2; exit 2; }

if [ "$MODE" = status ]; then
  for i in 1 2 3; do timeout 120 kaggle kernels status "$U/$2" 2>&1 | tail -1 && break; sleep 10; done; exit 0
fi
if [ "$MODE" = fetch ]; then
  K="$U/$2"; PAT="${3:-.*(\.json|\.log|\.txt)$}"; DEST="train/exp/t92/out/$2"
  mkdir -p "$DEST"
  work=$(mktemp -d); trap 'rm -rf "$work"' EXIT          # /tmp is RAM-backed: removed on exit
  for i in 1 2 3; do
    timeout 500 kaggle kernels output "$K" -p "$work" --file-pattern "$PAT" > "$work/.fetch.err" 2>&1 && break
    tail -2 "$work/.fetch.err" >&2; sleep 20
  done
  rm -rf "$work/bh" "$work/.fetch.err"                     # the shipped code copy is not needed
  cp -r "$work/." "$DEST/"
  find "$DEST" -type f | head -80
  exit 0
fi

C="train/common.py"
NETF="train/exp/t92/unet92.py train/exp/t92/t92_runs.py"
EVALF="train/exp/t29/zoo.py train/exp/t25/h00.py train/exp/t25/fitter.py train/exp/t50/t50_lib.py
       train/exp/t50/inputs_sha256.json train/exp/t58/t54_lib.py train/exp/t58/t58_lib.py train/exp/t58/da_sha256.json
       train/exp/t43/zoo43.py train/exp/t66/t66_lib.py train/exp/t83/t83_lib.py train/exp/t92/t92_runs.py
       train/exp/t92/t92_eval.py"
BUILDF="train/nb/bh_repro.py train/exp/t63/t63_build.py train/exp/t29/zoo.py train/exp/t25/h00.py
        train/exp/t58/t54_lib.py train/exp/t58/t58_lib.py train/exp/t83/t83_lib.py train/exp/t83/t83_build.py
        train/exp/t92/t92_runs.py train/exp/t92/t92_build.py"
EVAL_SRC="\"$U/bh-sweep1\",\"$U/bh-unet6k\",\"$U/bh-unet7\",\"$U/bh-t22b-v1\",\"$U/bh-t22b-vm\",\"$U/bh-t90\""
EVAL_DS="\"$U/bh-t50-v1members\",\"$U/bh-t58-da\""
BUILD_SRC="\"$U/bh-t62-build\",\"$U/bh-t66-build\",\"$U/bh-t52-da\",\"$U/bh-t90-full\""
ARG=""
case "$MODE" in
  smoke) GPU=false; FILES="$C $NETF train/exp/unet.py train/exp/t92/check92.py $EVALF $BUILDF"
         SRC="[$EVAL_SRC,$BUILD_SRC]"; DS="[$EVAL_DS]"; SLUG=bh-t92-smoke; ARG="item" ;;
  gpu)   GPU=true; FILES="$C $NETF"; SRC="[]"; DS="[]"; SLUG=bh-t92 ;;
  full)  GPU=true; FILES="$C $NETF"; SRC="[]"; DS="[]"; SLUG=bh-t92-full ;;
  eval)  GPU=false; FILES="$C $EVALF"; SLUG=bh-t92-eval
         if [ "${RUNSRC:-kaggle}" = colab ]; then SRC="[$EVAL_SRC]"; DS="[$EVAL_DS,\"$U/bh-t92-cval\"]"
         else SRC="[$EVAL_SRC,\"$U/bh-t92\"]"; DS="[$EVAL_DS]"; fi ;;
  build) GPU=false; FILES="$C $BUILDF"; SLUG=bh-t92-build
         if [ "${FULLSRC:-kaggle}" = colab ]; then SRC="[$BUILD_SRC]"; DS="[\"$U/bh-t92-cfull\"]"
         else SRC="[$BUILD_SRC,\"$U/bh-t92-full\"]"; DS="[]"; fi
         case "${UV:-}" in item|base) ARG="$UV" ;; *) echo "build needs UV=item|base (bh-t92-eval build_uv)" >&2; exit 2 ;; esac ;;
  *) echo "mode: smoke | gpu | eval | full | build | status <slug> | fetch <slug> [pattern]" >&2; exit 2 ;;
esac
K="$U/$SLUG"
FILES=$(echo $FILES | tr ' ' '\n' | awk '!s[$0]++' | tr '\n' ' ')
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
print("start", time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "UTC | cpus", os.cpu_count(), "| mode", MODE, ARG, flush=True)
sys.path.insert(0, f"{{W}}/train/exp/t92")
from t92_runs import UNET_FLAGS, CONFIGS, SEEDS, FULL_SEEDS, FOLDS, run_name

def step(tag, cmd, env_extra, cwd=W):
    env = dict(os.environ, **env_extra)
    print("### STEP", tag, " ".join(cmd[1:]), flush=True)
    t = time.time()
    with open(f"{{O}}/{{tag}}.log", "w") as lf:
        p = subprocess.run(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    print(open(f"{{O}}/{{tag}}.log").read()[-8000:], flush=True)
    print("### STEP EXIT", tag, p.returncode, f"{{(time.time() - t) / 60:.1f}} min", flush=True)
    return p.returncode

BLAS1 = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
'''
body = '''
if MODE == "smoke":
    rc = {}
    rc["check92"] = step("check92", [sys.executable, "train/exp/t92/check92.py", "--work", "/kaggle/working/c92",
                                     "--json", f"{O}/check92.json"], {})
    subprocess.run("rm -rf /kaggle/working/c92", shell=True)
    rc["eval_selftest"] = step("t92_eval_selftest", [sys.executable, "train/exp/t92/t92_eval.py", "--out", O,
                                                     "--self-test"], BLAS1)
    subprocess.run("rm -rf /kaggle/working/t92tmp", shell=True)
    rc["build_selftest"] = step("t92_build_selftest", [sys.executable, "train/exp/t92/t92_build.py", "--out",
                                                       f"{O}/b", "--uv", ARG, "--self-test"], {})
    subprocess.run(f"rm -f {O}/b/*.zip", shell=True)
    print("ALL", rc, f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
    sys.exit(max(rc.values()))
if MODE == "eval":
    r = step("t92_eval", [sys.executable, "train/exp/t92/t92_eval.py", "--out", O], BLAS1)
    subprocess.run("rm -rf /kaggle/working/t92tmp", shell=True)
    sys.exit(r)
if MODE == "build":
    sys.exit(step("t92_build", [sys.executable, "train/exp/t92/t92_build.py", "--out", O, "--uv", ARG], {}))

import torch
subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
ngpu = torch.cuda.device_count()
assert ngpu >= 1, "no GPU"
q = queue.Queue()
if MODE == "gpu":
    jobs = [(c, f, s) for f in FOLDS for s in SEEDS for c in CONFIGS]          # V1 (longest) first, pairs adjacent
else:                                                                           # full: UL only
    jobs = [("UL", "full", s) for s in FULL_SEEDS]
for j in jobs:
    q.put(j)
rc = {}
def worker(w):
    while True:
        try:
            cfg, split, s = q.get_nowait()
        except queue.Empty:
            return
        name = run_name(cfg, split, s)
        cmd = [sys.executable, "train/exp/t92/unet92.py", "--name", name, "--split", split, "--seed", str(s),
               "--out", O] + UNET_FLAGS + CONFIGS[cfg] + ([] if split == "full" else ["--light"])
        env = dict(os.environ, OMP_NUM_THREADS="2", CUDA_VISIBLE_DEVICES=str(w % ngpu))
        t = time.time()
        print("### RUN", f"w{w}", " ".join(cmd[1:]), flush=True)
        with open(f"{O}/{name}.log", "w") as lf:
            p = subprocess.run(cmd, cwd=W, env=env, stdout=lf, stderr=subprocess.STDOUT)
        rc[name] = [p.returncode, round((time.time() - t) / 60, 1)]
        tail = [l for l in open(f"{O}/{name}.log") if l.startswith(("RESULT", "Traceback")) or "Error" in l]
        print("### DONE", name, "exit", p.returncode, f"{(time.time() - t) / 60:.1f} min", "".join(tail)[-3000:], flush=True)
ts = [threading.Thread(target=worker, args=(w,)) for w in range(2 * ngpu)]
[t.start() for t in ts]; [t.join() for t in ts]
json.dump({"rc": rc, "wall_min": round((time.time() - T0) / 60, 1), "ngpu": ngpu, "mode": MODE},
          open(f"{O}/t92_gpu_rc.json", "w"), indent=1)
print("ALL", rc, f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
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
  sed -n '/^MODE, ARG/,/^def step/p' "$work/runner.py"; cat "$work/kernel-metadata.json"; exit 0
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
