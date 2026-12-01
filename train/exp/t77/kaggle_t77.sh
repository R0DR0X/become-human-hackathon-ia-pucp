#!/usr/bin/env bash
# T77: dry-regime Da, all on PRIVATE Kaggle kernels (S25).  This PC only pushes kernels and fetches small result files
# and zips.  Nothing is ever submitted or made public.  (Pattern of train/exp/t67/kaggle_t67.sh.)
#   bash train/exp/t77/kaggle_t77.sh smoke        # CPU bh-t77-smoke: check77.py + t77_build.py --self-test
#   bash train/exp/t77/kaggle_t77.sh gpu          # GPU bh-t77 (T4 x2): Da, w3, tau10 x seeds 0-2 x V2/V1 (18 runs)
#   bash train/exp/t77/kaggle_t77.sh full         # GPU bh-t77-full (T4 x2): w3, tau10 x seeds 0-2 --split full (6 runs;
#                                                 #   only the PREREG pick is ever used)
#   bash train/exp/t77/kaggle_t77.sh eval         # CPU bh-t77-eval: V2 / V1 analogs and the PREREG decision
#   CONFIG=w3|tau10 bash train/exp/t77/kaggle_t77.sh build   # CPU bh-t77-build: C19/C20d/C20dm rebuild checks, C20dy(m)
#   bash train/exp/t77/kaggle_t77.sh status <slug>
#   bash train/exp/t77/kaggle_t77.sh fetch <slug> [pattern]  # into train/exp/t77/out/<slug>/ (default json/log/txt)
# DRY=1 builds and parses the runner without pushing.  The GPU runners always exit 0 (Kaggle does not mount the output of
# a failed kernel version, T67); per-run exit codes are in the log ("RUNS {...}") and the eval checks every file.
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
  K="$U/$2"; PAT="${3:-.*(\.json|\.log|\.txt)$}"; DEST="train/exp/t77/out/$2"
  mkdir -p "$DEST"
  work=$(mktemp -d); trap 'rm -rf "$work"' EXIT          # /tmp is RAM-backed: removed on exit
  for i in 1 2 3; do
    timeout 500 kaggle kernels output "$K" -p "$work" --file-pattern "$PAT" > "$work/.fetch.err" 2>&1 && break
    tail -2 "$work/.fetch.err" >&2; sleep 20
  done
  rm -rf "$work/bh" "$work/.fetch.err"                     # the shipped code copy is not needed
  cp -r "$work/." "$DEST/"
  find "$DEST" -type f | head -60
  exit 0
fi

C="train/common.py"
NETF="train/exp/t77/dualnet77.py train/exp/t77/t77_runs.py"
EVALF="train/exp/t29/zoo.py train/exp/t25/h00.py train/exp/t25/fitter.py train/exp/t50/t50_lib.py
       train/exp/t50/inputs_sha256.json train/exp/t58/t54_lib.py train/exp/t58/t58_lib.py train/exp/t58/da_sha256.json
       train/exp/t43/zoo43.py train/exp/t66/t66_lib.py train/exp/t77/t77_runs.py train/exp/t77/t77_eval.py"
BUILDF="train/nb/bh_repro.py train/exp/t77/t77_runs.py train/exp/t77/t77_build.py"
EVAL_SRC="\"$U/bh-sweep1\",\"$U/bh-unet6k\",\"$U/bh-unet7\",\"$U/bh-t22b-v1\",\"$U/bh-t22b-vm\",\"$U/bh-t77\""
EVAL_DS="[\"$U/bh-t50-v1members\",\"$U/bh-t58-da\"]"
BUILD_SRC="\"$U/bh-t62-build\",\"$U/bh-t66-build\",\"$U/bh-t52-da\""
ARG=""
case "$MODE" in
  smoke) GPU=false; FILES="$C $NETF train/exp/t46/dualnet.py train/exp/t77/check77.py $BUILDF"
         SRC="[$BUILD_SRC]"; DS="[]" ;;
  gpu|full) GPU=true; FILES="$C $NETF"; SRC="[]"; DS="[]" ;;
  eval)  GPU=false; FILES="$C $EVALF"; SRC="[$EVAL_SRC]"; DS="$EVAL_DS" ;;
  build) GPU=false; FILES="$C $BUILDF"; SRC="[$BUILD_SRC,\"$U/bh-t77-full\"]"; DS="[]"
         [ -n "${CONFIG:-}" ] || { echo "build needs CONFIG=w3|tau10 (the PREREG pick of bh-t77-eval)" >&2; exit 2; }
         ARG="$CONFIG" ;;
  *) echo "mode: smoke | gpu | full | eval | build | status <slug> | fetch <slug> [pattern]" >&2; exit 2 ;;
esac
SLUG="bh-t77$([ "$MODE" = gpu ] || echo "-$MODE")"
K="$U/$SLUG"
FILES=$(echo $FILES | tr ' ' '\n' | awk '!s[$0]++' | tr '\n' ' ')
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
sha256sum $FILES | cut -c1-16,65-

python - "$MODE" "$ARG" "$work/runner.py" $FILES <<'PY'
import base64, hashlib, sys
mode, arg, out, *files = sys.argv[1:]
blob = {f: base64.b64encode(open(f, "rb").read()).decode() for f in files}
sha = {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}
head = f'''import base64, glob, hashlib, os, queue, subprocess, sys, threading, time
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
sys.path.insert(0, f"{{W}}/train/exp/t77")
from t77_runs import CONFIGS, DRY, DA_FLAGS, SEEDS, FOLDS, run_name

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

def sweep(jobs, nw):
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    rc = {{}}
    ngpu = max(1, nw // 2)
    def worker(w):
        while True:
            try:
                c, split, s = q.get_nowait()
            except queue.Empty:
                return
            name = run_name(c, split, s)
            cmd = [sys.executable, "train/exp/t77/dualnet77.py", "--name", name, "--split", split, "--seed", str(s),
                   "--out", O] + DA_FLAGS + CONFIGS[c] + ([] if split == "full" else ["--light"])
            env = dict(os.environ, OMP_NUM_THREADS="2", CUDA_VISIBLE_DEVICES=str(w % ngpu))
            t = time.time()
            print("### RUN", f"w{{w}}", " ".join(cmd[1:]), flush=True)
            with open(f"{{O}}/{{name}}.log", "w") as lf:
                p = subprocess.run(cmd, cwd=W, env=env, stdout=lf, stderr=subprocess.STDOUT)
            rc[name] = p.returncode
            tail = [l for l in open(f"{{O}}/{{name}}.log") if l.startswith(("params", "DRYWEIGHT", "RESULT", "Traceback"))
                    or "Error" in l]
            print("### DONE", name, "exit", p.returncode, f"{{(time.time() - t) / 60:.1f}} min", "".join(tail)[-2500:],
                  flush=True)
    ts = [threading.Thread(target=worker, args=(w,)) for w in range(nw)]
    [t.start() for t in ts]; [t.join() for t in ts]
    print("RUNS", rc, f"wall {{(time.time() - T0) / 60:.1f}} min", flush=True)
    return rc
'''
body = '''
if MODE == "smoke":
    r0 = step("check77", [sys.executable, "train/exp/t77/check77.py", "--work", "/kaggle/working/c77", "--json",
                          f"{O}/check77.json"], {})
    subprocess.run("rm -rf /kaggle/working/c77", shell=True)
    r1 = step("t77_build_selftest", [sys.executable, "train/exp/t77/t77_build.py", "--out", O, "--config", "tau10",
                                     "--self-test"], {})
    print("ALL check77", r0, "build selftest", r1, f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
    sys.exit(max(r0, r1))
if MODE == "eval":
    r = step("t77_eval", [sys.executable, "train/exp/t77/t77_eval.py", "--out", O], BLAS1)
    subprocess.run("rm -rf /kaggle/working/t77tmp", shell=True)
    sys.exit(r)
if MODE == "build":
    sys.exit(step("t77_build", [sys.executable, "train/exp/t77/t77_build.py", "--out", O, "--config", ARG], {}))

import torch
subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
ngpu = torch.cuda.device_count()
assert ngpu >= 1, "no GPU"
if MODE == "gpu":
    jobs = [(c, f, s) for f in FOLDS for s in SEEDS for c in CONFIGS]          # V2 first, configs interleaved
else:
    jobs = [(c, "full", s) for s in SEEDS for c in DRY]
rc = sweep(jobs, 2 * ngpu)
print("ALL", rc, "failed", [k for k, v in rc.items() if v], f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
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
  sed -n '/^O = /,$p' "$work/runner.py" | head -12; cat "$work/kernel-metadata.json"; exit 0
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
