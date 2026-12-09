#!/usr/bin/env bash
# T67: Da config diversity, all on PRIVATE Kaggle kernels (S25).  This PC only pushes kernels and fetches small result
# files and zips.  Nothing is ever submitted or made public.
#   bash train/exp/t67/kaggle_t67.sh smoke        # CPU bh-t67-smoke: check67.py + eval self-test + build self-test
#   bash train/exp/t67/kaggle_t67.sh gpu          # GPU bh-t67 (T4 x2): 6 variants x seeds 0,1 x V1/VM (24 runs, 4 procs)
#   bash train/exp/t67/kaggle_t67.sh full         # GPU bh-t67-full (T4 x2): 6 variants x seeds 0,1 --split full (12 runs)
#   bash train/exp/t67/kaggle_t67.sh lags         # GPU bh-t67-lags: L1 and L4 x seeds 0,1 x V1/VM/full (12 runs; bh-t67 and
#                                                 #   bh-t67-full v1 passed "--lags -1,0,1", which argparse rejected)
#   bash train/exp/t67/kaggle_t67.sh relay        # private dataset bh-t67-runs: the finished runs of bh-t67 / bh-t67-full
#   bash train/exp/t67/kaggle_t67.sh eval         # CPU bh-t67-eval: C19 analog with the widened Da slot (PREREG.md)
#   VARIANTS=TH,HD,... bash train/exp/t67/kaggle_t67.sh build   # CPU bh-t67-build: C19 rebuild check, C20v, C20v+m
#   bash train/exp/t67/kaggle_t67.sh status <slug>
#   bash train/exp/t67/kaggle_t67.sh fetch <slug> [pattern]     # into train/exp/t67/out/<slug>/ (default json/log/txt)
# DRY=1 builds and parses the runner without pushing.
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
  K="$U/$2"; PAT="${3:-.*(\.json|\.log|\.txt)$}"; DEST="train/exp/t67/out/$2"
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

if [ "$MODE" = relay ]; then
  # bh-t67 and bh-t67-full ended with status ERROR (their L1/L4 runs failed on argparse), and Kaggle does not mount the
  # output of a failed kernel version as a source.  Their finished runs (json + float16 npy, ~115 MB) are relayed byte for
  # byte into the PRIVATE dataset bh-t67-runs through a RAM temp dir that is removed on exit.
  work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
  mkdir "$work/p"
  for k in bh-t67 bh-t67-full; do
    for i in 1 2 3; do
      timeout 580 kaggle kernels output "$U/$k" -p "$work/$k" --file-pattern 'T67.*(_val_scored\.npy|_test_scored\.npy|\.json)$' \
        > /dev/null 2>&1 && break
      echo "retry $k $i"; sleep 20
    done
    find "$work/$k" -type f \( -name 'T67*_scored.npy' -o -name 'T67*.json' \) -exec mv {} "$work/p/" \;
  done
  cat > "$work/p/dataset-metadata.json" <<EOF
{"title": "bh-t67-runs", "id": "$U/bh-t67-runs", "licenses": [{"name": "unknown"}], "isPrivate": true}
EOF
  mkdir -p train/exp/t67/out
  (cd "$work/p" && sha256sum T67* | tee "$OLDPWD/train/exp/t67/out/bh-t67-runs_sha256.txt" | wc -l)
  du -sh "$work/p"
  for i in 1 2 3; do
    timeout 580 kaggle datasets create -p "$work/p" --dir-mode skip && break
    echo "retry $i"; sleep 20
  done
  echo "created $U/bh-t67-runs $(date -u +%H:%M)"
  exit 0
fi

C="train/common.py"
EVALF="train/exp/t29/zoo.py train/exp/t25/h00.py train/exp/t25/fitter.py train/exp/t50/t50_lib.py
       train/exp/t50/inputs_sha256.json train/exp/t58/t54_lib.py train/exp/t58/t58_lib.py train/exp/t58/da_sha256.json
       train/exp/t43/zoo43.py train/exp/t67/t67_eval.py"
BUILDF="train/nb/bh_repro.py train/exp/t67/t67_build.py"
NETF="train/exp/t67/dualnet67.py train/exp/t67/t67_variants.py"
EVAL_SRC="\"$U/bh-sweep1\",\"$U/bh-unet6k\",\"$U/bh-unet7\",\"$U/bh-t22b-v1\",\"$U/bh-t22b-vm\",\"$U/bh-t56\""
EVAL_DS="[\"$U/bh-t50-v1members\",\"$U/bh-t58-da\"]"
BUILD_SRC="\"$U/bh-t62-build\",\"$U/bh-t52-da\",\"$U/bh-t63-combo\""
ARG=""
case "$MODE" in
  smoke) GPU=false; FILES="$C $NETF train/exp/t46/dualnet.py train/exp/t67/check67.py $EVALF $BUILDF"
         SRC="[$EVAL_SRC,$BUILD_SRC]"; DS="$EVAL_DS" ;;
  gpu)   GPU=true; FILES="$C $NETF"; SRC="[]"; DS="[]" ;;
  full)  GPU=true; FILES="$C $NETF"; SRC="[]"; DS="[]" ;;
  lags)  GPU=true; FILES="$C $NETF"; SRC="[]"; DS="[]" ;;
  eval)  GPU=false; FILES="$C train/exp/t67/t67_variants.py $EVALF"; SRC="[$EVAL_SRC,\"$U/bh-t67-lags\"]"
         DS="[\"$U/bh-t50-v1members\",\"$U/bh-t58-da\",\"$U/bh-t67-runs\"]" ;;
  build) GPU=false; FILES="$C train/exp/t67/t67_variants.py $BUILDF"
         SRC="[$BUILD_SRC,\"$U/bh-t67-lags\"]"; DS="[\"$U/bh-t67-runs\"]"
         [ -n "${VARIANTS:-}" ] || { echo "build needs VARIANTS=TH,HD,... (the PREREG choice of bh-t67-eval)" >&2; exit 2; }
         ARG="$VARIANTS" ;;
  *) echo "mode: smoke | gpu | full | lags | eval | build | status <slug> | fetch <slug> [pattern]" >&2; exit 2 ;;
esac
SLUG="bh-t67$([ "$MODE" = gpu ] || echo "-$MODE")"
K="$U/$SLUG"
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
sys.path.insert(0, f"{{W}}/train/exp/t67")
from t67_variants import VARIANTS, DA_FLAGS, SEEDS, run_name

def step(tag, cmd, env_extra, cwd=W):
    env = dict(os.environ, **env_extra)
    print("### STEP", tag, " ".join(cmd[1:]), flush=True)
    t = time.time()
    with open(f"{{O}}/{{tag}}.log", "w") as lf:
        p = subprocess.run(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    print(open(f"{{O}}/{{tag}}.log").read()[-6000:], flush=True)
    print("### STEP EXIT", tag, p.returncode, f"{{(time.time() - t) / 60:.1f}} min", flush=True)
    return p.returncode

BLAS1 = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

def sweep(jobs, nw, gpu):
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    rc = {{}}
    ngpu = max(1, nw // 2)
    def worker(w):
        while True:
            try:
                v, split, s = q.get_nowait()
            except queue.Empty:
                return
            name = run_name(v, split, s)
            cmd = [sys.executable, "train/exp/t67/dualnet67.py", "--name", name, "--split", split, "--seed", str(s),
                   "--out", O] + DA_FLAGS + VARIANTS[v] + ([] if split == "full" else ["--light"])
            env = dict(os.environ, OMP_NUM_THREADS="2")
            if gpu:
                env["CUDA_VISIBLE_DEVICES"] = str(w % ngpu)
            t = time.time()
            print("### RUN", f"w{{w}}", " ".join(cmd[1:]), flush=True)
            with open(f"{{O}}/{{name}}.log", "w") as lf:
                p = subprocess.run(cmd, cwd=W, env=env, stdout=lf, stderr=subprocess.STDOUT)
            rc[name] = p.returncode
            tail = [l for l in open(f"{{O}}/{{name}}.log") if l.startswith(("params", "RESULT", "Traceback")) or "Error" in l]
            print("### DONE", name, "exit", p.returncode, f"{{(time.time() - t) / 60:.1f}} min", "".join(tail)[-2500:], flush=True)
    ts = [threading.Thread(target=worker, args=(w,)) for w in range(nw)]
    [t.start() for t in ts]; [t.join() for t in ts]
    print("RUNS", rc, f"wall {{(time.time() - T0) / 60:.1f}} min", flush=True)
    return rc

ORDER = ["W96", "L4", "DO", "TH", "HD", "L1"]          # slowest first
assert sorted(ORDER) == sorted(VARIANTS)
'''
body = '''
if MODE == "smoke":
    r0 = step("check67", [sys.executable, "train/exp/t67/check67.py", "--work", "/kaggle/working/c67", "--json",
                          f"{O}/check67.json"], {})
    subprocess.run("rm -rf /kaggle/working/c67", shell=True)
    r1 = step("t67_eval_selftest", [sys.executable, "train/exp/t67/t67_eval.py", "--out", O, "--self-test"], BLAS1)
    subprocess.run("rm -rf /kaggle/working/t67tmp", shell=True)
    r2 = step("t67_build_selftest", [sys.executable, "train/exp/t67/t67_build.py", "--out", O, "--variants",
                                     ",".join(VARIANTS), "--self-test"], {})
    print("ALL check67", r0, "eval selftest", r1, "build selftest", r2, f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
    sys.exit(max(r0, r1, r2))
if MODE == "eval":
    r = step("t67_eval", [sys.executable, "train/exp/t67/t67_eval.py", "--out", O], BLAS1)
    subprocess.run("rm -rf /kaggle/working/t67tmp", shell=True)
    sys.exit(r)
if MODE == "build":
    sys.exit(step("t67_build", [sys.executable, "train/exp/t67/t67_build.py", "--out", O, "--variants", ARG], {}))

import torch
subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
ngpu = torch.cuda.device_count()
assert ngpu >= 1, "no GPU"
if MODE == "gpu":
    jobs = [(v, f, s) for f in ("V1", "VM") for v in ORDER for s in SEEDS]      # V1 (longest) first
elif MODE == "lags":
    jobs = [(v, f, s) for f in ("full", "V1", "VM") for v in ("L4", "L1") for s in SEEDS]
else:
    jobs = [(v, "full", s) for v in ORDER for s in SEEDS]
rc = sweep(jobs, 2 * ngpu, True)
print("ALL", rc, f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
sys.exit(max(rc.values()))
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
  sed -n '/^O = /,$p' "$work/runner.py" | head -20; cat "$work/kernel-metadata.json"; exit 0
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
