#!/usr/bin/env bash
# T87: Da fine-tuned on the latest days, all on PRIVATE Kaggle kernels (S25).  This PC only pushes kernels and fetches
# small result files and zips.  Nothing is ever submitted or made public.  (Pattern of train/exp/t77 and t80.)
#   bash train/exp/t87/kaggle_t87.sh smoke        # CPU bh-t87-smoke: check87 + eval self-test + build self-test
#   bash train/exp/t87/kaggle_t87.sh gpu          # GPU bh-t87 (T4 x2): full-data Da-FT x 3 (bh-t52-da weights), then
#                                                 #   {V2, V1, VM} x seeds 0-2 plain Da + Da-FT (9 runs)
#   bash train/exp/t87/kaggle_t87.sh eval         # CPU bh-t87-eval: C20d analogs, PREREG decision
#   UV=ft|base bash train/exp/t87/kaggle_t87.sh build   # CPU bh-t87-build: rebuild checks, C27f / C27fm
#   bash train/exp/t87/kaggle_t87.sh status <slug>
#   bash train/exp/t87/kaggle_t87.sh fetch <slug> [pattern]  # into train/exp/t87/out/<slug>/ (default json/log/txt)
# DRY=1 builds and parses the runner without pushing.  The GPU runner always exits 0 (Kaggle does not mount the output of
# a failed kernel version, T67); per-run exit codes are in t87_gpu_rc.json and the eval checks every file.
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
  K="$U/$2"; PAT="${3:-.*(\.json|\.log|\.txt)$}"; DEST="train/exp/t87/out/$2"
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
NETF="train/exp/t87/dualnet87.py train/exp/t87/t87_runs.py"
EVALF="train/exp/t29/zoo.py train/exp/t25/h00.py train/exp/t25/fitter.py train/exp/t50/t50_lib.py
       train/exp/t50/inputs_sha256.json train/exp/t58/t54_lib.py train/exp/t58/t58_lib.py train/exp/t58/da_sha256.json
       train/exp/t43/zoo43.py train/exp/t66/t66_lib.py train/exp/t87/t87_runs.py train/exp/t87/t87_eval.py"
BUILDF="train/nb/bh_repro.py train/exp/t87/t87_runs.py train/exp/t87/t87_build.py"
EVAL_SRC="\"$U/bh-sweep1\",\"$U/bh-unet6k\",\"$U/bh-unet7\",\"$U/bh-t22b-v1\",\"$U/bh-t22b-vm\""
EVAL_DS="\"$U/bh-t50-v1members\",\"$U/bh-t58-da\""
BUILD_SRC="\"$U/bh-t62-build\",\"$U/bh-t66-build\",\"$U/bh-t52-da\""
ARG=""
case "$MODE" in
  smoke) GPU=false; FILES="$C $NETF train/exp/t46/dualnet.py train/exp/t87/check87.py $EVALF $BUILDF"
         SRC="[$EVAL_SRC,$BUILD_SRC]"; DS="[$EVAL_DS]"; SLUG=bh-t87-smoke ;;
  gpu)   GPU=true; FILES="$C $NETF"; SRC="[\"$U/bh-t52-da\"]"; DS="[]"; SLUG=bh-t87 ;;
  eval)  GPU=false; FILES="$C $EVALF"; SRC="[$EVAL_SRC,\"$U/bh-t87\"]"; DS="[$EVAL_DS]"; SLUG=bh-t87-eval ;;
  build) GPU=false; FILES="$C $BUILDF"; SRC="[$BUILD_SRC,\"$U/bh-t87\"]"; DS="[]"; SLUG=bh-t87-build
         [ "${UV:-}" = ft ] || [ "${UV:-}" = base ] || { echo "build needs UV=ft|base (bh-t87-eval build_uv)" >&2; exit 2; }
         ARG="$UV" ;;
  *) echo "mode: smoke | gpu | eval | build | status <slug> | fetch <slug> [pattern]" >&2; exit 2 ;;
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
print("start", time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "UTC | cpus", os.cpu_count(), "| mode", MODE, flush=True)
sys.path.insert(0, f"{{W}}/train/exp/t87")
from t87_runs import DA_FLAGS, FT_FLAGS, SEEDS, FOLDS, T52_PT_SHA, run_name, ft_arg

def step(tag, cmd, env_extra, cwd=W):
    env = dict(os.environ, **env_extra)
    print("### STEP", tag, " ".join(cmd[1:]), flush=True)
    t = time.time()
    with open(f"{{O}}/{{tag}}.log", "w") as lf:
        p = subprocess.run(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    print(open(f"{{O}}/{{tag}}.log").read()[-8000:], flush=True)
    print("### STEP EXIT", tag, p.returncode, f"{{(time.time() - t) / 60:.1f}} min", flush=True)
    return p.returncode

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

BLAS1 = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
'''
body = '''
if MODE == "smoke":
    rc = {}
    rc["check87"] = step("check87", [sys.executable, "train/exp/t87/check87.py", "--work", "/kaggle/working/c87",
                                     "--json", f"{O}/check87.json"], {})
    subprocess.run("rm -rf /kaggle/working/c87", shell=True)
    rc["eval_selftest"] = step("t87_eval_selftest", [sys.executable, "train/exp/t87/t87_eval.py", "--out", O,
                                                     "--self-test"], BLAS1)
    subprocess.run("rm -rf /kaggle/working/t87tmp", shell=True)
    rc["build_selftest"] = step("t87_build_selftest", [sys.executable, "train/exp/t87/t87_build.py", "--out",
                                                       f"{O}/b", "--uv", "base", "--self-test"], {})
    subprocess.run(f"rm -f {O}/b/*.zip", shell=True)
    print("ALL", rc, f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
    sys.exit(max(rc.values()))
if MODE == "eval":
    r = step("t87_eval", [sys.executable, "train/exp/t87/t87_eval.py", "--out", O], BLAS1)
    subprocess.run("rm -rf /kaggle/working/t87tmp", shell=True)
    sys.exit(r)
if MODE == "build":
    sys.exit(step("t87_build", [sys.executable, "train/exp/t87/t87_build.py", "--out", O, "--uv", ARG], {}))

import numpy as np
import torch
subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
ngpu = torch.cuda.device_count()
assert ngpu >= 1, "no GPU"
PT = {}
for s in SEEDS:
    hits = [h for h in sorted(glob.glob(f"/kaggle/input/**/T52Da_full_s{s}.pt", recursive=True)) if sha256(h) == T52_PT_SHA[s]]
    assert hits, f"T52Da_full_s{s}.pt with the manifest sha256 not found"
    PT[s] = hits[0]
print("init weights", PT, flush=True)
q = queue.Queue()
for j in [("full", s) for s in SEEDS] + [(f, s) for f in FOLDS for s in SEEDS]:
    q.put(j)
rc = {}
def worker(w):
    while True:
        try:
            split, s = q.get_nowait()
        except queue.Empty:
            return
        name = run_name(split, s)
        cmd = [sys.executable, "train/exp/t87/dualnet87.py", "--name", name, "--split", split, "--seed", str(s),
               "--out", O] + DA_FLAGS + ["--ft", ft_arg(split)] + FT_FLAGS
        cmd += ["--init", PT[s]] if split == "full" else ["--light"]
        env = dict(os.environ, OMP_NUM_THREADS="2", CUDA_VISIBLE_DEVICES=str(w % ngpu))
        t = time.time()
        print("### RUN", f"w{w}", " ".join(cmd[1:]), flush=True)
        with open(f"{O}/{name}.log", "w") as lf:
            p = subprocess.run(cmd, cwd=W, env=env, stdout=lf, stderr=subprocess.STDOUT)
        rc[name] = [p.returncode, round((time.time() - t) / 60, 1)]
        tail = [l for l in open(f"{O}/{name}.log") if l.startswith(("params", "INIT", "RESULT", "FTRESULT", "Traceback"))
                or "Error" in l]
        print("### DONE", name, "exit", p.returncode, f"{(time.time() - t) / 60:.1f} min", "".join(tail)[-3000:], flush=True)
ts = [threading.Thread(target=worker, args=(w,)) for w in range(2 * ngpu)]
[t.start() for t in ts]; [t.join() for t in ts]
init_check = {}
for s in SEEDS:                                # the loaded weights must reproduce bh-t52-da's test predictions
    try:
        ref = np.load(glob.glob(f"/kaggle/input/**/T52Da_full_s{s}_test_scored.npy", recursive=True)[0]).astype(np.float32)
        new = np.load(f"{O}/{run_name('full', s)}_test_scored.npy").astype(np.float32)
        ft = np.load(f"{O}/{run_name('full', s)}_ft_test_scored.npy").astype(np.float32)
        init_check[f"s{s}"] = {"max_abs_base_vs_t52": np.abs(new - ref).max((0, 1, 2)).tolist(),
                               "mean_abs_base_vs_t52": np.abs(new - ref).mean((0, 1, 2)).tolist(),
                               "mean_abs_ft_vs_t52": np.abs(ft - ref).mean((0, 1, 2)).tolist(),
                               "mean_ft_minus_t52": (ft - ref).mean((0, 1, 2)).tolist()}
    except Exception as e:
        init_check[f"s{s}"] = {"error": repr(e)}
print("INITCHECK", json.dumps(init_check), flush=True)
json.dump({"rc": rc, "init_check": init_check, "wall_min": round((time.time() - T0) / 60, 1), "ngpu": ngpu},
          open(f"{O}/t87_gpu_rc.json", "w"), indent=1)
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
