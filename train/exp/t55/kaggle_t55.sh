#!/usr/bin/env bash
# T55: both GPU levers on PRIVATE Kaggle kernels (S25).  This PC only pushes kernels and fetches small result files.
#   bash train/exp/t55/kaggle_t55.sh smoke          # CPU kernel bh-t55-smoke: 4 tiny runs + eval self-test + eval --smoke
#   bash train/exp/t55/kaggle_t55.sh gpu            # GPU kernel bh-t55 (T4 x2): 8 runs (spec/pf x V1/VM x seeds 0,1),
#                                                   #   2 processes per GPU, then the eval self-test and the eval
#   bash train/exp/t55/kaggle_t55.sh gpu2           # GPU kernel bh-t55b: same 8 runs with the corrected variants
#                                                   #   --spec-continue (b2) --pf-ema-fresh (a2), then the eval
#   bash train/exp/t55/kaggle_t55.sh eval           # CPU kernel bh-t55-eval: re-run the eval on bh-t55's outputs
#   bash train/exp/t55/kaggle_t55.sh status <slug>
#   bash train/exp/t55/kaggle_t55.sh fetch <slug> [pattern]   # into train/exp/t55/out/<slug>/ (default: json/log/txt)
# Needs the private dataset bh-t55-pack (train/exp/t55/upload_pack.sh).  Nothing is ever submitted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
MODE="$1"; shift || true
USER_K=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')

if [ "$MODE" = status ]; then
  kaggle kernels status "$USER_K/$1" 2>&1 | tail -1; exit 0
fi
if [ "$MODE" = fetch ]; then
  K="$USER_K/$1"; PAT="${2:-.*(\.json|\.log|\.txt)$}"; DEST="train/exp/t55/out/$1"
  mkdir -p "$DEST"
  work=$(mktemp -d); trap 'rm -rf "$work"' EXIT          # /tmp is RAM-backed: removed on exit
  for i in 1 2 3; do
    timeout 300 kaggle kernels output "$K" -p "$work" --file-pattern "$PAT" >/dev/null 2>&1 && break
    sleep 15
  done
  cp -r "$work/." "$DEST/"
  find "$DEST" -type f | head -60
  exit 0
fi

work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
FILES="train/common.py train/exp/t25/fitter.py train/exp/t55/dualnet55.py train/exp/t55/t55_eval.py"
DS="[\"$USER_K/bh-t55-pack\"]"; SRC="[]"
case "$MODE" in
  smoke) SLUG=bh-t55-smoke; GPU=false ;;
  gpu)   SLUG=bh-t55; GPU=true ;;
  gpu2)  SLUG=bh-t55b; GPU=true ;;
  eval)  SLUG=bh-t55-eval; GPU=false; SRC="[\"$USER_K/bh-t55\"]" ;;
  *) echo "mode: smoke | gpu | gpu2 | eval | status <slug> | fetch <slug> [pattern]" >&2; exit 2 ;;
esac
K="$USER_K/$SLUG"
sha256sum $FILES

python - "$MODE" "$work/runner.py" $FILES <<'EOF'
import base64, hashlib, sys
mode, out, *files = sys.argv[1:]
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
MODE = {mode!r}
print("start", time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "UTC | cpus", os.cpu_count(), "| mode", MODE, flush=True)
packs = glob.glob("/kaggle/input/**/pack_V1.npz", recursive=True)
assert packs, "bh-t55-pack not attached"
PACK = os.path.dirname(packs[0])
'''
body = '''
def ev(js, extra, outd):
    cmd = [sys.executable, "train/exp/t55/t55_eval.py", "--json", f"{O}/{js}.json", "--outd", outd, "--pack", PACK] + extra
    print("### EVAL", " ".join(cmd[1:]), flush=True)
    with open(f"{O}/{js}.log", "w") as lf:
        p = subprocess.run(cmd, cwd=W, stdout=lf, stderr=subprocess.STDOUT)
    print(open(f"{O}/{js}.log").read()[-6000:], flush=True)
    print("### EVAL EXIT", js, p.returncode, flush=True)
    return p.returncode

if MODE == "eval":
    src = glob.glob("/kaggle/input/**/T55Da_v1_s0.json", recursive=True)
    assert src, "bh-t55 outputs not attached"
    outd = os.path.dirname(src[0])
    r1 = ev("t55_eval_selftest", ["--self-test"], outd)
    r2 = ev("t55_eval", [], outd)
    sys.exit(max(r1, r2))

import torch
gpu = MODE in ("gpu", "gpu2")
VARIANT = ["--spec-continue", "--pf-ema-fresh"] if MODE == "gpu2" else []
ngpu = torch.cuda.device_count() if gpu else 0
if gpu:
    subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
    assert ngpu >= 1, "no GPU"
SEEDS = [0, 1] if gpu else [0]
JOBS = [(m, f, s) for f in ("V1", "VM") for s in SEEDS for m in ("spec", "pf")]   # V1 (longest) first
SMOKE = [] if gpu else ["--max-train", "96", "--epochs", "2", "--clone-ep", "1", "--spec-epochs", "1",
                        "--pre-epochs", "1", "--ft-epochs", "1"]
NW = 2 * ngpu if gpu else 2
q = queue.Queue()
for j in JOBS:
    q.put(j)
rc = {}
def worker(w):
    while True:
        try:
            m, f, s = q.get_nowait()
        except queue.Empty:
            return
        name = f"{m}_{f}_s{s}"
        cmd = [sys.executable, "train/exp/t55/dualnet55.py", "--mode", m, "--split", f, "--seed", str(s), "--out", O] + SMOKE + VARIANT
        env = dict(os.environ, OMP_NUM_THREADS="2")
        if gpu:
            env["CUDA_VISIBLE_DEVICES"] = str(w % ngpu)
        t = time.time()
        print("### RUN", f"w{w}", " ".join(cmd[1:]), flush=True)
        with open(f"{O}/{name}.log", "w") as lf:
            p = subprocess.run(cmd, cwd=W, env=env, stdout=lf, stderr=subprocess.STDOUT)
        rc[name] = p.returncode
        tail = [l for l in open(f"{O}/{name}.log") if l.startswith(("mode", "coarse WRF", "ORACLE", "RESULT", "Traceback"))
                or "Error" in l]
        print("### DONE", name, "exit", p.returncode, f"{(time.time() - t) / 60:.1f} min", "".join(tail)[-3000:], flush=True)
ts = [threading.Thread(target=worker, args=(w,)) for w in range(NW)]
[t.start() for t in ts]; [t.join() for t in ts]
print("RUNS", rc, f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
extra = ["--seeds", ",".join(map(str, SEEDS))] + ([] if gpu else ["--smoke"])
r1 = ev("t55_eval_selftest", ["--self-test"] + extra, O)
r2 = ev("t55_eval", extra, O)
print("ALL", rc, "eval", r1, r2, f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
sys.exit(max(list(rc.values()) + [r1, r2]))
'''
open(out, "w").write(head + body)
EOF

cat > "$work/kernel-metadata.json" <<EOF
{"id": "$K", "title": "$SLUG", "code_file": "runner.py", "language": "python",
 "kernel_type": "script", "is_private": "true", "enable_gpu": "$GPU", "enable_internet": "false",
 "competition_sources": ["hackathon-ia-pucp-2026"], "dataset_sources": $DS, "kernel_sources": $SRC}
EOF
if [ "$GPU" = true ]; then
  timeout 600 kaggle kernels push -p "$work" --accelerator NvidiaTeslaT4
else
  timeout 600 kaggle kernels push -p "$work"
fi
echo "pushed $K $(date -u +%H:%M)"
