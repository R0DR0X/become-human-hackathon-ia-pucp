#!/usr/bin/env bash
# T52: full-data Da (train/exp/t46/dualnet.py --single-head --split full, seeds 0, 1, 2 = the T47 / T51 Da seeds) and
# the C18a build, all on PRIVATE Kaggle kernels (S25).  This PC only pushes kernels and fetches small files.  Nothing
# is ever submitted (S28).
#   bash train/exp/t52/kaggle_t52.sh da              # GPU kernel bh-t52-da (T4 x2): 3 seeds, 3 concurrent processes
#   bash train/exp/t52/kaggle_t52.sh ref             # private dataset bh-t52-c17bref = train/exp/out/cands/C17b.zip
#   bash train/exp/t52/kaggle_t52.sh build [--smoke] # CPU kernel bh-t52-build[-smoke]: C17b rebuild + C18a
#   bash train/exp/t52/kaggle_t52.sh status <slug>
#   bash train/exp/t52/kaggle_t52.sh fetch <slug> [pattern]   # into train/exp/t52/out/<slug>/ (default: json/log/txt)
# dualnet.py is uploaded byte for byte (sha256 printed here and in the kernel log); it is never edited.
set -euo pipefail
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
MODE="$1"; shift || true
USER_K=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')

if [ "$MODE" = status ]; then
  kaggle kernels status "$USER_K/$1" 2>&1 | tail -1; exit 0
fi
if [ "$MODE" = fetch ]; then
  K="$USER_K/$1"; PAT="${2:-.*(\.json|\.log|\.txt)$}"; DEST="train/exp/t52/out/$1"
  mkdir -p "$DEST"
  work=$(mktemp -d); trap 'rm -rf "$work"' EXIT          # /tmp is RAM-backed: removed on exit
  for i in 1 2 3 4 5; do
    timeout 600 kaggle kernels output "$K" -p "$work" --file-pattern "$PAT" >/dev/null 2>&1 && break
    sleep 20
  done
  cp -r "$work/." "$DEST/"
  find "$DEST" -type f | head -40
  exit 0
fi

work=$(mktemp -d); trap 'rm -rf "$work"' EXIT

if [ "$MODE" = ref ]; then
  # private dataset with the reference C17b submission (zip, 9 MB), for the in-kernel reproduction check
  cp train/exp/out/cands/C17b.zip "$work/C17b.zip"
  cat > "$work/dataset-metadata.json" <<EOF
{"title": "bh-t52-c17bref", "id": "$USER_K/bh-t52-c17bref", "licenses": [{"name": "unknown"}], "isPrivate": true}
EOF
  sha256sum "$work/C17b.zip"
  timeout 1800 kaggle datasets create -p "$work" --dir-mode skip
  echo "created $USER_K/bh-t52-c17bref $(date -u +%H:%M)"
  exit 0
fi

case "$MODE" in
  da)
    SLUG=bh-t52-da; GPU=true; SCRIPT=""
    FILES="train/common.py train/exp/t46/dualnet.py"
    DS="[]"; SRC="[]" ;;
  build)
    SMOKE=0; SUF=""
    if [ "${1:-}" = "--smoke" ]; then SMOKE=1; SUF="-smoke"; fi
    SLUG="bh-t52-build$SUF"; GPU=false; SCRIPT=train/exp/t52/t52_build.py
    FILES="train/common.py train/exp/unet.py train/exp/t8_eval.py train/exp/t12_pca.py train/exp/fam2/fam_b.py
           train/exp/t29/zoo.py train/exp/t25/h00.py train/exp/t41/zoo5_full.py train/exp/t22b/t22b_lgb.py
           train/exp/t23/ridge_oof.py train/nb/bh_repro.py models/manifest.json train/submission_notebook.ipynb
           $SCRIPT"
    DS="[\"$USER_K/bh-weights\",\"$USER_K/bh-t52-c17bref\"]"
    SRC="[\"$USER_K/bh-t22b-full\",\"$USER_K/bh-t52-da\"]"
    [ "$SMOKE" = 1 ] && SRC="[\"$USER_K/bh-t22b-full\"]"      # smoke: code path only, DA := ENS
    ;;
  *) echo "mode: da | ref | build [--smoke] | status <slug> | fetch <slug> [pattern]" >&2; exit 2 ;;
esac
K="$USER_K/$SLUG"
sha256sum train/exp/t46/dualnet.py

python - "$MODE" "${SCRIPT:-}" "${SMOKE:-0}" "$work/runner.py" $FILES <<'EOF'
import base64, hashlib, sys
mode, script, smoke, out, *files = sys.argv[1:]
blob = {f: base64.b64encode(open(f, "rb").read()).decode() for f in files}
sha = {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}
head = f'''import base64, hashlib, os, subprocess, sys, threading, time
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
print("start", time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "UTC | cpus", os.cpu_count(), flush=True)
'''
if mode == "da":
    body = '''
subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
import torch
ngpu = max(1, torch.cuda.device_count())
SEEDS = [0, 1, 2]                       # the T47 (s0, s1) and T51 (s2) Da seeds
rc = {}
def run(seed, gpu):
    name = f"T52Da_full_s{seed}"
    cmd = [sys.executable, "train/exp/t46/dualnet.py", "--name", name, "--split", "full", "--seed", str(seed),
           "--single-head", "--out", O]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    t = time.time()
    print("### RUN", f"gpu{gpu}", " ".join(cmd[1:]), flush=True)
    with open(f"{O}/{name}.log", "w") as lf:
        p = subprocess.run(cmd, cwd=W, env=env, stdout=lf, stderr=subprocess.STDOUT)
    rc[name] = p.returncode
    tail = [l for l in open(f"{O}/{name}.log") if l.startswith(("params", "RESULT", "Traceback")) or "Error" in l]
    print("### DONE", name, "exit", p.returncode, f"{(time.time() - t) / 60:.1f} min", "".join(tail)[-1500:], flush=True)
# 3 concurrent processes: seeds 0 and 2 share GPU 0 when only 2 GPUs exist
ts = [threading.Thread(target=run, args=(s, k % ngpu)) for k, s in enumerate(SEEDS)]
[t.start() for t in ts]; [t.join() for t in ts]
print("ALL", rc, f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
sys.exit(max(rc.values()))
'''
else:
    body = f'''
env = dict(os.environ, BH_MODE="predict", BH_TARGET="C17b", BH_SMOKE="{smoke}", BH_OUT="/kaggle/working/nbout")
cmd = [sys.executable, os.path.join(W, "{script}"), "--out", O] + (["--smoke"] if "{smoke}" == "1" else [])
print("### RUN", " ".join(cmd), flush=True)
p = subprocess.run(cmd, cwd="/kaggle/working", env=env)
print("### EXIT", p.returncode, f"wall {{(time.time() - T0) / 60:.1f}} min", flush=True)
sys.exit(p.returncode)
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
