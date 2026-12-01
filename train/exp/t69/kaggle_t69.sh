#!/usr/bin/env bash
# T69: private Kaggle CPU kernels (copy of train/exp/t62/kaggle_t62.sh, val mode).  All compute on Kaggle (S25);
# this PC only pushes kernels and fetches small files.  Nothing is ever submitted.
#   bash train/exp/t69/kaggle_t69.sh prep           # bh-t69-prep : C19 analog rebuild (t62_val inputs) + EOF bases + sim
#   bash train/exp/t69/kaggle_t69.sh sim            # bh-t69-sim  : sim only, from the bh-t69-prep output
#   bash train/exp/t69/kaggle_t69.sh fp             # bh-t69-fp   : split-type fingerprint from the collinear submitted triples
#   bash train/exp/t69/kaggle_t69.sh status <slug>
#   bash train/exp/t69/kaggle_t69.sh fetch <slug> [pattern]   # into train/exp/t69/out/<slug>/ (default json/log/txt/md)
set -euo pipefail
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
MODE="$1"
USER_K=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')

if [ "$MODE" = status ]; then
  timeout 120 kaggle kernels status "$USER_K/$2" 2>&1 | tail -1; exit 0
fi
if [ "$MODE" = fetch ]; then
  K="$USER_K/$2"; PAT="${3:-.*(\.json|\.log|\.txt|\.md)$}"; DEST="train/exp/t69/out/$2"
  mkdir -p "$DEST"
  work=$(mktemp -d); trap 'rm -rf "$work"' EXIT          # /tmp is RAM-backed: removed on exit
  for i in 1 2 3; do
    timeout 500 kaggle kernels output "$K" -p "$work" --file-pattern "$PAT" >/dev/null 2>&1 && break
    sleep 20
  done
  rm -rf "$work/bh"                                       # the shipped code copy is not needed
  cp -r "$work/." "$DEST/"
  find "$DEST" -type f | head -40
  grep -hE "^\[|Traceback|Error|DONE|### " "$work"/*.log 2>/dev/null | cut -c1-600 | tail -60
  exit 0
fi

FILES="train/common.py train/exp/t29/zoo.py train/exp/t25/h00.py train/exp/t25/fitter.py
       train/exp/t50/t50_lib.py train/exp/t50/inputs_sha256.json train/exp/t58/t54_lib.py
       train/exp/t58/t58_lib.py train/exp/t58/da_sha256.json train/exp/t43/zoo43.py train/exp/t62/t62_val.py
       train/exp/t69/t69_sim.py train/exp/t69/t69_simlib.py train/exp/t69/t69_fp.py"
SCRIPT=train/exp/t69/t69_sim.py
case "$MODE" in
  fp)   SCRIPT=train/exp/t69/t69_fp.py; EXTRA=""
        SRC="[\"$USER_K/bh-t60-build\"]"
        DS="[\"$USER_K/bh-t59-ref\",\"$USER_K/bh-t69-c11\"]" ;;
  prep) EXTRA="--stage prep --workers 4"
        SRC="[\"$USER_K/bh-sweep1\",\"$USER_K/bh-unet6k\",\"$USER_K/bh-unet7\",\"$USER_K/bh-t22b-v1\",\"$USER_K/bh-t22b-vm\"]"
        DS="[\"$USER_K/bh-t50-v1members\",\"$USER_K/bh-t58-da\"]" ;;
  sim)  EXTRA="--stage sim"
        SRC="[\"$USER_K/bh-t69-prep\"]"
        DS="[]" ;;
  *) echo "mode: prep | sim | status <slug> | fetch <slug> [pattern]" >&2; exit 2 ;;
esac
SLUG="bh-t69-$MODE"
K="$USER_K/$SLUG"
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT

python - "$SCRIPT" "$EXTRA" "$work/runner.py" $FILES <<'PY'
import base64, hashlib, sys
script, extra, out, *files = sys.argv[1:]
blob = {f: base64.b64encode(open(f, "rb").read()).decode() for f in files}
sha = {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}
open(out, "w").write(f'''import base64, hashlib, os, shlex, subprocess, sys, time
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
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
cmd = [sys.executable, os.path.join(W, {script!r}), "--out", O] + shlex.split({extra!r})
print("### RUN", " ".join(cmd), flush=True)
p = subprocess.run(cmd, cwd=W, env=env)
print("### EXIT", p.returncode, f"wall {{(time.time() - T0) / 60:.1f}} min", flush=True)
sys.exit(p.returncode)
''')
PY

cat > "$work/kernel-metadata.json" <<J
{"id": "$K", "title": "$SLUG", "code_file": "runner.py", "language": "python",
 "kernel_type": "script", "is_private": "true", "enable_gpu": "false", "enable_internet": "false",
 "competition_sources": ["hackathon-ia-pucp-2026"], "dataset_sources": $DS, "kernel_sources": $SRC}
J
timeout 600 kaggle kernels push -p "$work"
echo "pushed $K $(date -u +%H:%M)"
