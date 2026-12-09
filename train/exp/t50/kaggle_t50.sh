#!/usr/bin/env bash
# T50: private Kaggle CPU kernels (pattern of train/exp/t45/kaggle_t45.sh).  All compute runs on Kaggle (S25).
#   bash train/exp/t50/kaggle_t50.sh val        # bh-t50-val   : levers a, b, c + combinations on V1 / VM
#   bash train/exp/t50/kaggle_t50.sh test       # bh-t50-test  : test components (ens20, zoo5 b0..b4, RFF, ...)
#   bash train/exp/t50/kaggle_t50.sh build      # bh-t50-build : zipped candidates of the variants that passed
#   bash train/exp/t50/kaggle_t50.sh status <slug>
#   bash train/exp/t50/kaggle_t50.sh fetch <slug>   # copy json / log / zip / txt into train/exp/t50/out/<slug>/
# SMOKE=3 runs a smoke version (3 GFS groups, 1 U-Net) as <slug>-smoke.  Kernels are private, no internet, no GPU;
# nothing is submitted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
MODE="$1"
USER_K=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')
SUF=""; EXTRA=""
if [ -n "${SMOKE:-}" ]; then SUF="-smoke"; EXTRA="--smoke $SMOKE"; fi

if [ "$MODE" = status ]; then
  kaggle kernels status "$USER_K/$2" 2>&1 | tail -1; exit 0
fi
if [ "$MODE" = fetch ]; then
  K="$USER_K/$2"; DEST="train/exp/t50/out/$2"
  mkdir -p "$DEST"
  work=$(mktemp -d); trap 'rm -rf "$work"' EXIT          # /tmp is RAM-backed: removed on exit
  for i in 1 2 3 4 5; do
    kaggle kernels output "$K" -p "$work" --file-pattern '.*(\.json|\.log|\.zip|\.txt)$' >/dev/null 2>&1 && break
    sleep 20
  done
  cp -r "$work/." "$DEST/"
  ls -la "$DEST" "$DEST"/out 2>/dev/null | head -40
  grep -hE "^\[|Traceback|Error|DONE|SUMMARY" "$work"/*.log 2>/dev/null | cut -c1-600 | tail -60
  exit 0
fi

SRC="[]"; DS="[]"
FILES="train/common.py train/exp/t29/zoo.py train/exp/t25/h00.py train/exp/t25/fitter.py train/exp/t50/t50_lib.py train/exp/t50/inputs_sha256.json"
case "$MODE" in
  val)   SCRIPT=train/exp/t50/t50_val.py
         SRC="[\"$USER_K/bh-sweep1\",\"$USER_K/bh-unet6k\",\"$USER_K/bh-unet7\",\"$USER_K/bh-t22b-v1\",\"$USER_K/bh-t22b-vm\",\"$USER_K/bh-t45-pfn\",\"$USER_K/bh-t45-base-v1\",\"$USER_K/bh-t45-base-vm\"]"
         DS="[\"$USER_K/bh-t50-v1members\"]" ;;
  test)  SCRIPT=train/exp/t50/t50_test.py
         FILES="$FILES train/exp/unet.py train/nb/bh_repro.py"
         SRC="[\"$USER_K/bh-t22b-full\",\"$USER_K/bh-t45-pfn-full\",\"$USER_K/bh-t45-base-full\"]"
         DS="[\"$USER_K/bh-weights\"]" ;;
  build) SCRIPT=train/exp/t50/t50_build.py; EXTRA="${BUILD_ARGS:-}"
         SRC="[\"$USER_K/bh-t50-val$SUF\",\"$USER_K/bh-t50-test$SUF\",\"$USER_K/bh-t48-predict-cpu\"]" ;;
  *) echo "mode: val | test | build | status <slug> | fetch <slug>" >&2; exit 2 ;;
esac
FILES="$FILES $SCRIPT"
SLUG="bh-t50-$MODE$SUF"
K="$USER_K/$SLUG"
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT

python - "$SCRIPT" "$EXTRA" "$work/runner.py" $FILES <<'EOF'
import base64, sys
script, extra, out, *files = sys.argv[1:]
blob = {f: base64.b64encode(open(f, "rb").read()).decode() for f in files}
open(out, "w").write(f'''import base64, os, shlex, subprocess, sys
W = "/kaggle/working/bh"
for k, v in {blob!r}.items():
    os.makedirs(os.path.dirname(f"{{W}}/{{k}}"), exist_ok=True)
    open(f"{{W}}/{{k}}", "wb").write(base64.b64decode(v))
O = "/kaggle/working/out"
os.makedirs(O, exist_ok=True)
print("cpus", os.cpu_count(), flush=True)
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
if "t50_test" in {script!r}:
    env.pop("OMP_NUM_THREADS"); env.pop("MKL_NUM_THREADS")      # torch inference uses the 4 CPUs
cmd = [sys.executable, {script!r}, "--out", O] + shlex.split({extra!r})
print("### RUN", " ".join(cmd), flush=True)
p = subprocess.run(cmd, cwd=W, env=env)
print("### EXIT", p.returncode, flush=True)
sys.exit(p.returncode)
''')
EOF

cat > "$work/kernel-metadata.json" <<EOF
{"id": "$K", "title": "$SLUG", "code_file": "runner.py", "language": "python",
 "kernel_type": "script", "is_private": "true", "enable_gpu": "false", "enable_internet": "false",
 "competition_sources": ["hackathon-ia-pucp-2026"], "dataset_sources": $DS, "kernel_sources": $SRC}
EOF
kaggle kernels push -p "$work"
echo "pushed $K $(date -u +%H:%M)"
