#!/usr/bin/env bash
# T58: private Kaggle CPU kernels (pattern of train/exp/t54/kaggle_t54.sh and t52/kaggle_t52.sh).  All compute runs on
# Kaggle (S25); this PC only pushes kernels and fetches small files.  Nothing is ever submitted.
#   bash train/exp/t58/kaggle_t58.sh val            # bh-t58-val   : R slot vs the C18a analog (PREREG.md)
#   bash train/exp/t58/kaggle_t58.sh build          # bh-t58-build : C18a rebuild + test rollout + C18r (only if val passed)
#   bash train/exp/t58/kaggle_t58.sh status <slug>
#   bash train/exp/t58/kaggle_t58.sh fetch <slug> [pattern]   # into train/exp/t58/out/<slug>/ (default json/log/txt)
# SMOKE=3 runs val as bh-t58-val-smoke (3 GFS groups for the zoo); SMOKE=1 runs build as bh-t58-build-smoke.
set -euo pipefail
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
MODE="$1"
USER_K=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')
SUF=""; EXTRA=""
if [ -n "${SMOKE:-}" ]; then SUF="-smoke"; EXTRA="--smoke $SMOKE"; fi

if [ "$MODE" = status ]; then
  timeout 120 kaggle kernels status "$USER_K/$2" 2>&1 | tail -1; exit 0
fi
if [ "$MODE" = fetch ]; then
  K="$USER_K/$2"; PAT="${3:-.*(\.json|\.log|\.txt)$}"; DEST="train/exp/t58/out/$2"
  mkdir -p "$DEST"
  work=$(mktemp -d); trap 'rm -rf "$work"' EXIT          # /tmp is RAM-backed: removed on exit
  for i in 1 2 3; do
    timeout 500 kaggle kernels output "$K" -p "$work" --file-pattern "$PAT" >/dev/null 2>&1 && break
    sleep 20
  done
  rm -rf "$work/bh"                                       # the shipped code copy is not needed
  cp -r "$work/." "$DEST/"
  find "$DEST" -type f | head -40
  grep -hE "^\[|Traceback|Error|DONE|SUMMARY|### " "$work"/*.log 2>/dev/null | cut -c1-1200 | tail -40
  exit 0
fi

case "$MODE" in
  val)   SCRIPT=train/exp/t58/t58_val.py; GPUX=""
         FILES="train/common.py train/exp/t29/zoo.py train/exp/t25/h00.py train/exp/t25/fitter.py
                train/exp/t50/t50_lib.py train/exp/t50/inputs_sha256.json train/exp/t58/t54_lib.py
                train/exp/t58/t58_lib.py train/exp/t58/da_sha256.json $SCRIPT"
         SRC="[\"$USER_K/bh-sweep1\",\"$USER_K/bh-unet6k\",\"$USER_K/bh-unet7\",\"$USER_K/bh-t22b-v1\",\"$USER_K/bh-t22b-vm\"]"
         DS="[\"$USER_K/bh-t50-v1members\",\"$USER_K/bh-t58-da\"]"
         ENVX="" ;;
  build) SCRIPT=train/exp/t58/t58_build.py; EXTRA="${BUILD_ARGS:-} ${SMOKE:+--smoke}"
         FILES="train/common.py train/exp/unet.py train/exp/t8_eval.py train/exp/t12_pca.py train/exp/fam2/fam_b.py
                train/exp/t29/zoo.py train/exp/t25/h00.py train/exp/t41/zoo5_full.py train/exp/t22b/t22b_lgb.py
                train/exp/t23/ridge_oof.py train/nb/bh_repro.py models/manifest.json train/submission_notebook.ipynb
                train/exp/t58/t54_lib.py train/exp/t58/t58_lib.py $SCRIPT"
         SRC="[\"$USER_K/bh-t22b-full\",\"$USER_K/bh-t52-da\",\"$USER_K/bh-t52-build\",\"$USER_K/bh-t58-val\"]"
         DS="[\"$USER_K/bh-weights\"]"
         ENVX="BH_MODE=predict BH_TARGET=C17b BH_OUT=/kaggle/working/nbout BH_SMOKE=${SMOKE:+1}" ;;
  *) echo "mode: val | build | status <slug> | fetch <slug> [pattern]" >&2; exit 2 ;;
esac
SLUG="bh-t58-$MODE$SUF"
K="$USER_K/$SLUG"
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT

python - "$SCRIPT" "$EXTRA" "$ENVX" "$work/runner.py" $FILES <<'PY'
import base64, hashlib, sys
script, extra, envx, out, *files = sys.argv[1:]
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
env.update(dict(x.split("=", 1) for x in shlex.split({envx!r}) if x.split("=", 1)[1]))
build = {script!r}.endswith("t58_build.py")
if build:                       # the notebook pipeline sets its own threads; keep BLAS free as in bh-t52-build
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env.pop(k, None)
cmd = [sys.executable, os.path.join(W, {script!r}), "--out", O] + shlex.split({extra!r})
print("### RUN", " ".join(cmd), flush=True)
p = subprocess.run(cmd, cwd="/kaggle/working" if build else W, env=env)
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
