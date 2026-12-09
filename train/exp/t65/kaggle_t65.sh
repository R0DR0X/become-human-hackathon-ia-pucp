#!/usr/bin/env bash
# T65: private Kaggle CPU kernels (copy of train/exp/t62/kaggle_t62.sh).  All compute on Kaggle (S25); nothing is submitted.
# Kaggle (S25); this PC only pushes kernels and fetches small files.  Nothing is ever submitted.
#   bash train/exp/t65/kaggle_t65.sh val            # bh-t65-val   : V1/VM analog of C20r vs the C19 analog (information only)
#   bash train/exp/t65/kaggle_t65.sh build          # bh-t65-build : C19 rebuild checks + C20r and C20r+m zips
#   bash train/exp/t65/kaggle_t65.sh status <slug>
#   bash train/exp/t65/kaggle_t65.sh fetch <slug> [pattern]   # into train/exp/t65/out/<slug>/ (default json/log/txt)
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
  K="$USER_K/$2"; PAT="${3:-.*(\.json|\.log|\.txt)$}"; DEST="train/exp/t65/out/$2"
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
  val)   SCRIPT=train/exp/t65/t65_val.py; GPUX=""
         FILES="train/common.py train/exp/t29/zoo.py train/exp/t25/h00.py train/exp/t25/fitter.py
                train/exp/t50/t50_lib.py train/exp/t50/inputs_sha256.json train/exp/t58/t54_lib.py
                train/exp/t58/t58_lib.py train/exp/t58/da_sha256.json train/exp/t43/zoo43.py
                train/exp/t62/t62_val.py train/exp/t65/t65_lib.py $SCRIPT"
         SRC="[\"$USER_K/bh-sweep1\",\"$USER_K/bh-unet6k\",\"$USER_K/bh-unet7\",\"$USER_K/bh-t22b-v1\",\"$USER_K/bh-t22b-vm\"]"
         DS="[\"$USER_K/bh-t50-v1members\",\"$USER_K/bh-t58-da\"]"
         ENVX="" ;;
  build) SCRIPT=train/exp/t65/t65_build.py; EXTRA=""
         FILES="train/common.py train/nb/bh_repro.py train/exp/t63/t63_build.py train/exp/t58/t54_lib.py
                train/exp/t58/t58_lib.py train/exp/t29/zoo.py train/exp/t25/h00.py train/exp/t65/t65_lib.py $SCRIPT"
         SRC="[\"$USER_K/bh-t62-build\"]"
         DS="[]"
         ENVX="" ;;
  *) echo "mode: val | build | status <slug> | fetch <slug> [pattern]" >&2; exit 2 ;;
esac
SLUG="bh-t65-$MODE$SUF"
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
build = {script!r}.endswith("t65_build.py")
if build:                       # single process: keep BLAS threads free (eigh, ridge solves)
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env.pop(k, None)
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
