#!/usr/bin/env bash
# T89: private Kaggle CPU kernels (copy of train/exp/t86/kaggle_t86.sh).  All compute on Kaggle (S25); this PC only
# pushes kernels and fetches small files and zips.  Nothing is ever submitted or made public.
#   bash train/exp/t89/kaggle_t89.sh val                    # bh-t89-val   : items (a), (b), (c) vs the C26 analog
#   SMOKE=2 bash train/exp/t89/kaggle_t89.sh val            # bh-t89-val-smoke (2 GFS groups, no reference asserts)
#   CANDS=a,c GAMMA=3 KAPPA=0.5 LIW=0.15 bash train/exp/t89/kaggle_t89.sh build   # bh-t89-build : C26 checks + C28*
#   CANDS=none bash train/exp/t89/kaggle_t89.sh build      # C26 / C26m2 rebuild checks only
#   bash train/exp/t89/kaggle_t89.sh status <slug>
#   bash train/exp/t89/kaggle_t89.sh fetch <slug> [pattern] # into train/exp/t89/out/<slug>/ (default json/log/txt)
set -euo pipefail
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
MODE="$1"
USER_K=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')

if [ "$MODE" = status ]; then
  for i in 1 2 3; do
    timeout 120 kaggle kernels status "$USER_K/$2" 2>&1 | tail -1 && break; sleep 10
  done; exit 0
fi
if [ "$MODE" = fetch ]; then
  K="$USER_K/$2"; PAT="${3:-.*(\.json|\.log|\.txt)$}"; DEST="train/exp/t89/out/$2"
  mkdir -p "$DEST"
  work=$(mktemp -d); trap 'rm -rf "$work"' EXIT          # /tmp is RAM-backed: removed on exit
  for i in 1 2 3; do
    timeout 500 kaggle kernels output "$K" -p "$work" --file-pattern "$PAT" > "$work/.fetch.err" 2>&1 && break
    tail -2 "$work/.fetch.err" >&2; sleep 20
  done
  rm -rf "$work/bh" "$work/.fetch.err"                     # the shipped code copy is not needed
  cp -r "$work/." "$DEST/"
  find "$DEST" -type f | head -40
  grep -hoE '"data":"[^"]*' "$work"/*.log 2>/dev/null | cut -c9- | grep -E "^\[|Traceback|Error|DONE|### " \
    | cut -c1-2500 | tail -40
  exit 0
fi

VALF="train/common.py train/exp/t29/zoo.py train/exp/t25/h00.py train/exp/t25/fitter.py
      train/exp/t50/t50_lib.py train/exp/t50/inputs_sha256.json train/exp/t58/t54_lib.py
      train/exp/t58/t58_lib.py train/exp/t58/da_sha256.json train/exp/t66/t66_lib.py
      train/exp/t83/t83_lib.py train/exp/t89/t89_lib.py"
case "$MODE" in
  val)   SCRIPT=train/exp/t89/t89_val.py; EXTRA="--workers 4 ${SMOKE:+--smoke $SMOKE}"
         FILES="$VALF $SCRIPT"
         SRC="[\"$USER_K/bh-sweep1\",\"$USER_K/bh-unet6k\",\"$USER_K/bh-unet7\",\"$USER_K/bh-t22b-v1\",\"$USER_K/bh-t22b-vm\"]"
         DS="[\"$USER_K/bh-t50-v1members\",\"$USER_K/bh-t58-da\"]"
         BLAS1=1 ;;
  build) [ -n "${CANDS:-}" ] || { echo "build needs CANDS=<subsets of abc from bh-t89-val build_args | none>" >&2; exit 2; }
         SCRIPT=train/exp/t89/t89_build.py
         EXTRA="--cands $CANDS ${GAMMA:+--gamma $GAMMA} ${KAPPA:+--kappa $KAPPA} ${LIW:+--li-w $LIW}"
         FILES="train/common.py train/nb/bh_repro.py train/exp/t63/t63_build.py train/exp/t29/zoo.py
                train/exp/t25/h00.py train/exp/t58/t54_lib.py train/exp/t58/t58_lib.py train/exp/t83/t83_lib.py
                train/exp/t83/t83_build.py train/exp/t66/t66_lib.py train/exp/t89/t89_lib.py $SCRIPT"
         SRC="[\"$USER_K/bh-t62-build\",\"$USER_K/bh-t66-build\"]"
         DS="[]"; BLAS1="" ;;
  *) echo "mode: val | build | status <slug> | fetch <slug> [pattern]" >&2; exit 2 ;;
esac
SLUG="bh-t89-$MODE${SMOKE:+-smoke}"
K="$USER_K/$SLUG"
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT

python - "$SCRIPT" "$EXTRA" "$BLAS1" "$work/runner.py" $FILES <<'PY'
import base64, hashlib, sys
script, extra, blas1, out, *files = sys.argv[1:]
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
env = dict(os.environ)
if {blas1!r}:
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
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
for i in 1 2 3; do
  timeout 600 kaggle kernels push -p "$work" && break
  sleep 20
done
echo "pushed $K $(date -u +%H:%M)"
