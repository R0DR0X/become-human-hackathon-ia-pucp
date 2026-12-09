#!/usr/bin/env bash
# T75: private Kaggle CPU kernels (pattern of train/exp/t74/kaggle_t74.sh).  All compute on Kaggle (S25); this PC only
# pushes kernels and fetches small files.  Nothing is ever submitted or made public.
#   CTX=V1 HOURS="3 6 9 12" PART=a bash train/exp/t75/kaggle_t75.sh lgb    # bh-t75-lgb-v1a : LGBh boosters
#   bash train/exp/t75/kaggle_t75.sh lgbsmoke                              # bh-t75-lgb-smoke : V1 + VM plumbing
#   bash train/exp/t75/kaggle_t75.sh val            (SMOKE=2 for the plumbing run on bh-t75-lgb-smoke)
#   USES=ADD,REP bash train/exp/t75/kaggle_t75.sh build                    # bh-t75-build (USES=none: checks only)
#   bash train/exp/t75/kaggle_t75.sh status <slug>
#   bash train/exp/t75/kaggle_t75.sh fetch <slug> [pattern]   # into train/exp/t75/out/<slug>/ (default json/log/txt)
set -euo pipefail
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
MODE="$1"
USER_K=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')
LGB_PARTS="v1a v1b vma vmb"          # V1 / VM boosters split by hours (a: 03-12, b: 15-21)
FULL_PARTS="fulla fullb"

if [ "$MODE" = status ]; then
  for i in 1 2 3; do
    timeout 120 kaggle kernels status "$USER_K/$2" 2>&1 | tail -1 && break; sleep 10
  done; exit 0
fi
if [ "$MODE" = fetch ]; then
  K="$USER_K/$2"; PAT="${3:-.*(\.json|\.log|\.txt)$}"; DEST="train/exp/t75/out/$2"
  mkdir -p "$DEST"
  work=$(mktemp -d); trap 'rm -rf "$work"' EXIT          # /tmp is RAM-backed: removed on exit
  for i in 1 2 3; do
    timeout 500 kaggle kernels output "$K" -p "$work" --file-pattern "$PAT" > "$work/.fetch.err" 2>&1 && break
    tail -2 "$work/.fetch.err" >&2; sleep 20
  done
  rm -rf "$work/bh" "$work/.fetch.err"                     # the shipped code copy is not needed
  cp -r "$work/." "$DEST/"
  find "$DEST" -type f | head -40
  grep -hE "^\[|Traceback|Error|DONE|### |SUMMARY" "$work"/*.log 2>/dev/null | cut -c1-2500 | tail -40
  exit 0
fi

LGBF="train/common.py train/exp/t75/t75_lgb.py"
VALF="train/common.py train/exp/t29/zoo.py train/exp/t25/h00.py train/exp/t25/fitter.py
      train/exp/t50/t50_lib.py train/exp/t50/inputs_sha256.json train/exp/t58/t54_lib.py
      train/exp/t58/t58_lib.py train/exp/t58/da_sha256.json train/exp/t43/zoo43.py train/exp/t75/t75_val.py"
case "$MODE" in
  lgb)   [ -n "${CTX:-}" ] && [ -n "${HOURS:-}" ] && [ -n "${PART:-}" ] || { echo "lgb needs CTX HOURS PART" >&2; exit 2; }
         TAG=$(echo "$CTX" | tr 'A-Z' 'a-z')
         CMDS="train/exp/t75/t75_lgb.py --ctx $CTX --hours $HOURS --part $PART"
         SLUG="bh-t75-lgb-$TAG$PART"; FILES="$LGBF"; SRC="[]"; DS="[]"; BLAS1="" ;;
  lgbsmoke) CMDS="train/exp/t75/t75_lgb.py --ctx V1 --part s --smoke;;train/exp/t75/t75_lgb.py --ctx VM --part s --smoke"
         SLUG="bh-t75-lgb-smoke"; FILES="$LGBF"; SRC="[]"; DS="[]"; BLAS1="" ;;
  val)   CMDS="train/exp/t75/t75_val.py --workers 4 ${SMOKE:+--smoke $SMOKE}"
         SLUG="bh-t75-val${SMOKE:+-smoke}"; FILES="$VALF"
         if [ -n "${SMOKE:-}" ]; then LS="\"$USER_K/bh-t75-lgb-smoke\""
         else LS=$(for p in $LGB_PARTS; do printf '"%s/bh-t75-lgb-%s",' "$USER_K" "$p"; done); LS="${LS%,}"; fi
         SRC="[\"$USER_K/bh-sweep1\",\"$USER_K/bh-unet6k\",\"$USER_K/bh-unet7\",\"$USER_K/bh-t22b-v1\",\"$USER_K/bh-t22b-vm\",$LS]"
         DS="[\"$USER_K/bh-t50-v1members\",\"$USER_K/bh-t58-da\"]"
         BLAS1=1 ;;
  build) [ -n "${USES:-}" ] || { echo "build needs USES=<ADD,REP | none>" >&2; exit 2; }
         CMDS="train/exp/t75/t75_build.py --uses $USES"
         SLUG="bh-t75-build"
         FILES="train/common.py train/nb/bh_repro.py train/exp/t63/t63_build.py train/exp/t29/zoo.py
                train/exp/t58/t54_lib.py train/exp/t75/t75_build.py"
         LS=""; [ "$USES" != none ] && LS=$(for p in $FULL_PARTS; do printf ',"%s/bh-t75-lgb-%s"' "$USER_K" "$p"; done)
         SRC="[\"$USER_K/bh-t62-build\",\"$USER_K/bh-t66-build\"$LS]"
         DS="[]"; BLAS1="" ;;
  *) echo "mode: lgb | lgbsmoke | val | build | status <slug> | fetch <slug> [pattern]" >&2; exit 2 ;;
esac
K="$USER_K/$SLUG"
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT

python - "$CMDS" "$BLAS1" "$work/runner.py" $FILES <<'PY'
import base64, hashlib, sys
cmds, blas1, out, *files = sys.argv[1:]
blob = {f: base64.b64encode(open(f, "rb").read()).decode() for f in files}
sha = {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}
cmds = [c.strip() for c in cmds.split(";;") if c.strip()]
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
try:
    import lightgbm; print("lightgbm", lightgbm.__version__, flush=True)
except ImportError:
    print("lightgbm missing", flush=True)
env = dict(os.environ)
if {blas1!r}:
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
for c in {cmds!r}:
    script, *args = shlex.split(c)
    cmd = [sys.executable, os.path.join(W, script), "--out", O] + args
    print("### RUN", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=W, env=env)
    print("### EXIT", p.returncode, f"wall {{(time.time() - T0) / 60:.1f}} min", flush=True)
    if p.returncode:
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
