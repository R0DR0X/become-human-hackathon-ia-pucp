#!/usr/bin/env bash
# T76: V1-led constrained re-weighting of all families (S37), all on PRIVATE Kaggle CPU kernels (S25).
# This PC only pushes kernels and fetches small result files and zips.  Nothing is ever submitted or made public.
#   bash train/exp/t76/kaggle_t76.sh eval        # CPU bh-t76-eval: C20d analog, LOBO / nested LOBO, W*, VM veto
#   bash train/exp/t76/kaggle_t76.sh build       # CPU bh-t76-build: C19/C20d/C20dm rebuild checks, C24, C24m
#   bash train/exp/t76/kaggle_t76.sh status <slug>
#   bash train/exp/t76/kaggle_t76.sh fetch <slug> [pattern]     # into train/exp/t76/out/<slug>/ (default json/log/txt)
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
  K="$U/$2"; PAT="${3:-.*(\.json|\.log|\.txt)$}"; DEST="train/exp/t76/out/$2"
  mkdir -p "$DEST"
  work=$(mktemp -d); trap 'rm -rf "$work"' EXIT          # /tmp is RAM-backed: removed on exit
  for i in 1 2 3 4; do
    timeout 500 kaggle kernels output "$K" -p "$work" --file-pattern "$PAT" > "$work/.fetch.err" 2>&1 && break
    tail -2 "$work/.fetch.err" >&2; sleep 20
  done
  rm -rf "$work/bh" "$work/.fetch.err"                     # the shipped code copy is not needed
  cp -r "$work/." "$DEST/"
  find "$DEST" -type f | head -60
  exit 0
fi

C="train/common.py"
EVALF="train/exp/t29/zoo.py train/exp/t25/h00.py train/exp/t25/fitter.py train/exp/t50/t50_lib.py
       train/exp/t50/inputs_sha256.json train/exp/t58/t54_lib.py train/exp/t58/t58_lib.py train/exp/t58/da_sha256.json
       train/exp/t66/t66_lib.py train/exp/t76/t76_lib.py train/exp/t76/t76_eval.py train/exp/t76/t76_inputs_sha256.json"
BUILDF="train/nb/bh_repro.py train/exp/t76/t76_lib.py train/exp/t76/t76_build.py train/exp/t76/t76_inputs_sha256.json"
EVAL_SRC="\"$U/bh-sweep1\",\"$U/bh-unet6k\",\"$U/bh-unet7\",\"$U/bh-t22b-v1\",\"$U/bh-t22b-vm\",\"$U/bh-t71-d\""
EVAL_DS="\"$U/bh-t50-v1members\",\"$U/bh-t58-da\",\"$U/bh-t71-dval\""
BUILD_SRC="\"$U/bh-t62-build\",\"$U/bh-t52-da\",\"$U/bh-t66-build\",\"$U/bh-t71-d\",\"$U/bh-t76-eval\""
case "$MODE" in
  eval)  FILES="$C $EVALF"; SRC="[$EVAL_SRC]"; DS="[$EVAL_DS]"; SLUG=bh-t76-eval ;;
  build) FILES="$C $BUILDF"; SRC="[$BUILD_SRC]"; DS="[]"; SLUG=bh-t76-build ;;
  *) echo "mode: eval | build | status <slug> | fetch <slug> [pattern]" >&2; exit 2 ;;
esac
K="$U/$SLUG"
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
sha256sum $FILES | cut -c1-16,65-

python - "$MODE" "$work/runner.py" $FILES <<'PY'
import base64, hashlib, sys
mode, out, *files = sys.argv[1:]
blob = {f: base64.b64encode(open(f, "rb").read()).decode() for f in files}
sha = {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}
head = f'''import base64, hashlib, json, os, subprocess, sys, time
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

def step(tag, cmd, env_extra):
    env = dict(os.environ, **env_extra)
    print("### STEP", tag, " ".join(cmd[1:]), flush=True)
    t = time.time()
    with open(f"{{O}}/{{tag}}.log", "w") as lf:
        p = subprocess.run(cmd, cwd=W, env=env, stdout=lf, stderr=subprocess.STDOUT)
    print(open(f"{{O}}/{{tag}}.log").read()[-8000:], flush=True)
    print("### STEP EXIT", tag, p.returncode, f"{{(time.time() - t) / 60:.1f}} min", flush=True)
    return p.returncode

BLAS1 = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
'''
body = '''
if MODE == "eval":
    r = step("t76_eval", [sys.executable, "train/exp/t76/t76_eval.py", "--out", O], BLAS1)
    subprocess.run("rm -rf /kaggle/working/t76tmp", shell=True)
    print("ALL", r, f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
    sys.exit(r)
if MODE == "build":
    r = step("t76_build", [sys.executable, "train/exp/t76/t76_build.py", "--out", O], {})
    print("ALL", r, f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
    sys.exit(r)
'''
open(out, "w").write(head + body)
PY

cat > "$work/kernel-metadata.json" <<EOF
{"id": "$K", "title": "$SLUG", "code_file": "runner.py", "language": "python",
 "kernel_type": "script", "is_private": "true", "enable_gpu": "false", "enable_internet": "false",
 "competition_sources": ["hackathon-ia-pucp-2026"], "dataset_sources": $DS, "kernel_sources": $SRC}
EOF
python -c "import ast; ast.parse(open('$work/runner.py').read()); print('runner.py parses')"
python -c "import json; json.load(open('$work/kernel-metadata.json')); print('metadata parses')"
if [ "${DRY:-0}" = 1 ]; then
  sed -n '/^MODE = /,$p' "$work/runner.py" | head -12; cat "$work/kernel-metadata.json"; exit 0
fi
ok=0
for i in 1 2 3; do
  timeout 580 kaggle kernels push -p "$work" 2>&1 | tee "$work/.push.out" || true
  grep -q "successfully pushed" "$work/.push.out" && { ok=1; break; }
  echo "push retry $i"; sleep 60
done
[ "$ok" = 1 ] || { echo "push FAILED $K $(date -u +%H:%M)" >&2; exit 3; }
echo "pushed $K $(date -u +%H:%M)"
