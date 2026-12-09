#!/usr/bin/env bash
# T31: build the out-of-fold 24-hour zoo8 base of one context on a PRIVATE Kaggle CPU kernel (no GPU, no internet),
# modelled on train/exp/t22b/kaggle_t22b.sh.  The kernel rebuilds the T23 out-of-fold FBn3 file of the context
# (train/exp/t23/ridge_oof.py, lambdas from the T13 FBn3 json; kept in /tmp), then runs train/exp/t31/zoo_oof.py with
# 4 worker processes (1 BLAS thread each).  Output: /kaggle/working/out/zoo8oof_<ctx>.{npz,json}.
#   bash train/exp/t31/kaggle_t31.sh push V1      # push the kernel bh-t31-zoo-v1
#   bash train/exp/t31/kaggle_t31.sh wait V1      # wait, then copy ONLY the json + log into train/exp/out/t31/
# The ~70 MB npz stays on Kaggle: the Colab VM downloads it directly (train/exp/t31/colab_t31.sh).
set -euo pipefail
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
MODE="$1"; CTX="$2"
TAG=$(echo "$CTX" | tr 'A-Z' 'a-z')
USER_K=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')
SLUG="bh-t31-zoo-${TAG}${SLUG_SUFFIX:-}"
K="$USER_K/$SLUG"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

if [ "$MODE" = push ]; then
python - "$CTX" "$TAG" "$work/runner.py" <<'EOF'
import base64, sys
ctx, tag, out = sys.argv[1:]
enc = lambda p: base64.b64encode(open(p, "rb").read()).decode()
files = {"train/common.py": "train/common.py", "train/exp/t23/ridge_oof.py": "train/exp/t23/ridge_oof.py",
         "train/exp/t29/zoo.py": "train/exp/t29/zoo.py", "train/exp/t31/zoo_oof.py": "train/exp/t31/zoo_oof.py",
         f"fam2/FBn3_{tag}.json": f"train/exp/out/fam2/FBn3_{tag}.json"}
blob = {k: enc(v) for k, v in files.items()}
open(out, "w").write(f'''import base64, os, subprocess, sys, shutil
W = "/kaggle/working/bh"
for k, v in {blob!r}.items():
    os.makedirs(os.path.dirname(f"{{W}}/{{k}}"), exist_ok=True)
    open(f"{{W}}/{{k}}", "wb").write(base64.b64decode(v))
print("cpus", os.cpu_count(), flush=True)
os.makedirs("/kaggle/working/out", exist_ok=True); os.makedirs("/tmp/t23", exist_ok=True)
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
def run(cmd):
    print("### RUN", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=W, env=env)
    print("### EXIT", p.returncode, flush=True)
    if p.returncode: sys.exit(p.returncode)
run([sys.executable, "train/exp/t23/ridge_oof.py", "--contexts", "{ctx}", "--fam2", f"{{W}}/fam2", "--out", "/tmp/t23"])
shutil.copy("/tmp/t23/ridge_oof_{tag}.json", "/kaggle/working/out/ridge_oof_{tag}_kaggle.json")
run([sys.executable, "train/exp/t31/zoo_oof.py", "--ctx", "{ctx}", "--fbn3oof", "/tmp/t23/FBn3oof_{tag}.npz",
     "--out", "/kaggle/working/out", "--tmp", "/tmp/t31_zoo_tmp", "--workers", "4"])
os.remove("/tmp/t23/FBn3oof_{tag}.npz")
''')
EOF
cat > "$work/kernel-metadata.json" <<EOF
{"id": "$K", "title": "$SLUG", "code_file": "runner.py", "language": "python",
 "kernel_type": "script", "is_private": "true", "enable_gpu": "false", "enable_internet": "false",
 "competition_sources": ["hackathon-ia-pucp-2026"], "dataset_sources": [], "kernel_sources": []}
EOF
kaggle kernels push -p "$work"
echo "pushed $K $(date -u +%H:%M)"
exit 0
fi

[ "$MODE" = wait ] || { echo "mode must be push or wait" >&2; exit 2; }
while :; do
  st=$(kaggle kernels status "$K" 2>&1 | tail -1 || true)
  case "$st" in
    *COMPLETE*) break ;;
    *ERROR*|*CANCEL*) echo "$(date -u +%H:%M) $st"; break ;;
  esac
  sleep 60
done
echo "$(date -u +%H:%M) $st"
for i in 1 2 3 4 5; do kaggle kernels output "$K" -p "$work" --file-pattern '.*\.(json|log)$' >/dev/null 2>&1 && break; sleep 30; done
mkdir -p train/exp/out/t31
cp -rn "$work/out/." train/exp/out/t31/ 2>/dev/null || true      # -n: never overwrite an existing file
cp -n "$work"/*.log "train/exp/out/t31/$SLUG.log" 2>/dev/null || true
grep -hE "### |DONE|Traceback|Error|cpus" "$work"/*.log 2>/dev/null | cut -c1-600 | tail -20
case "$st" in *COMPLETE*) exit 0 ;; *) exit 1 ;; esac
