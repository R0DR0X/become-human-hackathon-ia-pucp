#!/usr/bin/env bash
# T22b: run the LightGBM member for one context on a private Kaggle CPU kernel and pull its outputs into
# train/exp/out/t22b/ without overwriting anything.  Modelled on train/exp/fam2/kaggle_fam2.sh.
# The kernel first rebuilds the T23 out-of-fold FBn3 ridge file of the context (train/exp/t23/ridge_oof.py, lambdas from
# the T13 FBn3 json; kept in /tmp so it is not downloaded), then runs t22b_lgb.py.
# Usage: bash train/exp/t22b/kaggle_t22b.sh V1 [extra t22b_lgb.py args...]
set -euo pipefail
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
CTX="$1"; shift; EXTRA="$*"
TAG=$(echo "$CTX" | tr 'A-Z' 'a-z')
USER_K=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')
SLUG="bh-t22b-${TAG}${SLUG_SUFFIX:-}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

python - "$CTX" "$TAG" "$EXTRA" "$work/runner.py" <<'EOF'
import base64, sys
ctx, tag, extra, out = sys.argv[1:]
enc = lambda p: base64.b64encode(open(p, "rb").read()).decode()
files = {"train/common.py": "train/common.py", "train/exp/t23/ridge_oof.py": "train/exp/t23/ridge_oof.py",
         "train/exp/t22b/t22b_lgb.py": "train/exp/t22b/t22b_lgb.py",
         f"fam2/FBn3_{tag}.json": f"train/exp/out/fam2/FBn3_{tag}.json"}
blob = {k: enc(v) for k, v in files.items()}
open(out, "w").write(f'''import base64, os, shlex, subprocess, sys, json, shutil
W = "/kaggle/working/bh"
for k, v in {blob!r}.items():
    os.makedirs(os.path.dirname(f"{{W}}/{{k}}"), exist_ok=True)
    open(f"{{W}}/{{k}}", "wb").write(base64.b64decode(v))
try:
    import lightgbm
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm"], check=True)
import lightgbm; print("lightgbm", lightgbm.__version__, "cpus", os.cpu_count(), flush=True)
os.makedirs("/kaggle/working/out", exist_ok=True); os.makedirs("/tmp/t23", exist_ok=True)
def run(cmd):
    print("### RUN", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=W)
    print("### EXIT", p.returncode, flush=True)
    if p.returncode: sys.exit(p.returncode)
run([sys.executable, "train/exp/t23/ridge_oof.py", "--contexts", "{ctx}", "--fam2", f"{{W}}/fam2", "--out", "/tmp/t23"])
shutil.copy("/tmp/t23/ridge_oof_{tag}.json", "/kaggle/working/out/ridge_oof_{tag}_kaggle.json")
run([sys.executable, "train/exp/t22b/t22b_lgb.py", "--ctx", "{ctx}", "--oof", "/tmp/t23/FBn3oof_{tag}.npz",
     "--out", "/kaggle/working/out"] + shlex.split({extra!r}))
''')
EOF

cat > "$work/kernel-metadata.json" <<EOF
{"id": "$USER_K/$SLUG", "title": "$SLUG", "code_file": "runner.py", "language": "python",
 "kernel_type": "script", "is_private": "true", "enable_gpu": "false", "enable_internet": "true",
 "competition_sources": ["hackathon-ia-pucp-2026"], "dataset_sources": [], "kernel_sources": []}
EOF
kaggle kernels push -p "$work"
echo "pushed $USER_K/$SLUG $(date -u +%H:%M)"
sleep 90
K="$USER_K/$SLUG"
while :; do
  st=$(kaggle kernels status "$K" 2>&1 | tail -1 || true)
  case "$st" in
    *COMPLETE*) break ;;
    *KernelWorkerStatus.ERROR*|*CANCEL*) echo "$(date -u +%H:%M) $st"; break ;;
  esac
  sleep 60
done
echo "$(date -u +%H:%M) $st"
for i in 1 2 3 4 5; do kaggle kernels output "$K" -p "$work" >/dev/null 2>&1 && break; sleep 30; done
mkdir -p train/exp/out/t22b
cp -rn "$work/out/." train/exp/out/t22b/ 2>/dev/null || true      # -n: never overwrite an existing file
cp -n "$work"/*.log "train/exp/out/t22b/$SLUG.log" 2>/dev/null || true
grep -hE "### |RESULT|VAL|best_iter|Traceback|Error|DONE" "$work"/*.log 2>/dev/null | tail -60
case "$st" in *COMPLETE*) exit 0 ;; *) exit 1 ;; esac
