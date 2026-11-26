#!/usr/bin/env bash
# Run a sweep on a Kaggle GPU kernel (second machine) and pull results into train/exp/out/.
# Usage: SCRIPT=train/exp/tabular.py bash train/exp/kaggle_run.sh train/exp/sweeps/tabular1.txt
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
SWEEP="$1"; SCRIPT="${SCRIPT:-train/exp/unet.py}"
USER_K=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')
SLUG="bh-$(basename "$SWEEP" .txt | tr '_' '-')"
work=$(mktemp -d)

python - "$SWEEP" "$SCRIPT" "$work/runner.py" <<'EOF'
import base64, sys
sweep, script, out = sys.argv[1:]
runs = [l.strip() for l in open(sweep) if l.strip() and not l.lstrip().startswith("#")]
enc = lambda p: base64.b64encode(open(p, "rb").read()).decode()
open(out, "w").write(f'''import base64, os, shlex, subprocess, sys
os.makedirs("/kaggle/working/bh/train/exp", exist_ok=True)
open("/kaggle/working/bh/train/common.py", "wb").write(base64.b64decode("{enc("train/common.py")}"))
open("/kaggle/working/bh/{script}", "wb").write(base64.b64decode("{enc(script)}"))
if "tabular" in "{script}":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabpfn", "lightgbm"])
for r in {runs!r}:
    print("### RUN", r, flush=True)
    p = subprocess.run([sys.executable, "{script}", "--out", "/kaggle/working/out"] + shlex.split(r),
                       cwd="/kaggle/working/bh")
    print("### EXIT", p.returncode, flush=True)
''')
EOF

cat > "$work/kernel-metadata.json" <<EOF
{"id": "$USER_K/$SLUG", "title": "$SLUG", "code_file": "runner.py", "language": "python",
 "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
 "competition_sources": ["hackathon-ia-pucp-2026"], "dataset_sources": [], "kernel_sources": []}
EOF
kaggle kernels push -p "$work"
echo "pushed $USER_K/$SLUG"
sleep 30
exec bash train/exp/kaggle_wait.sh "$SLUG"
