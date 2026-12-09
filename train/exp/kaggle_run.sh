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
trap 'rm -rf "$work"' EXIT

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
import torch
ngpu = max(1, torch.cuda.device_count())
runs = {runs!r}
queues = [runs[i::ngpu] for i in range(ngpu)]           # one queue per GPU, run in parallel
def run_queue(gpu, q):
    for r in q:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        p = subprocess.run([sys.executable, "{script}", "--out", "/kaggle/working/out"] + shlex.split(r),
                           cwd="/kaggle/working/bh", env=env, capture_output=True, text=True)
        print(f"### RUN gpu{{gpu}}", r, flush=True)
        print("\\n".join(l for l in (p.stdout + p.stderr).splitlines() if "RESULT" in l or "Error" in l or "Traceback" in l), flush=True)
        print("### EXIT", p.returncode, flush=True)
import threading
ts = [threading.Thread(target=run_queue, args=(g, q)) for g, q in enumerate(queues)]
[t.start() for t in ts]; [t.join() for t in ts]
''')
EOF

cat > "$work/kernel-metadata.json" <<EOF
{"id": "$USER_K/$SLUG", "title": "$SLUG", "code_file": "runner.py", "language": "python",
 "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
 "competition_sources": ["hackathon-ia-pucp-2026"], "dataset_sources": [${DATASETS:-}], "kernel_sources": []}
EOF
kaggle kernels push -p "$work"
echo "pushed $USER_K/$SLUG"
sleep 30
exec bash train/exp/kaggle_wait.sh "$SLUG"
