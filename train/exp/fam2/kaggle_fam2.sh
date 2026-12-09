#!/usr/bin/env bash
# T13: run a family-A sweep on one private Kaggle GPU kernel and pull its outputs into train/exp/out/fam2/
# without overwriting anything.  Modelled on train/exp/kaggle_run.sh + kaggle_wait.sh.
# Usage: bash train/exp/fam2/kaggle_fam2.sh train/exp/fam2/sweeps/fa1.txt
set -euo pipefail
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
SWEEP="$1"; SCRIPT="train/exp/fam2/fam_a.py"
USER_K=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')
SLUG="bh-t13-$(basename "$SWEEP" .txt | tr '_' '-')"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

python - "$SWEEP" "$SCRIPT" "$work/runner.py" <<'EOF'
import base64, sys
sweep, script, out = sys.argv[1:]
runs = [l.strip() for l in open(sweep) if l.strip() and not l.lstrip().startswith("#")]
enc = lambda p: base64.b64encode(open(p, "rb").read()).decode()
open(out, "w").write(f'''import base64, os, shlex, subprocess, sys, threading
os.makedirs("/kaggle/working/bh/train/exp/fam2", exist_ok=True)
open("/kaggle/working/bh/train/common.py", "wb").write(base64.b64decode("{enc("train/common.py")}"))
open("/kaggle/working/bh/{script}", "wb").write(base64.b64decode("{enc(script)}"))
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
        print("\\n".join(l for l in (p.stdout + p.stderr).splitlines() if '"val"' in l or "RESULT" in l or "Error" in l or "Traceback" in l), flush=True)
        print("### EXIT", p.returncode, flush=True)
ts = [threading.Thread(target=run_queue, args=(g, q)) for g, q in enumerate(queues)]
[t.start() for t in ts]; [t.join() for t in ts]
''')
EOF

cat > "$work/kernel-metadata.json" <<EOF
{"id": "$USER_K/$SLUG", "title": "$SLUG", "code_file": "runner.py", "language": "python",
 "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_internet": "false",
 "competition_sources": ["hackathon-ia-pucp-2026"], "dataset_sources": [], "kernel_sources": []}
EOF
kaggle kernels push -p "$work"
echo "pushed $USER_K/$SLUG $(date -u +%H:%M)"
sleep 60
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
mkdir -p train/exp/out/fam2
cp -rn "$work/out/." train/exp/out/fam2/ 2>/dev/null || true      # -n: never overwrite an existing file
cp -n "$work"/*.log "train/exp/out/fam2/$SLUG.log" 2>/dev/null || true
grep -hE "### |RESULT|Traceback|Error" "$work"/*.log 2>/dev/null | tail -40
case "$st" in *COMPLETE*) exit 0 ;; *) exit 1 ;; esac
