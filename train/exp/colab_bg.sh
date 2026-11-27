#!/usr/bin/env bash
# Start a sweep on a Colab T4 in the background (data downloaded on the VM from Kaggle), then poll with short execs.
# Usage: bash train/exp/colab_bg.sh train/exp/sweeps/sweep1.txt      (SCRIPT defaults to train/exp/unet.py)
# Opt-in env (T14): COLAB_AUTH=oauth2 (default adc); OUTDIR=out/t14 (default out, relative to train/exp; passed as --out).
set -uo pipefail
cd "$(dirname "$0")/../.." && source .venv/bin/activate
SWEEP="$1"; S="${SESSION:-bh}"; SCRIPT="${SCRIPT:-train/exp/unet.py}"; A=(--auth "${COLAB_AUTH:-adc}"); OUTDIR="${OUTDIR:-out}"
X() { timeout "${2:-300}" colab "${A[@]}" exec -s "$S" <<<"$1"; }

colab "${A[@]}" sessions 2>/dev/null | grep -q "^\[$S\]" || colab "${A[@]}" new -s "$S" --gpu T4 || exit 1
X 'import os; [os.makedirs(p, exist_ok=True) for p in ("/content/bh/data", "/content/bh/train/exp/sweeps", "/root/.kaggle")]' 60
X 'import os; os.makedirs("/content/bh/train/exp/pseudo", exist_ok=True)' 60
for f in train/common.py "$SCRIPT" "$SWEEP" ${EXTRA:-}; do timeout 120 colab "${A[@]}" upload -s "$S" "$f" "/content/bh/$f" || exit 1; done
# Kaggle token (the user's own) only to download the competition data on the user's own VM; deleted right after.
timeout 60 colab "${A[@]}" upload -s "$S" "$HOME/.kaggle/access_token" /root/.kaggle/access_token || exit 1
X '
import os, subprocess
if not os.path.exists("/content/bh/data/train.npz"):
    subprocess.run("pip install -q kaggle && cd /content/bh/data && kaggle competitions download -c hackathon-ia-pucp-2026 && unzip -oq hackathon-ia-pucp-2026.zip && rm hackathon-ia-pucp-2026.zip", shell=True)
os.remove("/root/.kaggle/access_token")
print(sorted(os.listdir("/content/bh/data")))' 900
X "
import subprocess, shlex
runs = [l.strip() for l in open('/content/bh/$SWEEP') if l.strip() and not l.lstrip().startswith('#')]
cmd = ' ; '.join(f'echo \"### RUN {r}\"; python $SCRIPT {r} --out $OUTDIR; echo \"### EXIT \$?\"' for r in runs)
cmd += ' ; tar czf /content/${S}_out.tgz out; echo ALLDONE'
subprocess.Popen(['bash', '-c', f'cd /content/bh && ({cmd}) > /content/sweep.log 2>&1'], start_new_session=True)
print('started', len(runs), 'runs')" 60

while :; do
  sleep 120
  out=$(X 'print(open("/content/sweep.log").read()[-3000:])' 90) || { echo "poll failed (network?)"; continue; }
  echo "$out" | grep -E "### |RESULT|Error|Traceback|ALLDONE" | tail -4
  echo "$out" | grep -q ALLDONE && break
done
X 'print(open("/content/sweep.log").read())' 120 | grep -E "### |RESULT|Error|Traceback" > "/tmp/${S}_sweep.log"
mkdir -p train/exp/out
timeout 600 colab "${A[@]}" download -s "$S" "/content/${S}_out.tgz" "/tmp/${S}_out.tgz" && tar xzf "/tmp/${S}_out.tgz" -C train/exp; rm -f "/tmp/${S}_out.tgz"
cat "/tmp/${S}_sweep.log"
[ "${KEEP:-0}" = 1 ] || colab "${A[@]}" stop -s "$S"
