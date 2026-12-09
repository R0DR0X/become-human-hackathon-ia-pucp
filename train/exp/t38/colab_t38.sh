#!/usr/bin/env bash
# T38 on a Colab T4 (adapted from train/exp/t31/colab_t31.sh).  The VM downloads the competition data from Kaggle with
# the user's token (deleted right after), then train/exp/t38/colab_runner.sh runs every line of the sweep file with
# train/exp/t38/unet_oof.py (default unet.py, unchanged) in STREAMS parallel background queues on the one GPU.  Only
# the small outputs come back (json + scored-hour out-of-fold npz; unet.py's 24-hour float16 val files stay on the VM)
# into train/exp/out/t38.
#   bash train/exp/t38/colab_t38.sh train/exp/t38/t38.txt   (env: SESSION=t38, COLAB_AUTH=oauth2, STREAMS=2, KEEP=1)
set -uo pipefail
cd "$(dirname "$0")/../../.." && source .venv/bin/activate
SWEEP="$1"; S="${SESSION:-t38}"; A=(--auth "${COLAB_AUTH:-oauth2}"); NS="${STREAMS:-2}"
X() { timeout "${2:-300}" colab "${A[@]}" exec -s "$S" <<<"$1"; }

colab "${A[@]}" sessions 2>/dev/null | grep -q "^\[$S\]" || colab "${A[@]}" new -s "$S" --gpu T4 || exit 1
X 'import os; [os.makedirs(p, exist_ok=True) for p in ("/content/bh/data", "/content/bh/train/exp/t38", "/content/bh/out/t38", "/root/.kaggle")]' 60
for f in train/common.py train/exp/unet.py train/exp/t38/unet_oof.py train/exp/t38/colab_runner.sh "$SWEEP"; do
  timeout 120 colab "${A[@]}" upload -s "$S" "$f" "/content/bh/$f" || exit 1
done
timeout 60 colab "${A[@]}" upload -s "$S" "$HOME/.kaggle/access_token" /root/.kaggle/access_token || exit 1
X "
import os, subprocess
if not os.path.exists('/content/bh/data/train.npz'):
    subprocess.run('pip install -q kaggle && cd /content/bh/data && kaggle competitions download -c hackathon-ia-pucp-2026 && unzip -oq hackathon-ia-pucp-2026.zip && rm hackathon-ia-pucp-2026.zip', shell=True)
os.remove('/root/.kaggle/access_token')
print(sorted(os.listdir('/content/bh/data')))
import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)" 900
X "
import subprocess
subprocess.Popen(['bash', '-c', 'cd /content/bh && bash train/exp/t38/colab_runner.sh $SWEEP $NS $S > /content/sweep.log 2>&1'], start_new_session=True)
print('started')" 60

while :; do
  sleep 120
  out=$(X 'import subprocess; print(subprocess.run("cat /content/sweep.log; grep -h -E \"T38DONE|Traceback|Error\" /content/stream*.log | cut -c1-120", shell=True, capture_output=True, text=True).stdout[-4000:])' 90) || { echo "poll failed (network?)"; continue; }
  echo "$(date -u +%H:%M) $(echo "$out" | grep -c T38DONE) runs done"; echo "$out" | grep -E "Traceback|Error" | tail -3
  echo "$out" | grep -q ALLDONE && break
done
mkdir -p train/exp/out/t38
TMPD=$(mktemp -d)
timeout 900 colab "${A[@]}" download -s "$S" "/content/${S}_out.tgz" "$TMPD/${S}_out.tgz" && tar xzf "$TMPD/${S}_out.tgz" -C train/exp && echo "downloaded into train/exp/out/t38 (tgz left in $TMPD)"
grep -E "### |RESULT|T38 ctx" train/exp/out/t38/colab_sweep_log.txt | cut -c1-300
[ "${KEEP:-0}" = 1 ] || colab "${A[@]}" stop -s "$S"
