#!/usr/bin/env bash
# T46 on a Colab T4 (adapted from train/exp/t44/colab_t44.sh).  The VM downloads the competition data from Kaggle with
# the user's token (deleted right after), then runs train/exp/t46/colab_runner.sh in one background job: every line of
# the sweep file through train/exp/t46/dualnet.py in STREAMS GPU queues.  Only out/t46 comes back (json, scored-hour
# float16 val predictions, logs) into train/exp/out/t46; the tarball goes through a Python TemporaryDirectory under
# /tmp that removes itself.
#   bash train/exp/t46/colab_t46.sh train/exp/t46/t46.txt        (env: SESSION=t46, COLAB_AUTH=oauth2, STREAMS=2,
#                                                                 KEEP=1 keeps the VM)
set -uo pipefail
cd "$(dirname "$0")/../../.." && source .venv/bin/activate
SWEEP="$1"; S="${SESSION:-t46}"; A=(--auth "${COLAB_AUTH:-oauth2}")
NS="${STREAMS:-2}"
X() { timeout "${2:-300}" colab "${A[@]}" exec -s "$S" <<<"$1"; }

colab "${A[@]}" sessions 2>/dev/null | grep -q "^\[$S\]" || colab "${A[@]}" new -s "$S" --gpu T4 || exit 1
X 'import os; [os.makedirs(p, exist_ok=True) for p in ("/content/bh/data", "/content/bh/train/exp/t46", "/content/bh/out/t46", "/root/.kaggle")]' 60
for f in train/common.py train/exp/t46/dualnet.py "$SWEEP" train/exp/t46/colab_runner.sh; do
  timeout 120 colab "${A[@]}" upload -s "$S" "$f" "/content/bh/$f" || exit 1
done
# Kaggle token (the user's own) only to download the competition data on the user's own VM; deleted right after.
timeout 60 colab "${A[@]}" upload -s "$S" "$HOME/.kaggle/access_token" /root/.kaggle/access_token || exit 1
X "
import os, subprocess
if not os.path.exists('/content/bh/data/train.npz'):
    subprocess.run('pip install -q kaggle && cd /content/bh/data && kaggle competitions download -c hackathon-ia-pucp-2026 && unzip -oq hackathon-ia-pucp-2026.zip && rm hackathon-ia-pucp-2026.zip', shell=True)
os.remove('/root/.kaggle/access_token')
print(sorted(os.listdir('/content/bh/data')))
import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, torch.__version__)" 900
X "
import subprocess
cmd = ('nvidia-smi --query-gpu=name,memory.total --format=csv; date -u; '
       'bash train/exp/t46/colab_runner.sh $SWEEP $NS; date -u; '
       'tar czf /content/${S}_out.tgz out/t46; echo ALLDONE')
subprocess.Popen(['bash', '-c', f'cd /content/bh && ({cmd}) > /content/sweep.log 2>&1'], start_new_session=True)
print('started')" 60

while :; do
  sleep 120
  out=$(X 'import subprocess; print(subprocess.run("cat /content/sweep.log; grep -h -E \"T46DONE|Traceback|Error|RESULT\" /content/stream*.log | cut -c1-200; tail -qn1 /content/stream*.log | cut -c1-120", shell=True, capture_output=True, text=True).stdout[-4000:])' 90) || { echo "poll failed (network?)"; continue; }
  echo "$(date -u +%H:%M) $(echo "$out" | grep -c '^T46DONE') runs done"
  echo "$out" | grep -E "Traceback|Error" | tail -3
  echo "$out" | tail -2
  echo "$out" | grep -q ALLDONE && break
done
mkdir -p train/exp/out/t46
python - "$S" "${A[@]}" <<'PY'
import subprocess, sys, tarfile, tempfile
S, auth = sys.argv[1], sys.argv[2:]
with tempfile.TemporaryDirectory() as td:
    tgz = f"{td}/{S}_out.tgz"
    subprocess.run(["timeout", "900", "colab", *auth, "download", "-s", S, f"/content/{S}_out.tgz", tgz], check=True)
    with tarfile.open(tgz) as tf:
        names = tf.getnames()
        assert all(n == "out/t46" or n.startswith("out/t46/") for n in names), "unexpected paths in the tarball"
        tf.extractall("train/exp")
    print("extracted", len(names), "entries into train/exp/out/t46")
PY
grep -E "### |RESULT|params" train/exp/out/t46/colab_sweep_log.txt | cut -c1-300
[ "${KEEP:-0}" = 1 ] || colab "${A[@]}" stop -s "$S"
