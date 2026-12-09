#!/usr/bin/env bash
# T31 on a Colab T4 (adapted from train/exp/t23/colab_t23.sh).  The VM downloads the competition data AND the
# out-of-fold 24-hour zoo8 bases (outputs of the private Kaggle CPU kernels bh-t31-zoo-{v1,vm}, train/exp/t31/kaggle_t31.sh)
# straight from Kaggle with the user's token (this PC's upload is too slow for 2 x 70 MB), then every run of the
# sweep file trains in the background.  In parallel, train/exp/t31/proof_default.sh checks on the VM's CPU that the
# default unet.py path is unchanged against the HEAD copy in $OLD (OLD/exp/unet.py + OLD/common.py).
# Only out/t31 (json + val predictions + proof) comes back, into train/exp/out/t31.
#   OLD=/tmp/t31old.X bash train/exp/t31/colab_t31.sh train/exp/t31/t31.txt   (env: SESSION=t31, COLAB_AUTH=oauth2, KEEP=1)
set -uo pipefail
cd "$(dirname "$0")/../../.." && source .venv/bin/activate
SWEEP="$1"; OLD="${OLD:?set OLD to the dir with the HEAD copy}"; S="${SESSION:-t31}"; A=(--auth "${COLAB_AUTH:-oauth2}")
KU=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')
X() { timeout "${2:-300}" colab "${A[@]}" exec -s "$S" <<<"$1"; }

colab "${A[@]}" sessions 2>/dev/null | grep -q "^\[$S\]" || colab "${A[@]}" new -s "$S" --gpu T4 || exit 1
X 'import os; [os.makedirs(p, exist_ok=True) for p in ("/content/bh/data", "/content/bh/train/exp/t31", "/content/bh/out/t31", "/content/bh/base", "/content/bh/old/exp", "/root/.kaggle")]' 60
for f in train/common.py train/exp/unet.py "$SWEEP" train/exp/t10_check.py train/exp/t31/proof_default.sh; do
  timeout 120 colab "${A[@]}" upload -s "$S" "$f" "/content/bh/$f" || exit 1
done
timeout 120 colab "${A[@]}" upload -s "$S" "$OLD/exp/unet.py" /content/bh/old/exp/unet.py || exit 1
timeout 120 colab "${A[@]}" upload -s "$S" "$OLD/common.py" /content/bh/old/common.py || exit 1
# Kaggle token (the user's own) only to download the competition data and the user's own private kernel outputs on
# the user's own VM; deleted right after.
timeout 60 colab "${A[@]}" upload -s "$S" "$HOME/.kaggle/access_token" /root/.kaggle/access_token || exit 1
X "
import os, subprocess, glob, shutil
if not os.path.exists('/content/bh/data/train.npz'):
    subprocess.run('pip install -q kaggle && cd /content/bh/data && kaggle competitions download -c hackathon-ia-pucp-2026 && unzip -oq hackathon-ia-pucp-2026.zip && rm hackathon-ia-pucp-2026.zip', shell=True)
for tag in ('v1', 'vm'):
    if not os.path.exists(f'/content/bh/base/zoo8oof_{tag}.npz'):
        subprocess.run(f'kaggle kernels output $KU/bh-t31-zoo-{tag} -p /content/bh/base/dl_{tag} --file-pattern \"zoo8oof_.*\"', shell=True)
        for f in glob.glob(f'/content/bh/base/dl_{tag}/**/zoo8oof_{tag}.*', recursive=True):
            shutil.move(f, '/content/bh/base/' + os.path.basename(f))
os.remove('/root/.kaggle/access_token')
print(sorted(os.listdir('/content/bh/data')), sorted(os.listdir('/content/bh/base')))" 900
X "
import subprocess
runs = [l.strip() for l in open('/content/bh/$SWEEP') if l.strip() and not l.lstrip().startswith('#')]
cmd = 'mkdir -p out/t31; cp base/zoo8oof_*.json out/t31/ ; bash train/exp/t31/proof_default.sh > /content/proof.log 2>&1 & '
cmd += ' ; '.join(f'echo \"### RUN {r}\"; python train/exp/unet.py {r} --out out/t31; echo \"### EXIT \$?\"' for r in runs)
cmd += ' ; wait; echo \"### PROOF\"; cat /content/proof.log; tar czf /content/${S}_out.tgz out; echo ALLDONE'
subprocess.Popen(['bash', '-c', f'cd /content/bh && ({cmd}) > /content/sweep.log 2>&1'], start_new_session=True)
print('started', len(runs), 'runs + proof')" 60

while :; do
  sleep 120
  out=$(X 'print(open("/content/sweep.log").read()[-3000:])' 90) || { echo "poll failed (network?)"; continue; }
  echo "$out" | grep -E "### |RESULT|base-npz|Error|Traceback|ALLDONE" | tail -4
  echo "$out" | grep -q ALLDONE && break
done
X 'print(open("/content/sweep.log").read())' 120 | grep -vE "^\{\"ep\"" > "/tmp/${S}_sweep.log"
timeout 600 colab "${A[@]}" download -s "$S" "/content/${S}_out.tgz" "/tmp/${S}_out.tgz" && tar xzf "/tmp/${S}_out.tgz" -C train/exp; rm -f "/tmp/${S}_out.tgz"
cp "/tmp/${S}_sweep.log" train/exp/out/t31/colab_sweep_log.txt && rm -f "/tmp/${S}_sweep.log"
cat train/exp/out/t31/colab_sweep_log.txt
[ "${KEEP:-0}" = 1 ] || colab "${A[@]}" stop -s "$S"
