#!/usr/bin/env bash
# T23 on a Colab T4 (adapted from train/exp/colab_bg.sh): the competition data is downloaded on the VM from Kaggle,
# the out-of-fold FBn3 ridge fields are rebuilt ON THE VM by train/exp/t23/ridge_oof.py (V1 and VM contexts; this
# PC's upload is too slow for the 2 x 73 MB npz), then every run of the sweep file trains in the background.
# Only out/t23 (json + val predictions, no ridge npz) comes back, into train/exp/out/t23.
# In parallel with the GPU runs, train/exp/t23/proof_default.sh checks on the VM's CPU that the default unet.py path is
# unchanged against the HEAD copy in $OLD (OLD/exp/unet.py + OLD/common.py, e.g. from `git show HEAD:...`).
#   OLD=/tmp/t23old.X bash train/exp/t23/colab_t23.sh train/exp/t23/t23.txt   (env: SESSION=t23, COLAB_AUTH=oauth2, KEEP=1)
set -uo pipefail
cd "$(dirname "$0")/../../.." && source .venv/bin/activate
SWEEP="$1"; OLD="${OLD:?set OLD to the dir with the HEAD copy}"; S="${SESSION:-t23}"; A=(--auth "${COLAB_AUTH:-oauth2}")
X() { timeout "${2:-300}" colab "${A[@]}" exec -s "$S" <<<"$1"; }

colab "${A[@]}" sessions 2>/dev/null | grep -q "^\[$S\]" || colab "${A[@]}" new -s "$S" --gpu T4 || exit 1
X 'import os; [os.makedirs(p, exist_ok=True) for p in ("/content/bh/data", "/content/bh/train/exp/t23", "/content/bh/train/exp/out/fam2", "/content/bh/out/t23", "/content/bh/ridge", "/content/bh/old/exp", "/root/.kaggle")]' 60
for f in train/common.py train/exp/unet.py train/exp/t23/ridge_oof.py "$SWEEP" train/exp/t10_check.py train/exp/t23/proof_default.sh \
         train/exp/out/fam2/FBn3_v1.json train/exp/out/fam2/FBn3_vm.json; do
  timeout 120 colab "${A[@]}" upload -s "$S" "$f" "/content/bh/$f" || exit 1
done
timeout 120 colab "${A[@]}" upload -s "$S" "$OLD/exp/unet.py" /content/bh/old/exp/unet.py || exit 1
timeout 120 colab "${A[@]}" upload -s "$S" "$OLD/common.py" /content/bh/old/common.py || exit 1
# Kaggle token (the user's own) only to download the competition data on the user's own VM; deleted right after.
timeout 60 colab "${A[@]}" upload -s "$S" "$HOME/.kaggle/access_token" /root/.kaggle/access_token || exit 1
X '
import os, subprocess
if not os.path.exists("/content/bh/data/train.npz"):
    subprocess.run("pip install -q kaggle && cd /content/bh/data && kaggle competitions download -c hackathon-ia-pucp-2026 && unzip -oq hackathon-ia-pucp-2026.zip && rm hackathon-ia-pucp-2026.zip", shell=True)
os.remove("/root/.kaggle/access_token")
print(sorted(os.listdir("/content/bh/data")))' 900
X "
import subprocess
runs = [l.strip() for l in open('/content/bh/$SWEEP') if l.strip() and not l.lstrip().startswith('#')]
cmd = 'echo \"### RIDGE\"; python train/exp/t23/ridge_oof.py --contexts V1 VM --out ridge --fam2 train/exp/out/fam2 && cp ridge/ridge_oof_v1_vm.json out/t23/colab_ridge_oof_v1_vm.json; echo \"### EXIT \$?\"'
cmd += ' ; bash train/exp/t23/proof_default.sh > /content/proof.log 2>&1 & ' + ' ; '.join(f'echo \"### RUN {r}\"; python train/exp/unet.py {r} --out out/t23; echo \"### EXIT \$?\"' for r in runs)
cmd += ' ; wait; echo \"### PROOF\"; cat /content/proof.log; tar czf /content/${S}_out.tgz out; echo ALLDONE'
subprocess.Popen(['bash', '-c', f'cd /content/bh && ({cmd}) > /content/sweep.log 2>&1'], start_new_session=True)
print('started ridge +', len(runs), 'runs')" 60

while :; do
  sleep 120
  out=$(X 'print(open("/content/sweep.log").read()[-3000:])' 90) || { echo "poll failed (network?)"; continue; }
  echo "$out" | grep -E "### |RESULT|DONE|Error|Traceback|ALLDONE" | tail -4
  echo "$out" | grep -q ALLDONE && break
done
X 'print(open("/content/sweep.log").read())' 120 | grep -vE "^pixels|^\{\"ep\"" > "/tmp/${S}_sweep.log"
timeout 600 colab "${A[@]}" download -s "$S" "/content/${S}_out.tgz" "/tmp/${S}_out.tgz" && tar xzf "/tmp/${S}_out.tgz" -C train/exp; rm -f "/tmp/${S}_out.tgz"
cp "/tmp/${S}_sweep.log" train/exp/out/t23/colab_sweep_log.txt && rm -f "/tmp/${S}_sweep.log"
cat train/exp/out/t23/colab_sweep_log.txt
[ "${KEEP:-0}" = 1 ] || colab "${A[@]}" stop -s "$S"
