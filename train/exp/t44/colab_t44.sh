#!/usr/bin/env bash
# T44 on a Colab T4 (adapted from train/exp/t31/colab_t31.sh and train/exp/t38/colab_t38.sh).  The VM downloads the
# competition data from Kaggle with the user's token (deleted right after), then, in one background job:
#   - train/exp/t44/proof_default.sh on the VM's CPU (default unet.py path vs the HEAD copy in $OLD), and
#   - train/exp/t44/colab_runner.sh: every line of the sweep file through unet.py in STREAMS GPU queues.
# Only out/t44 comes back (json, scored-hour float16 val predictions, sweep log, proof), into train/exp/out/t44; the
# tarball goes through a Python TemporaryDirectory under /tmp that removes itself.
#   OLD=<dir with HEAD exp/unet.py + common.py> bash train/exp/t44/colab_t44.sh train/exp/t44/t44.txt
#   (env: SESSION=t44, COLAB_AUTH=oauth2, STREAMS=2, KEEP=1 keeps the VM)
set -uo pipefail
cd "$(dirname "$0")/../../.." && source .venv/bin/activate
SWEEP="$1"; OLD="${OLD:?set OLD to the dir with the HEAD copy}"; S="${SESSION:-t44}"; A=(--auth "${COLAB_AUTH:-oauth2}")
NS="${STREAMS:-2}"
X() { timeout "${2:-300}" colab "${A[@]}" exec -s "$S" <<<"$1"; }

colab "${A[@]}" sessions 2>/dev/null | grep -q "^\[$S\]" || colab "${A[@]}" new -s "$S" --gpu T4 || exit 1
X 'import os; [os.makedirs(p, exist_ok=True) for p in ("/content/bh/data", "/content/bh/train/exp/t44", "/content/bh/out/t44", "/content/bh/old/exp", "/root/.kaggle")]' 60
for f in train/common.py train/exp/unet.py train/exp/t10_check.py "$SWEEP" train/exp/t44/proof_default.sh \
         train/exp/t44/colab_runner.sh train/exp/t44/scored_only.py; do
  timeout 120 colab "${A[@]}" upload -s "$S" "$f" "/content/bh/$f" || exit 1
done
timeout 120 colab "${A[@]}" upload -s "$S" "$OLD/exp/unet.py" /content/bh/old/exp/unet.py || exit 1
timeout 120 colab "${A[@]}" upload -s "$S" "$OLD/common.py" /content/bh/old/common.py || exit 1
# Kaggle token (the user's own) only to download the competition data on the user's own VM; deleted right after.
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
cmd = ('bash train/exp/t44/proof_default.sh > /content/proof.log 2>&1 & P=\$!; '
       'bash train/exp/t44/colab_runner.sh $SWEEP $NS; wait \$P; echo \"### PROOF\"; cat /content/proof.log; '
       'tar czf /content/${S}_out.tgz --exclude=\"*_val.npy\" out/t44; echo ALLDONE')
subprocess.Popen(['bash', '-c', f'cd /content/bh && ({cmd}) > /content/sweep.log 2>&1'], start_new_session=True)
print('started')" 60

while :; do
  sleep 120
  out=$(X 'import subprocess; print(subprocess.run("cat /content/sweep.log; grep -h -E \"T44DONE|Traceback|Error\" /content/stream*.log | cut -c1-160; grep -c PROOFDONE /content/proof.log", shell=True, capture_output=True, text=True).stdout[-4000:])' 90) || { echo "poll failed (network?)"; continue; }
  echo "$(date -u +%H:%M) $(echo "$out" | grep -c '^T44DONE') runs done; $(echo "$out" | grep -c ' [1-9][0-9]*$' ) nonzero-exit lines"
  echo "$out" | grep -E "Traceback|Error" | tail -3
  echo "$out" | grep -q ALLDONE && break
done
mkdir -p train/exp/out/t44
python - "$S" "${A[@]}" <<'EOF'
import subprocess, sys, tarfile, tempfile
S, auth = sys.argv[1], sys.argv[2:]
with tempfile.TemporaryDirectory() as td:
    tgz = f"{td}/{S}_out.tgz"
    subprocess.run(["timeout", "900", "colab", *auth, "download", "-s", S, f"/content/{S}_out.tgz", tgz], check=True)
    with tarfile.open(tgz) as tf:
        names = tf.getnames()
        assert all(n == "out/t44" or n.startswith("out/t44/") for n in names), "unexpected paths in the tarball"
        tf.extractall("train/exp")
    print("extracted", len(names), "entries into train/exp/out/t44")
EOF
grep -E "### |RESULT" train/exp/out/t44/colab_sweep_log.txt | cut -c1-300
cat train/exp/out/t44/proof/proof.json
[ "${KEEP:-0}" = 1 ] || colab "${A[@]}" stop -s "$S"
