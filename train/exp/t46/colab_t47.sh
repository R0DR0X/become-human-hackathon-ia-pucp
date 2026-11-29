#!/usr/bin/env bash
# T47 on a Colab T4 (adapted from train/exp/t46/colab_t46.sh), split into short phases so no local command blocks:
#   bash train/exp/t46/colab_t47.sh start [sweep]   new T4 session; upload common.py, the T47 dualnet.py, the T46 one
#                                                   (git HEAD, as train/exp/t46old/dualnet.py), the sweep file, the
#                                                   runner and proof_default_t47.sh; the VM downloads the competition
#                                                   data from Kaggle with the user's token (deleted right after); then
#                                                   two detached jobs: the GPU sweep (colab_runner.sh, STREAMS queues,
#                                                   logs tagged t47_colab) and the niced CPU default-path proof
#   bash train/exp/t46/colab_t47.sh launch          only the idempotent detached launch (after a dropped connection)
#   bash train/exp/t46/colab_t47.sh poll            one status line (runs done, proof done, last log lines)
#   bash train/exp/t46/colab_t47.sh fetch           when both are done: tar out/t46/{T47*, t47_*} on the VM, download
#                                                   through a Python TemporaryDirectory, extract into train/exp/out/t46
#   bash train/exp/t46/colab_t47.sh stop            stop the VM
# env: SESSION=t47, COLAB_AUTH=oauth2, STREAMS=2
set -uo pipefail
cd "$(dirname "$0")/../../.." && source .venv/bin/activate
S="${SESSION:-t47}"; A=(--auth "${COLAB_AUTH:-oauth2}"); NS="${STREAMS:-2}"
X() { timeout "${2:-300}" colab "${A[@]}" exec -s "$S" <<<"$1"; }
# upload with up to 4 tries (the Colab proxy drops connections / DNS now and then)
UP() { for t in 1 2 3 4; do timeout 120 colab "${A[@]}" upload -s "$S" "$1" "$2" && return 0; sleep 15; done; return 1; }

LAUNCH() {
  X "
import os, subprocess
if os.path.exists('/content/sweep.log'):                # idempotent: a retried start never launches twice
    print('already started')
elif not os.path.exists('/content/bh/data/train.npz'):
    print('NOT STARTED: no data on the VM')
else:
    cmd = ('nvidia-smi --query-gpu=name,memory.total --format=csv; date -u; '
           'bash train/exp/t46/colab_runner.sh ${SWEEP:-train/exp/t46/t47.txt} $NS t47_colab; date -u; echo ALLDONE')
    subprocess.Popen(['bash', '-c', f'cd /content/bh && ({cmd}) > /content/sweep.log 2>&1'], start_new_session=True)
    subprocess.Popen(['bash', '-c', 'cd /content/bh && (date -u; bash train/exp/t46/proof_default_t47.sh; date -u) > /content/proof.log 2>&1'], start_new_session=True)
    print('started')" 60
}

case "$1" in
start)
  SWEEP="${2:-train/exp/t46/t47.txt}"
  colab "${A[@]}" sessions 2>/dev/null | grep -q "^\[$S\]" || colab "${A[@]}" new -s "$S" --gpu T4 || exit 1
  X 'import os; [os.makedirs(p, exist_ok=True) for p in ("/content/bh/data", "/content/bh/train/exp/t46", "/content/bh/train/exp/t46old", "/content/bh/out/t46", "/root/.kaggle")]' 60 || exit 1
  OLD=$(mktemp -d)
  trap 'python -c "import os, sys; p = sys.argv[1] + \"/dualnet.py\"; os.path.exists(p) and os.remove(p); os.rmdir(sys.argv[1])" "$OLD"' EXIT
  git show HEAD:train/exp/t46/dualnet.py > "$OLD/dualnet.py" || exit 1
  for f in train/common.py train/exp/t46/dualnet.py "$SWEEP" train/exp/t46/colab_runner.sh train/exp/t46/proof_default_t47.sh; do
    UP "$f" "/content/bh/$f" || exit 1
  done
  UP "$OLD/dualnet.py" /content/bh/train/exp/t46old/dualnet.py || exit 1
  # Kaggle token (the user's own) only to download the competition data on the user's own VM; deleted right after.
  UP "$HOME/.kaggle/access_token" /root/.kaggle/access_token || exit 1
  X "
import os, subprocess
if not os.path.exists('/content/bh/data/train.npz'):
    subprocess.run('pip install -q kaggle && cd /content/bh/data && kaggle competitions download -c hackathon-ia-pucp-2026 && unzip -oq hackathon-ia-pucp-2026.zip && rm hackathon-ia-pucp-2026.zip', shell=True)
os.remove('/root/.kaggle/access_token')
print(sorted(os.listdir('/content/bh/data')))
print('nproc', os.cpu_count(), 'mem GB', round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30, 1))
import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, torch.__version__)" 900
  LAUNCH
  ;;
launch)                                           # retry only the detached launch (data already on the VM)
  LAUNCH
  ;;
poll)
  X 'import subprocess; print(subprocess.run("date -u; grep -h T46DONE /content/stream*.log; grep -h -E \"Traceback|Error|Killed\" /content/stream*.log /content/proof.log | cut -c1-200; tail -qn1 /content/stream*.log | cut -c1-160; grep -c ALLDONE /content/sweep.log; tail -n2 /content/proof.log | cut -c1-200; free -g | head -2", shell=True, capture_output=True, text=True).stdout[-4000:])' 90
  ;;
fetch)
  X 'import subprocess; print(subprocess.run("grep -q ALLDONE /content/sweep.log && grep -q PROOFDONE /content/proof.log && cp /content/proof.log out/t46/t47_proof/proof_log.txt && tar czf /content/t47_out.tgz out/t46/T47* out/t46/t47_* && echo TAROK", shell=True, capture_output=True, text=True, cwd="/content/bh").stdout)' 120 | grep -q TAROK || { echo "not done yet"; exit 1; }
  mkdir -p train/exp/out/t46
  python - "$S" "${A[@]}" <<'PY'
import subprocess, sys, tarfile, tempfile
S, auth = sys.argv[1], sys.argv[2:]
with tempfile.TemporaryDirectory() as td:
    tgz = f"{td}/t47_out.tgz"
    subprocess.run(["timeout", "900", "colab", *auth, "download", "-s", S, "/content/t47_out.tgz", tgz], check=True)
    with tarfile.open(tgz) as tf:
        names = tf.getnames()
        assert all(n.startswith(("out/t46/T47", "out/t46/t47_")) for n in names), "unexpected paths in the tarball"
        tf.extractall("train/exp")
    print("extracted", len(names), "entries into train/exp/out/t46")
PY
  grep -E "### |RESULT|params" train/exp/out/t46/t47_colab_sweep_log.txt | cut -c1-300
  ;;
stop)
  colab "${A[@]}" stop -s "$S"
  ;;
*) echo "usage: $0 start|launch|poll|fetch|stop"; exit 2 ;;
esac
