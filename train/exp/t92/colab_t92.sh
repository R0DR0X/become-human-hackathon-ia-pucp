#!/usr/bin/env bash
# T92 on a Colab T4 (fallback while the Kaggle GPU kernel bh-t92 is queued; pattern of train/exp/t51/colab_t51.sh and
# train/exp/colab_bg.sh, none edited).  Short phases so no local command blocks:
#   bash train/exp/t92/colab_t92.sh start val|full   new T4 session (or the existing one); upload common.py and the
#                                                    T92 code; the VM downloads the competition data from Kaggle with
#                                                    the user's token (deleted right after); then the detached
#                                                    vm_t92.sh (12 V1/VM runs or 6 full-data UL runs, 2 streams)
#   bash train/exp/t92/colab_t92.sh launch val|full  only the idempotent detached launch (after a dropped connection)
#   bash train/exp/t92/colab_t92.sh poll             one status block
#   bash train/exp/t92/colab_t92.sh fetch val|full   detached: download the VM tarball into a temp dir, copy json /
#                                                    log / txt into train/exp/t92/out/colab-<mode>/, create the PRIVATE
#                                                    Kaggle dataset bh-t92-c<mode> (run files + json, byte copies) for
#                                                    the Kaggle eval / build, then remove the temp dir; log in
#                                                    train/exp/t92/out/colab_fetch_<mode>.log
#   bash train/exp/t92/colab_t92.sh stop             stop the VM
# env: SESSION=t92, COLAB_AUTH=oauth2, STREAMS=2.  Nothing is ever submitted or made public.
set -uo pipefail
cd "$(dirname "$0")/../../.." && source .venv/bin/activate
S="${SESSION:-t92}"; A=(--auth "${COLAB_AUTH:-oauth2}"); NS="${STREAMS:-2}"
X() { timeout "${2:-300}" colab "${A[@]}" exec -s "$S" <<<"$1"; }
UP() { for t in 1 2 3 4; do timeout "${3:-300}" colab "${A[@]}" upload -s "$S" "$1" "$2" && return 0; sleep 15; done; return 1; }
M="${2:-val}"
case "$M" in val|full) ;; *) echo "mode must be val or full" >&2; exit 2 ;; esac

LAUNCH() {
  X "
import os, subprocess
if os.path.exists('/content/pipe_$M.log'):
    print('already started')
elif not os.path.exists('/content/bh/data/train.npz'):
    print('NOT STARTED: no data on the VM')
else:
    cmd = ('nvidia-smi --query-gpu=name,memory.total --format=csv; date -u; '
           'bash train/exp/t92/vm_t92.sh $M $NS; date -u')
    subprocess.Popen(['bash', '-c', f'cd /content/bh && ({cmd}) > /content/pipe_$M.log 2>&1'], start_new_session=True)
    print('started')" 60
}

case "$1" in
start)
  colab "${A[@]}" sessions 2>/dev/null | grep -q "^\[$S\]" || colab "${A[@]}" new -s "$S" --gpu T4 || exit 1
  X 'import os; [os.makedirs(p, exist_ok=True) for p in ("/content/bh/data", "/content/bh/train/exp/t92", "/content/bh/out/t92", "/root/.kaggle")]' 60 || exit 1
  for f in train/common.py train/exp/t92/unet92.py train/exp/t92/t92_runs.py train/exp/t92/vm_t92.sh; do
    UP "$f" "/content/bh/$f" 120 || exit 1
  done
  # Kaggle token (the user's own) only to download the competition data on the user's own VM; deleted right after.
  UP "$HOME/.kaggle/access_token" /root/.kaggle/access_token 60 || exit 1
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
launch)
  LAUNCH
  ;;
poll)
  X 'import subprocess; print(subprocess.run("date -u; grep -h -E \"^=== |PIPE\" /content/pipe_*.log | tail -n 8; grep -h -c T92DONE /content/stream*.log; grep -h -E \"^### (RUN|EXIT)|^RESULT|Traceback|Error|Killed\" /content/stream*.log | cut -c1-220 | tail -n 16; tail -qn1 /content/bh/out/t92/*.log 2>/dev/null | cut -c1-160 | tail -n 4; ls -la /content/t92_out.tgz 2>/dev/null; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; free -g | head -2", shell=True, capture_output=True, text=True).stdout[-5000:])' 90
  ;;
fetch)
  mkdir -p train/exp/t92/out
  setsid nohup bash "$0" fetch-fg "$M" > "train/exp/t92/out/colab_fetch_$M.log" 2>&1 < /dev/null &
  echo "fetch started in the background: train/exp/t92/out/colab_fetch_$M.log"
  ;;
fetch-fg)
  U=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')
  [ -n "$U" ] || { echo "no kaggle user" >&2; exit 2; }
  DS="bh-t92-c$M"
  work=$(mktemp -d); trap 'rm -rf "$work"' EXIT          # /tmp is RAM-backed: removed on exit
  echo "start $(date -u +%H:%M:%S) -> $work"
  for i in 1 2 3; do
    timeout 1800 colab "${A[@]}" download -s "$S" /content/t92_out.tgz "$work/t92_out.tgz" && break
    echo "download retry $i"; sleep 20
  done
  [ -s "$work/t92_out.tgz" ] || { echo "FETCHFAIL download"; exit 1; }
  ls -la "$work/t92_out.tgz"
  python - "$work" "$M" "$U" "$DS" <<'PY' || { echo "FETCHFAIL extract"; exit 1; }
import hashlib, json, os, shutil, sys, tarfile
work, mode, user, ds = sys.argv[1:]
keep = f"train/exp/t92/out/colab-{mode}"
pk = f"{work}/{ds}"
os.makedirs(keep, exist_ok=True)
os.makedirs(pk)
with tarfile.open(f"{work}/t92_out.tgz") as tf:
    mem = tf.getmembers()
    for m in mem:                                   # the VM's tarball is treated as untrusted data
        assert m.isfile() and m.name.startswith("out/t92/") and ".." not in m.name and "/" not in m.name[8:], m.name
    for m in mem:
        b = os.path.basename(m.name)
        data = tf.extractfile(m).read()
        if b.endswith((".json", ".log", ".txt")):
            open(f"{keep}/{b}", "wb").write(data)
        if b.endswith((".npy", ".pt", ".json")) and b.startswith("T92"):
            open(f"{pk}/{b}", "wb").write(data)
sha = {b: hashlib.sha256(open(f"{pk}/{b}", "rb").read()).hexdigest() for b in sorted(os.listdir(pk))}
json.dump(sha, open(f"{keep}/{ds}_sha256.json", "w"), indent=1)
json.dump({"title": ds, "id": f"{user}/{ds}", "licenses": [{"name": "unknown"}], "isPrivate": True},
          open(f"{pk}/dataset-metadata.json", "w"))
print("kept", sorted(os.listdir(keep)))
print("dataset files", len(sha), round(sum(os.path.getsize(f"{pk}/{b}") for b in sha) / 2**20, 1), "MB")
PY
  rm -f "$work/t92_out.tgz"
  for i in 1 2 3; do
    timeout 3000 kaggle datasets create -p "$work/$DS" --dir-mode skip && break
    echo "dataset create retry $i"; sleep 30
  done
  echo "FETCHDONE $U/$DS $(date -u +%H:%M:%S)"
  ;;
stop)
  colab "${A[@]}" stop -s "$S"
  ;;
*) echo "usage: $0 start|launch|poll|fetch|stop [val|full]"; exit 2 ;;
esac
