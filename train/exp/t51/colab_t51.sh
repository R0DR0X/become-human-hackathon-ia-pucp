#!/usr/bin/env bash
# T51 on a Colab T4 (adapted from train/exp/t46/colab_t47.sh), in short phases so no local command blocks:
#   bash train/exp/t51/colab_t51.sh start [sweep]  new T4 session; upload the code (common.py, t29/zoo.py, t25/fitter.py,
#                                                  t46/dualnet.py unchanged, t51/*); the VM downloads the competition
#                                                  data from Kaggle with the user's token (deleted right after); then
#                                                  the detached vm_pipeline.sh (checks, bases, sweep, eval)
#   bash train/exp/t51/colab_t51.sh launch         only the idempotent detached launch (after a dropped connection)
#   bash train/exp/t51/colab_t51.sh pack           pack_eval.py into a temp dir, upload it in 8 MB parts (reassembled
#                                                  on the VM), then the READY marker; the temp dir is removed on exit
#   bash train/exp/t51/colab_t51.sh poll           one status block
#   bash train/exp/t51/colab_t51.sh fetch          tar out/t51/{*.json,*_val_scored.npy,*.log,*.txt} on the VM and
#                                                  extract into train/exp/out/t51 (through a Python TemporaryDirectory)
#   bash train/exp/t51/colab_t51.sh stop           stop the VM
# env: SESSION=t51, COLAB_AUTH=oauth2, STREAMS=2
set -uo pipefail
cd "$(dirname "$0")/../../.." && source .venv/bin/activate
S="${SESSION:-t51}"; A=(--auth "${COLAB_AUTH:-oauth2}"); NS="${STREAMS:-2}"
X() { timeout "${2:-300}" colab "${A[@]}" exec -s "$S" <<<"$1"; }
UP() { for t in 1 2 3 4; do timeout "${3:-300}" colab "${A[@]}" upload -s "$S" "$1" "$2" && return 0; sleep 15; done; return 1; }

LAUNCH() {
  X "
import os, subprocess
if os.path.exists('/content/pipe.log'):
    print('already started')
elif not os.path.exists('/content/bh/data/train.npz'):
    print('NOT STARTED: no data on the VM')
else:
    cmd = ('nvidia-smi --query-gpu=name,memory.total --format=csv; date -u; '
           'bash train/exp/t51/vm_pipeline.sh ${SWEEP:-train/exp/t51/t51.txt} $NS; date -u')
    subprocess.Popen(['bash', '-c', f'cd /content/bh && ({cmd}) > /content/pipe.log 2>&1'], start_new_session=True)
    print('started')" 60
}

case "$1" in
start)
  SWEEP="${2:-train/exp/t51/t51.txt}"
  colab "${A[@]}" sessions 2>/dev/null | grep -q "^\[$S\]" || colab "${A[@]}" new -s "$S" --gpu T4 || exit 1
  X 'import os; [os.makedirs(p, exist_ok=True) for p in ("/content/bh/data", "/content/bh/train/exp/t29", "/content/bh/train/exp/t25", "/content/bh/train/exp/t46", "/content/bh/train/exp/t51", "/content/bh/out/t51", "/content/bh/out/t51pack/parts", "/root/.kaggle")]' 60 || exit 1
  for f in train/common.py train/exp/t29/zoo.py train/exp/t25/fitter.py train/exp/t46/dualnet.py \
           train/exp/t51/compactnet.py train/exp/t51/t51_base.py train/exp/t51/check_t51.py train/exp/t51/t51_eval.py \
           train/exp/t51/vm_pipeline.sh "$SWEEP"; do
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
pack)
  python - "$S" "${A[@]}" <<'PY'
import os, subprocess, sys, tempfile, time
S, auth = sys.argv[1], sys.argv[2:]
def up(src, dst):
    for _ in range(4):
        if subprocess.run(["timeout", "600", "colab", *auth, "upload", "-s", S, src, dst]).returncode == 0:
            return
        time.sleep(15)
    sys.exit(f"upload failed: {src}")
def ex(code, t=300):
    r = subprocess.run(["timeout", str(t), "colab", *auth, "exec", "-s", S], input=code, text=True, capture_output=True)
    print(r.stdout[-2000:], flush=True)
    return r.stdout
with tempfile.TemporaryDirectory() as td:
    pk = f"{td}/pack"
    subprocess.run([sys.executable, "train/exp/t51/pack_eval.py", "--out", pk], check=True)
    CH = 8 * 2**20
    t0 = time.time()
    for root, _, files in os.walk(pk):
        for f in sorted(files):
            src, rel = f"{root}/{f}", os.path.relpath(f"{root}/{f}", pk)
            data = open(src, "rb").read()
            parts = [data[i:i + CH] for i in range(0, len(data), CH)] or [b""]
            for k, b in enumerate(parts):
                p = f"{td}/part"
                open(p, "wb").write(b)
                up(p, f"/content/bh/out/t51pack/parts/{rel.replace('/', '__')}.{k:03d}")
            print(f"uploaded {rel} {len(data) / 2**20:.1f} MB in {len(parts)} parts, {time.time() - t0:.0f}s", flush=True)
    sizes = {os.path.relpath(f"{r}/{f}", pk): os.path.getsize(f"{r}/{f}") for r, _, fs in os.walk(pk) for f in fs}
out = ex(f"""
import glob, os, shutil
P = '/content/bh/out/t51pack'
sizes = {sizes!r}
ok = True
for rel, n in sizes.items():
    parts = sorted(glob.glob(f"{{P}}/parts/{{rel.replace('/', '__')}}.[0-9][0-9][0-9]"))
    dst = f"{{P}}/{{rel}}" if not rel.startswith('t46/') else f"/content/bh/out/{{rel}}"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, 'wb') as o:
        for q in parts:
            o.write(open(q, 'rb').read())
    ok &= os.path.getsize(dst) == n
    print(rel, os.path.getsize(dst), n)
if ok:
    shutil.rmtree(f"{{P}}/parts")
    open(f"{{P}}/READY", 'w').write('ok')
print('PACKOK' if ok else 'PACKBAD')""")
sys.exit(0 if "PACKOK" in out else 1)
PY
  ;;
poll)
  X 'import subprocess; print(subprocess.run("date -u; grep -h -E \"^=== |PIPE|CHECKS|FAIL|BASEDONE\" /content/pipe.log | tail -n 12; grep -h T51DONE /content/stream*.log; grep -h -E \"Traceback|Error|Killed\" /content/stream*.log /content/pipe.log | cut -c1-200; tail -qn1 /content/stream*.log | cut -c1-200; ls /content/bh/out/t51pack; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; free -g | head -2", shell=True, capture_output=True, text=True).stdout[-5000:])' 90
  ;;
fetch)
  X 'import subprocess; print(subprocess.run("cp /content/pipe.log out/t51/t51_pipe_log.txt; tar czf /content/t51_out.tgz out/t51/*.json out/t51/*_val_scored.npy out/t51/*.log out/t51/*.txt && echo TAROK", shell=True, capture_output=True, text=True, cwd="/content/bh").stdout)' 120 | grep -q TAROK || { echo "tar failed"; exit 1; }
  mkdir -p train/exp/out/t51
  python - "$S" "${A[@]}" <<'PY'
import subprocess, sys, tarfile, tempfile
S, auth = sys.argv[1], sys.argv[2:]
with tempfile.TemporaryDirectory() as td:
    tgz = f"{td}/t51_out.tgz"
    subprocess.run(["timeout", "900", "colab", *auth, "download", "-s", S, "/content/t51_out.tgz", tgz], check=True)
    with tarfile.open(tgz) as tf:
        names = tf.getnames()
        assert all(n.startswith("out/t51/") and ".." not in n for n in names), "unexpected paths in the tarball"
        tf.extractall("train/exp")
    print("extracted", len(names), "entries into train/exp/out/t51")
PY
  ;;
stop)
  colab "${A[@]}" stop -s "$S"
  ;;
*) echo "usage: $0 start|launch|pack|poll|fetch|stop"; exit 2 ;;
esac
