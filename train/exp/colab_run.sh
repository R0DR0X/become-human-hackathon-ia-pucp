#!/usr/bin/env bash
# Run a sweep of unet.py configs on a Colab T4 and pull results into train/exp/out/.
# Usage: bash train/exp/colab_sweep.sh train/exp/sweeps/sweep1.txt   (one arg line per run)
set -euo pipefail
cd "$(dirname "$0")/../.."
SWEEP="$1"; S="${SESSION:-bh}"; A=(--auth adc); SCRIPT="${SCRIPT:-train/exp/unet.py}"
source .venv/bin/activate

if ! colab "${A[@]}" sessions 2>/dev/null | grep -q "$S"; then
  colab "${A[@]}" new -s "$S" --gpu T4
fi
echo 'import os; [os.makedirs(p, exist_ok=True) for p in ("/content/bh/data/parts", "/content/bh/train/exp")]' | colab "${A[@]}" exec -s "$S"

# Upload data in 8 MB parts (the Colab contents API rejects large files); verify md5 remotely.
for f in train.npz test.npz static.npz; do
  sum=$(md5sum "data/$f" | cut -d' ' -f1)
  check="import hashlib,os;p='/content/bh/data/$f';print('HAVE' if os.path.exists(p) and hashlib.md5(open(p,'rb').read()).hexdigest()=='$sum' else 'MISSING')"
  if echo "$check" | colab "${A[@]}" exec -s "$S" | grep -q HAVE; then continue; fi
  tmp=$(mktemp -d); split -b 8M -d -a 3 "data/$f" "$tmp/$f.part."
  for part in "$tmp"/*; do colab "${A[@]}" upload -s "$S" "$part" "/content/bh/data/parts/$(basename "$part")"; done
  rm -rf "$tmp"
  echo "import glob,shutil;ps=sorted(glob.glob('/content/bh/data/parts/$f.part.*'));o=open('/content/bh/data/$f','wb');[shutil.copyfileobj(open(x,'rb'),o) for x in ps];o.close();[__import__('os').remove(x) for x in ps]" | colab "${A[@]}" exec -s "$S"
  echo "$check" | colab "${A[@]}" exec -s "$S" | grep -q HAVE || { echo "upload of $f failed md5 check" >&2; exit 1; }
  echo "uploaded $f"
done
colab "${A[@]}" upload -s "$S" train/common.py /content/bh/train/common.py
colab "${A[@]}" upload -s "$S" "$SCRIPT" "/content/bh/$SCRIPT"
case "$SCRIPT" in *tabular*) colab "${A[@]}" install -s "$S" lightgbm tabpfn ;; esac

{
  echo 'import subprocess, sys, shlex'; echo "SCRIPT = \"$SCRIPT\""; echo "S = \"$S\""
  echo 'runs = ['
  grep -v '^\s*#' "$SWEEP" | grep -v '^\s*$' | sed 's/.*/    """&""",/'
  echo ']'
  cat <<'EOF'
for r in runs:
    print("### RUN", r, flush=True)
    p = subprocess.Popen([sys.executable, SCRIPT] + shlex.split(r), cwd="/content/bh",
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    print("### EXIT", p.wait(), flush=True)
subprocess.run(["tar", "czf", f"/content/{S}_out.tgz", "-C", "/content/bh", "out"])
EOF
} | colab "${A[@]}" exec -s "$S" --timeout 0

mkdir -p train/exp/out
colab "${A[@]}" download -s "$S" /content/${S}_out.tgz /tmp/${S}_out.tgz
tar xzf /tmp/${S}_out.tgz -C train/exp
grep -h RESULT -r train/exp/out/*.json >/dev/null 2>&1 || true
python - <<'EOF'
import json, glob
for f in sorted(glob.glob("train/exp/out/*.json")):
    r = json.load(open(f))
    print(f"{r['name']:12s} val={r.get('val_score', float('nan')):.4f} {r.get('val_rmse')} {r['minutes']:.1f}min")
EOF
[ "${KEEP:-0}" = 1 ] || colab "${A[@]}" stop -s "$S"
