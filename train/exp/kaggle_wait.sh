#!/usr/bin/env bash
# Wait for a Kaggle kernel to finish (tolerates network drops), then pull its outputs into train/exp/out/.
# Usage: bash train/exp/kaggle_wait.sh bh-tabular1
cd "$(dirname "$0")/../.." && source .venv/bin/activate
K="rodrigopiantoanton/$1"
while :; do
  st=$(kaggle kernels status "$K" 2>&1 | tail -1)
  case "$st" in
    *COMPLETE*) break ;;
    *KernelWorkerStatus.ERROR*|*CANCEL*) echo "$(date +%H:%M) $st"; break ;;
  esac
  sleep 60
done
echo "$(date +%H:%M) $st"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT   # /tmp is RAM-backed: never leave downloads behind
for i in 1 2 3 4 5; do kaggle kernels output "$K" -p "$work" >/dev/null 2>&1 && break; sleep 30; done
mkdir -p train/exp/out
cp -r "$work/out/." train/exp/out/ 2>/dev/null
grep -hE "### |RESULT|VAL |TABPFN_ERROR|Traceback|Error" "$work"/*.log 2>/dev/null | tail -40
python - <<'EOF'
import json, glob
for f in sorted(glob.glob("train/exp/out/*.json")):
    r = json.load(open(f))
    print(f"{r['name']:14s} val={r.get('val_score', float('nan')):.4f} {r.get('val_rmse') or r.get('error')}")
EOF
case "$st" in *COMPLETE*) exit 0 ;; *) exit 1 ;; esac
