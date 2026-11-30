#!/usr/bin/env bash
# T55: build the C17b-analog eval pack locally (averaging only) and upload it as the PRIVATE dataset bh-t55-pack.
# Runs detached (slow link); log in train/exp/t55/out/upload_pack.log.  The temp dir is removed on exit (/tmp is RAM).
set -euo pipefail
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
USER_K=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
python train/exp/t55/pack_eval.py --out "$work/p"
cat > "$work/p/dataset-metadata.json" <<J
{"title": "bh-t55-pack", "id": "$USER_K/bh-t55-pack", "licenses": [{"name": "unknown"}], "isPrivate": true}
J
du -sh "$work/p"; sha256sum "$work"/p/*.npz
for i in 1 2 3; do
  timeout 3000 kaggle datasets create -p "$work/p" --dir-mode skip && break
  echo "retry $i"; sleep 30
done
echo "UPLOADDONE $(date -u +%H:%M)"
