#!/usr/bin/env bash
# T58: upload the 3 Da seeds' V1/VM validation files used by T51/T52 (byte copies) as the PRIVATE dataset bh-t58-da.
# Runs detached (slow link); log in train/exp/t58/out/upload_da.log.  The temp dir is removed on exit (/tmp is RAM).
set -euo pipefail
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
USER_K=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
mkdir "$work/p"
for f in v1 vm; do
  for k in 0 1; do cp train/exp/out/t46/T47Da_${f}_s${k}{.json,_val_scored.npy} "$work/p/"; done
  cp train/exp/out/t51/T51Da_${f}_s2{.json,_val_scored.npy} "$work/p/"
done
cat > "$work/p/dataset-metadata.json" <<J
{"title": "bh-t58-da", "id": "$USER_K/bh-t58-da", "licenses": [{"name": "unknown"}], "isPrivate": true}
J
du -sh "$work/p"; sha256sum "$work"/p/*.npy
for i in 1 2 3; do
  timeout 3000 kaggle datasets create -p "$work/p" --dir-mode skip && break
  echo "retry $i"; sleep 30
done
echo "UPLOADDONE $(date -u +%H:%M)"
