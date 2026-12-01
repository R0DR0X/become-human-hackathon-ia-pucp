#!/usr/bin/env bash
# T69 (fingerprint addition): upload the submitted C11a/C11b/C11c zips (byte copies of train/exp/out/cands/) as the
# PRIVATE dataset bh-t69-c11, so the bh-t69-fp kernel can read them.  The temp dir is removed on exit (/tmp is RAM).
set -euo pipefail
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
USER_K=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
mkdir "$work/p"
cp train/exp/out/cands/C11a.zip train/exp/out/cands/C11b.zip train/exp/out/cands/C11c.zip "$work/p/"
cat > "$work/p/dataset-metadata.json" <<J
{"title": "bh-t69-c11", "id": "$USER_K/bh-t69-c11", "licenses": [{"name": "unknown"}], "isPrivate": true}
J
sha256sum "$work"/p/*.zip
for i in 1 2 3; do
  timeout 1800 kaggle datasets create -p "$work/p" --dir-mode skip && break
  echo "retry $i"; sleep 30
done
echo "UPLOADDONE $(date -u +%H:%M)"
