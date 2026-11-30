#!/usr/bin/env bash
# T50: upload the 6 V1 U-Net validation members that exist only locally (trained on Colab, sweeps 3-5) as the PRIVATE
# Kaggle dataset rodrigopiantoanton/bh-t50-v1members (version 2 adds B_lag5_bias and E_lag7_bias: the copies in
# the bh-sweep1 kernel output differ from the files the C17b analog used), so the V1 ens (t8_eval.BASE["V1"], 15 members) can be averaged
# on Kaggle.  The other 9 V1 members and the 6 VM members are attached as kernel outputs (bh-sweep1, bh-unet6k,
# bh-unet7).  The files are uploaded byte-for-byte (no local computation); the kernels check every input's sha256
# against train/exp/t50/inputs_sha256.json.
#   bash train/exp/t50/upload_v1members.sh [version]     # 'version' uploads a new version with all 8 files
set -euo pipefail
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT                     # /tmp is RAM-backed: only symlinks live here, removed on exit
for n in B_s1 B_s2 B_drop2 B_w64 W64_lr1e3 W64_lr1e3_s1 B_lag5_bias E_lag7_bias; do
  ln -s "$PWD/train/exp/out/${n}_val.npy" "$work/${n}_val.npy"
done
cat > "$work/dataset-metadata.json" <<EOF
{"title": "bh-t50-v1members", "id": "rodrigopiantoanton/bh-t50-v1members", "licenses": [{"name": "CC0-1.0"}]}
EOF
t0=$(date +%s)
if [ "${1:-}" = version ]; then kaggle datasets version -p "$work" -m "add B_lag5_bias, E_lag7_bias"; else kaggle datasets create -p "$work"; fi
echo "upload seconds $(( $(date +%s) - t0 ))"
