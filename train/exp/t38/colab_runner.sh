#!/usr/bin/env bash
# T38, runs ON the Colab VM (uploaded by train/exp/t38/colab_t38.sh): every non-comment line of the sweep file is one
# train/exp/t38/unet_oof.py call; the lines are dealt round-robin to NS background queues sharing the GPU.
#   bash train/exp/t38/colab_runner.sh <sweep file> <NS> <session tag>      (cwd: /content/bh)
cd /content/bh || exit 1
mapfile -t RUNS < <(grep -vE '^[[:space:]]*(#|$)' "$1")
NS="$2"
mkdir -p out/t38
for ((k = 0; k < NS; k++)); do
  (
    for ((i = k; i < ${#RUNS[@]}; i += NS)); do
      echo "### RUN [$k] ${RUNS[$i]}"
      # shellcheck disable=SC2086  # the sweep line is a word list without spaces inside arguments
      python train/exp/t38/unet_oof.py ${RUNS[$i]}
      echo "### EXIT [$k] $?"
    done
  ) > "/content/stream$k.log" 2>&1 &
done
wait
cat /content/stream*.log | grep -v '^{"ep"' > out/t38/colab_sweep_log.txt
tar czf "/content/$3_out.tgz" --exclude='*_val.npy' out
echo ALLDONE
