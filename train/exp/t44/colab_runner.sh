#!/usr/bin/env bash
# T44, runs ON the Colab VM (uploaded by train/exp/t44/colab_t44.sh; adapted from train/exp/t38/colab_runner.sh): every
# non-comment line of the sweep file is one train/exp/unet.py run (--out out/t44), dealt round-robin to NS background
# queues sharing the GPU; after each run train/exp/t44/scored_only.py keeps the scored hours of its val predictions.
#   bash train/exp/t44/colab_runner.sh <sweep file> <NS>          (cwd: /content/bh)
cd /content/bh || exit 1
mapfile -t RUNS < <(grep -vE '^[[:space:]]*(#|$)' "$1")
NS="$2"
mkdir -p out/t44
for ((k = 0; k < NS; k++)); do
  (
    for ((i = k; i < ${#RUNS[@]}; i += NS)); do
      name=$(awk '{for (j = 1; j < NF; j++) if ($j == "--name") print $(j + 1)}' <<<"${RUNS[$i]}")
      echo "### RUN [$k] ${RUNS[$i]}"
      # shellcheck disable=SC2086  # the sweep line is a word list without spaces inside arguments
      python train/exp/unet.py ${RUNS[$i]} --out out/t44
      rc=$?
      [ "$rc" = 0 ] && python train/exp/t44/scored_only.py "out/t44/$name"
      echo "### EXIT [$k] $name $rc"
      echo "T44DONE $name $rc"
    done
  ) > "/content/stream$k.log" 2>&1 &
done
wait
cat /content/stream*.log | grep -v '^{"ep"' > out/t44/colab_sweep_log.txt
echo RUNNERDONE
