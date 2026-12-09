#!/usr/bin/env bash
# T46, runs ON the Colab VM (uploaded by train/exp/t46/colab_t46.sh; adapted from train/exp/t44/colab_runner.sh): every
# non-comment line of the sweep file is one train/exp/t46/dualnet.py run (--out out/t46), dealt round-robin to NS
# background queues sharing the GPU.  dualnet.py itself keeps only the scored validation hours (float16).
#   bash train/exp/t46/colab_runner.sh <sweep file> <NS> [TAG]    (cwd: /content/bh; TAG names the logs, default colab:
#                                                                 T47 uses TAG=t47_colab so T46's logs stay intact)
cd /content/bh || exit 1
mapfile -t RUNS < <(grep -vE '^[[:space:]]*(#|$)' "$1")
NS="$2"; TAG="${3:-colab}"
mkdir -p out/t46
for ((k = 0; k < NS; k++)); do
  (
    for ((i = k; i < ${#RUNS[@]}; i += NS)); do
      name=$(awk '{for (j = 1; j < NF; j++) if ($j == "--name") print $(j + 1)}' <<<"${RUNS[$i]}")
      echo "### RUN [$k] ${RUNS[$i]}"
      # shellcheck disable=SC2086  # the sweep line is a word list without spaces inside arguments
      python train/exp/t46/dualnet.py ${RUNS[$i]} --out out/t46
      rc=$?
      echo "### EXIT [$k] $name $rc"
      echo "T46DONE $name $rc"
    done
  ) > "/content/stream$k.log" 2>&1 &
done
wait
cat /content/stream*.log | grep -v '^{"ep"' > "out/t46/${TAG}_sweep_log.txt"
grep -h '^{"ep"' /content/stream*.log > "out/t46/${TAG}_epochs_log.txt"
echo RUNNERDONE
