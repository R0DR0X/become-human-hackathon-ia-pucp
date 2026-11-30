#!/usr/bin/env bash
# T51, runs ON the Colab VM (cwd /content/bh), detached by colab_t51.sh: checks -> causal bases (CPU) -> base/smoke
# checks -> GPU sweep in NS streams -> (waits for the uploaded eval pack) -> eval self-test -> eval.
#   bash train/exp/t51/vm_pipeline.sh <sweep file> <NS>
cd /content/bh || exit 1
SWEEP="$1"; NS="${2:-2}"
mkdir -p out/t51
step() { echo "=== $(date -u +%H:%M:%S) $*"; }
step unit checks
python train/exp/t51/check_t51.py unit || { echo PIPEFAIL unit; exit 1; }
step causal GLtau30 bases V1 VM
for c in V1 VM; do
  [ -f "out/t51/glbase_$(echo $c | tr A-Z a-z).npy" ] && continue
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python train/exp/t51/t51_base.py --ctx $c --out out/t51 > "out/t51/base_$c.log" 2>&1 &
done
wait
grep -h BASEDONE out/t51/base_*.log || { tail -n 20 out/t51/base_*.log; echo PIPEFAIL base; exit 1; }
step base and smoke checks
python train/exp/t51/check_t51.py base smoke || { echo PIPEFAIL checks; exit 1; }
step sweep
mapfile -t RUNS < <(grep -vE '^[[:space:]]*(#|$)' "$SWEEP")
for ((k = 0; k < NS; k++)); do
  (
    for ((i = k; i < ${#RUNS[@]}; i += NS)); do
      name=$(awk '{for (j = 1; j < NF; j++) if ($j == "--name") print $(j + 1)}' <<<"${RUNS[$i]}")
      echo "### RUN [$k] ${RUNS[$i]}"
      # shellcheck disable=SC2086  # the sweep line is a word list without spaces inside arguments
      python ${RUNS[$i]} --out out/t51
      echo "### EXIT [$k] $name $?"
      echo "T51DONE $name"
    done
  ) > "/content/stream$k.log" 2>&1 &
done
wait
cat /content/stream*.log | grep -v '^{"ep"' > out/t51/t51_sweep_log.txt
grep -h '^{"ep"' /content/stream*.log > out/t51/t51_epochs_log.txt
step sweep done
step waiting for the eval pack
for _ in $(seq 1 360); do [ -f out/t51pack/READY ] && break; sleep 20; done
[ -f out/t51pack/READY ] || { echo PIPEFAIL nopack; exit 1; }
step eval self-test
python train/exp/t51/t51_eval.py --json out/t51/t51_eval_selftest.json --self-test > out/t51/t51_eval_selftest.log 2>&1
tail -n 12 out/t51/t51_eval_selftest.log
step eval
python train/exp/t51/t51_eval.py --json out/t51/t51_eval.json > out/t51/t51_eval.log 2>&1
tail -n 40 out/t51/t51_eval.log
step done
echo PIPEDONE
