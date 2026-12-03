#!/usr/bin/env bash
# T92, runs ON the Colab VM (cwd /content/bh), detached by colab_t92.sh (pattern of train/exp/t51/vm_pipeline.sh):
# the T92 runs of t92_runs.py in NS streams on the one T4, then a tarball of out/t92 for the fetch.
#   bash train/exp/t92/vm_t92.sh val|full <NS>
#     val : {V1, VM} x {P, UL} x seeds 0-2 (12 runs, --light; P and UL of the same seed/fold run side by side)
#     full: UL --split full, seeds 0-5 (test predictions and weights)
cd /content/bh || exit 1
MODE="$1"; NS="${2:-2}"
mkdir -p out/t92
step() { echo "=== $(date -u +%H:%M:%S) $*"; }
step "runs ($MODE, $NS streams)"
T92MODE="$MODE" python - > /content/t92_runs.txt <<'PY' || { echo PIPEFAIL runs; exit 1; }
import os, sys
sys.path.insert(0, "train/exp/t92")
from t92_runs import UNET_FLAGS, CONFIGS, SEEDS, FULL_SEEDS, FOLDS, run_name
if os.environ["T92MODE"] == "val":
    jobs = [(c, f, s) for f in FOLDS for s in SEEDS for c in CONFIGS]
else:
    jobs = [("UL", "full", s) for s in FULL_SEEDS]
for c, f, s in jobs:
    print(" ".join(["--name", run_name(c, f, s), "--split", f, "--seed", str(s)] + UNET_FLAGS + CONFIGS[c]
                   + ([] if f == "full" else ["--light"])))
PY
mapfile -t RUNS < /content/t92_runs.txt
echo "${#RUNS[@]} runs"
for ((k = 0; k < NS; k++)); do
  (
    for ((i = k; i < ${#RUNS[@]}; i += NS)); do
      name=$(awk '{for (j = 1; j < NF; j++) if ($j == "--name") print $(j + 1)}' <<<"${RUNS[$i]}")
      echo "### RUN [$k] $(date -u +%H:%M:%S) ${RUNS[$i]}"
      # shellcheck disable=SC2086  # the run line is a word list without spaces inside arguments
      python train/exp/t92/unet92.py ${RUNS[$i]} --out out/t92 > "out/t92/$name.log" 2>&1
      echo "### EXIT [$k] $(date -u +%H:%M:%S) $name $?"
      grep -h -E "^RESULT|Traceback|Error" "out/t92/$name.log" | cut -c1-400
      echo "T92DONE $name"
    done
  ) > "/content/stream$k.log" 2>&1 &
done
wait
cat /content/stream*.log > "out/t92/t92_colab_${MODE}_streams.txt"
step "runs done"
if [ "$MODE" = val ]; then
  tar czf /content/t92_out.tgz out/t92/*.json out/t92/*_val.npy out/t92/*.log out/t92/*.txt || { echo PIPEFAIL tar; exit 1; }
else
  tar czf /content/t92_out.tgz out/t92/*.json out/t92/*_test.npy out/t92/*.pt out/t92/*.log out/t92/*.txt \
    || { echo PIPEFAIL tar; exit 1; }
fi
ls -la /content/t92_out.tgz
step done
echo PIPEDONE
