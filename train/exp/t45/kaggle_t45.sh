#!/usr/bin/env bash
# T45: private Kaggle kernels (modelled on train/exp/t22b/kaggle_t22b.sh and train/exp/t31/kaggle_t31.sh).
#   bash train/exp/t45/kaggle_t45.sh base V1        # CPU: causal OOF zoo5 base -> zoo5base_v1.{npz,json} (stays on Kaggle)
#   bash train/exp/t45/kaggle_t45.sh cb V1          # CPU: CatBoost member, reads the base kernel's output
#   bash train/exp/t45/kaggle_t45.sh pfn "V1 VM full"  # GPU T4 (internet: pip tabpfn + HF weights): TabPFN member(s)
#   bash train/exp/t45/kaggle_t45.sh pfncpu "V1"    # the same on CPU (fallback when the GPU queue stalls)
#   bash train/exp/t45/kaggle_t45.sh wait <slug>    # wait, then copy json / log / small CB_*, PFN_* npz into out/t45
# Kernels are private; the competition data is attached read-only; nothing is submitted.
# EXTRA env: extra args for the member script (e.g. EXTRA="--vars RH T").  SLUG_SUFFIX: suffix for a rerun.
set -euo pipefail
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
MODE="$1"; ARG="$2"
USER_K=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')
OUTD=train/exp/out/t45
mkdir -p "$OUTD"

if [ "$MODE" = wait ]; then
  K="$USER_K/$ARG"
  work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
  while :; do
    st=$(kaggle kernels status "$K" 2>&1 | tail -1 || true)
    case "$st" in
      *COMPLETE*) break ;;
      *ERROR*|*CANCEL*) echo "$(date -u +%H:%M) $st"; break ;;
    esac
    sleep 60
  done
  echo "$(date -u +%H:%M) $st"
  for i in 1 2 3 4 5; do
    kaggle kernels output "$K" -p "$work" --file-pattern '.*(\.json|\.log|CB_.*\.npz|PFN_.*\.npz)$' >/dev/null 2>&1 && break
    sleep 30
  done
  cp -rn "$work/out/." "$OUTD/" 2>/dev/null || true          # -n: never overwrite an existing file
  cp -n "$work"/*.log "$OUTD/$ARG.log" 2>/dev/null || true
  grep -hE "### |RESULT|DONE|VAL|best_iter|Traceback|Error|PROBE|zones" "$work"/*.log 2>/dev/null | cut -c1-700 | tail -40
  case "$st" in *COMPLETE*) exit 0 ;; *) exit 1 ;; esac
fi

case "$MODE" in
  base) TAGS=$(echo "$ARG" | tr 'A-Z' 'a-z'); SLUG="bh-t45-base-${TAGS}${SLUG_SUFFIX:-}"; GPU=false; SRC="[]" ;;
  cb) TAGS=$(echo "$ARG" | tr 'A-Z' 'a-z'); SLUG="bh-t45-cb-${TAGS}${SLUG_SUFFIX:-}"; GPU=false
      SRC="[\"$USER_K/bh-t45-base-${TAGS}\"]" ;;
  pfn|pfncpu) [ "$MODE" = pfn ] && GPU=true || GPU=false
      SLUG="bh-t45-${MODE}${SLUG_SUFFIX:-}"
      SRC="[$(for c in $ARG; do t=$(echo "$c" | tr 'A-Z' 'a-z'); printf '"%s/bh-t45-base-%s",' "$USER_K" "$t"; done | sed 's/,$//')]" ;;
  *) echo "mode must be base, cb, pfn, pfncpu or wait" >&2; exit 2 ;;
esac
K="$USER_K/$SLUG"
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT

python - "$MODE" "$ARG" "${EXTRA:-}" "$work/runner.py" <<'EOF'
import base64, sys
mode, arg, extra, out = sys.argv[1:]
enc = lambda p: base64.b64encode(open(p, "rb").read()).decode()
files = {p: p for p in ["train/common.py", "train/exp/t29/zoo.py", "train/exp/t45/t45_base.py",
                        "train/exp/t45/t45_feats.py", "train/exp/t45/t45_cb.py", "train/exp/t45/t45_pfn.py"]}
blob = {k: enc(v) for k, v in files.items()}
open(out, "w").write(f'''import base64, glob, os, shlex, subprocess, sys
W = "/kaggle/working/bh"
for k, v in {blob!r}.items():
    os.makedirs(os.path.dirname(f"{{W}}/{{k}}"), exist_ok=True)
    open(f"{{W}}/{{k}}", "wb").write(base64.b64decode(v))
MODE, ARG, EXTRA = {mode!r}, {arg!r}, shlex.split({extra!r})
O = "/kaggle/working/out"
os.makedirs(O, exist_ok=True)
print("cpus", os.cpu_count(), flush=True)
def run(cmd, env=None, check=True):
    print("### RUN", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=W, env=env)
    print("### EXIT", p.returncode, flush=True)
    if p.returncode and check: sys.exit(p.returncode)
    return p.returncode
def base_of(c):
    hits = glob.glob(f"/kaggle/input/**/zoo5base_{{c.lower()}}.npz", recursive=True)
    assert hits, f"no base for {{c}}"
    print("base", c, hits[0], flush=True)
    return hits[0]
def pip_tabpfn():
    for spec in ("tabpfn==2.1.3", "tabpfn==2.0.9"):
        if run([sys.executable, "-m", "pip", "install", "-q", spec], check=False) == 0:
            print("PROBE installed", spec, flush=True)
            return spec
    sys.exit(3)
PROBE = """
import numpy as np, torch, tabpfn
from tabpfn import TabPFNRegressor
r = np.random.default_rng(0); X = r.normal(size=(300, 5)); y = X[:, 0] + 0.1 * r.normal(size=300)
m = TabPFNRegressor(n_estimators=2, random_state=0, device="cuda" if torch.cuda.is_available() else "cpu")
m.fit(X[:200], y[:200]); p = m.predict(X[200:])
print("PROBE tabpfn", tabpfn.__version__, "torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "rmse", float(np.sqrt(((p - y[200:]) ** 2).mean())), flush=True)
"""
if MODE == "base":
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    run([sys.executable, "train/exp/t45/t45_base.py", "--ctx", ARG, "--out", O, "--workers", "4"], env=env)
    if ARG == "full":                      # cheap TabPFN install / weights probe on CPU, failures tolerated
        if run([sys.executable, "-m", "pip", "install", "-q", "tabpfn==2.1.3"], check=False) == 0:
            run([sys.executable, "-c", PROBE], check=False)
elif MODE == "cb":
    import catboost; print("catboost", catboost.__version__, flush=True)
    run([sys.executable, "train/exp/t45/t45_cb.py", "--ctx", ARG, "--base", base_of(ARG), "--out", O] + EXTRA)
else:
    pip_tabpfn()
    run([sys.executable, "-c", PROBE])
    for c in ARG.split():
        run([sys.executable, "train/exp/t45/t45_pfn.py", "--ctx", c, "--base", base_of(c), "--out", O] + EXTRA,
            check=False)
''')
EOF

cat > "$work/kernel-metadata.json" <<EOF
{"id": "$K", "title": "$SLUG", "code_file": "runner.py", "language": "python",
 "kernel_type": "script", "is_private": "true", "enable_gpu": "$GPU", "enable_internet": "true",
 "competition_sources": ["hackathon-ia-pucp-2026"], "dataset_sources": [], "kernel_sources": $SRC}
EOF
if [ "$GPU" = true ]; then kaggle kernels push -p "$work" --accelerator NvidiaTeslaT4; else kaggle kernels push -p "$work"; fi
echo "pushed $K $(date -u +%H:%M)"
