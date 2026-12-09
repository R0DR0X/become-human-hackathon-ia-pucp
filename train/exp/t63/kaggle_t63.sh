#!/usr/bin/env bash
# T63: private Kaggle CPU kernels (pattern of train/exp/t62/kaggle_t62.sh).  All compute on Kaggle (S25); this PC only
# pushes kernels and fetches small files and zips.  Nothing is ever submitted.
#   bash train/exp/t63/kaggle_t63.sh probes                     # bh-t63-probes : C19 rebuild check + 8 probe zips
#   LAM="RH=a,T=b,U=c,V=d" bash train/exp/t63/kaggle_t63.sh combo   # bh-t63-combo : C19m = C19 + sum_v lam_v D_v
#   bash train/exp/t63/kaggle_t63.sh status <slug>
#   bash train/exp/t63/kaggle_t63.sh fetch <slug> [pattern]     # into train/exp/t63/out/<slug>/ (default json/log/txt)
set -euo pipefail
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
MODE="$1"
USER_K=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')

if [ "$MODE" = status ]; then
  timeout 120 kaggle kernels status "$USER_K/$2" 2>&1 | tail -1; exit 0
fi
if [ "$MODE" = fetch ]; then
  K="$USER_K/$2"; PAT="${3:-.*(\.json|\.log|\.txt)$}"; DEST="train/exp/t63/out/$2"
  mkdir -p "$DEST"
  work=$(mktemp -d); trap 'rm -rf "$work"' EXIT          # /tmp is RAM-backed: removed on exit
  for i in 1 2 3; do
    timeout 500 kaggle kernels output "$K" -p "$work" --file-pattern "$PAT" > "$work/.fetch.err" 2>&1 && break
    tail -2 "$work/.fetch.err" >&2; sleep 20
  done
  rm -rf "$work/bh" "$work/.fetch.err"                     # the shipped code copy is not needed
  cp -r "$work/." "$DEST/"
  find "$DEST" -type f | head -40
  grep -hE "^\[|Traceback|Error|DONE|### " "$work"/*.log 2>/dev/null | cut -c1-1200 | tail -40
  exit 0
fi

SCRIPT=train/exp/t63/t63_build.py
FILES="train/common.py train/nb/bh_repro.py $SCRIPT"
SRC="[\"$USER_K/bh-t62-build\"]"
case "$MODE" in
  probes) EXTRA="" ;;
  combo)  [ -n "${LAM:-}" ] || { echo "combo needs LAM=\"RH=a,T=b,U=c,V=d\"" >&2; exit 2; }
          EXTRA="--lam $LAM" ;;
  *) echo "mode: probes | combo | status <slug> | fetch <slug> [pattern]" >&2; exit 2 ;;
esac
SLUG="bh-t63-$MODE"
K="$USER_K/$SLUG"
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT

python - "$SCRIPT" "$EXTRA" "$work/runner.py" $FILES <<'PY'
import base64, hashlib, sys
script, extra, out, *files = sys.argv[1:]
blob = {f: base64.b64encode(open(f, "rb").read()).decode() for f in files}
sha = {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}
open(out, "w").write(f'''import base64, hashlib, os, shlex, subprocess, sys, time
W = "/kaggle/working/bh"
for k, v in {blob!r}.items():
    os.makedirs(os.path.dirname(f"{{W}}/{{k}}"), exist_ok=True)
    open(f"{{W}}/{{k}}", "wb").write(base64.b64decode(v))
SHA = {sha!r}
for k, v in SHA.items():
    assert hashlib.sha256(open(f"{{W}}/{{k}}", "rb").read()).hexdigest() == v, k
print("code files", {{k: v[:12] for k, v in SHA.items()}}, flush=True)
O = "/kaggle/working/out"
os.makedirs(O, exist_ok=True)
T0 = time.time()
print("start", time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "UTC | cpus", os.cpu_count(), flush=True)
cmd = [sys.executable, os.path.join(W, {script!r}), "--out", O] + shlex.split({extra!r})
print("### RUN", " ".join(cmd), flush=True)
p = subprocess.run(cmd, cwd=W)
print("### EXIT", p.returncode, f"wall {{(time.time() - T0) / 60:.1f}} min", flush=True)
sys.exit(p.returncode)
''')
PY

cat > "$work/kernel-metadata.json" <<J
{"id": "$K", "title": "$SLUG", "code_file": "runner.py", "language": "python",
 "kernel_type": "script", "is_private": "true", "enable_gpu": "false", "enable_internet": "false",
 "competition_sources": ["hackathon-ia-pucp-2026"], "dataset_sources": [], "kernel_sources": $SRC}
J
timeout 600 kaggle kernels push -p "$work"
echo "pushed $K $(date -u +%H:%M)"
