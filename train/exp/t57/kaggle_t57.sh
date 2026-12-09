#!/usr/bin/env bash
# T57: C18b (Da for RH/T, Db = dualnet --keep-hours 0,1 for U/V in the half U-Net slot), all compute on PRIVATE Kaggle
# kernels (S25).  This PC only pushes kernels / small private datasets and fetches small files.  Never submits.
#   bash train/exp/t57/kaggle_t57.sh ds                # private dataset bh-t57-dadb: T47Da/T47Db s0,s1 + T51Da s2 val runs
#   bash train/exp/t57/kaggle_t57.sh evalcheck         # CPU kernel bh-t57-evalcheck: t57_eval.py --self-test only
#   bash train/exp/t57/kaggle_t57.sh prelim            # CPU kernel bh-t57-prelim: PRELIMINARY eval with the 2-seed T47 Db
#   bash train/exp/t57/kaggle_t57.sh gpu               # GPU kernel bh-t57-db: T57Db_{v1,vm}_s2 (--light), then the eval
#   bash train/exp/t57/kaggle_t57.sh eval              # CPU kernel bh-t57-eval: the eval on bh-t57-db's outputs
#   bash train/exp/t57/kaggle_t57.sh dbfull            # GPU kernel bh-t57-dbfull: T57Db_full_s{0,1,2} (--split full)
#   bash train/exp/t57/kaggle_t57.sh build             # CPU kernel bh-t57-build: C17b + C18a rebuild, C18b
#   bash train/exp/t57/kaggle_t57.sh status <slug>
#   bash train/exp/t57/kaggle_t57.sh fetch <slug> [pattern]   # into train/exp/t57/out/<slug>/ (default: json/log/txt)
# train/exp/t46/dualnet.py is uploaded byte for byte (sha256 21fbdd4a..., the T47 version); it is never edited.
set -euo pipefail
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
MODE="$1"; shift || true
USER_K=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')
DUALNET_SHA=21fbdd4acbaa6000a5e77e7af933417446508c2e4d54de2c6f7da13b99fbf72b

if [ "$MODE" = status ]; then
  kaggle kernels status "$USER_K/$1" 2>&1 | tail -1; exit 0
fi
if [ "$MODE" = fetch ]; then
  K="$USER_K/$1"; PAT="${2:-.*(\.json|\.log|\.txt)$}"; DEST="train/exp/t57/out/$1"
  mkdir -p "$DEST"
  work=$(mktemp -d); trap 'rm -rf "$work"' EXIT          # /tmp is RAM-backed: removed on exit
  for i in 1 2 3; do
    timeout 300 kaggle kernels output "$K" -p "$work" --file-pattern "$PAT" >/dev/null 2>&1 && break
    sleep 15
  done
  cp -r "$work/." "$DEST/"
  find "$DEST" -type f | head -60
  exit 0
fi

work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
echo "$DUALNET_SHA  train/exp/t46/dualnet.py" | sha256sum -c -

if [ "$MODE" = ds ]; then
  mkdir "$work/p"
  for f in v1 vm; do
    for k in 0 1; do
      for y in Da Db; do cp train/exp/out/t46/T47${y}_${f}_s${k}{.json,_val_scored.npy} "$work/p/"; done
    done
    cp train/exp/out/t51/T51Da_${f}_s2{.json,_val_scored.npy} "$work/p/"
  done
  cat > "$work/p/dataset-metadata.json" <<J
{"title": "bh-t57-dadb", "id": "$USER_K/bh-t57-dadb", "licenses": [{"name": "unknown"}], "isPrivate": true}
J
  du -sh "$work/p"; sha256sum "$work"/p/*.npy
  for i in 1 2 3; do
    timeout 900 kaggle datasets create -p "$work/p" --dir-mode skip && break
    echo "retry $i"; sleep 30
  done
  echo "UPLOADDONE $(date -u +%H:%M)"
  exit 0
fi

SCRIPT=""
FILES="train/common.py train/exp/t25/fitter.py train/exp/t46/dualnet.py train/exp/t57/t57_eval.py"
DS="[\"$USER_K/bh-t55-pack\",\"$USER_K/bh-t57-dadb\"]"; SRC="[]"
case "$MODE" in
  evalcheck) SLUG=bh-t57-evalcheck; GPU=false ;;
  prelim)    SLUG=bh-t57-prelim; GPU=false ;;
  gpu)       SLUG=bh-t57-db; GPU=true ;;
  eval)      SLUG=bh-t57-eval; GPU=false; SRC="[\"$USER_K/bh-t57-db\"]" ;;
  dbfull)    SLUG=bh-t57-dbfull; GPU=true; FILES="train/common.py train/exp/t46/dualnet.py"; DS="[]" ;;
  build)
    SLUG=bh-t57-build; GPU=false; SCRIPT=train/exp/t57/t57_build.py
    FILES="train/common.py train/exp/unet.py train/exp/t8_eval.py train/exp/t12_pca.py train/exp/fam2/fam_b.py
           train/exp/t29/zoo.py train/exp/t25/h00.py train/exp/t41/zoo5_full.py train/exp/t22b/t22b_lgb.py
           train/exp/t23/ridge_oof.py train/nb/bh_repro.py models/manifest.json train/submission_notebook.ipynb
           train/exp/t52/t52_build.py $SCRIPT"
    DS="[\"$USER_K/bh-weights\",\"$USER_K/bh-t52-c17bref\"]"
    SRC="[\"$USER_K/bh-t22b-full\",\"$USER_K/bh-t52-da\",\"$USER_K/bh-t57-dbfull\",\"$USER_K/bh-t52-build\"]" ;;
  *) echo "mode: ds | evalcheck | prelim | gpu | eval | dbfull | build | status <slug> | fetch <slug> [pattern]" >&2; exit 2 ;;
esac
K="$USER_K/$SLUG"
sha256sum $FILES

python - "$MODE" "$SCRIPT" "$work/runner.py" $FILES <<'EOF'
import base64, hashlib, sys
mode, script, out, *files = sys.argv[1:]
blob = {f: base64.b64encode(open(f, "rb").read()).decode() for f in files}
sha = {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}
head = f'''import base64, glob, hashlib, os, subprocess, sys, threading, time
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
MODE, SCRIPT = {mode!r}, {script!r}
print("start", time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "UTC | cpus", os.cpu_count(), "| mode", MODE, flush=True)

def find_dir(name, what):
    hits = sorted(glob.glob(f"/kaggle/input/**/{{name}}", recursive=True))
    assert hits, f"{{what}} not attached ({{name}})"
    return os.path.dirname(hits[0])

def train(jobs):
    import torch
    subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
    ngpu = torch.cuda.device_count()
    assert ngpu >= 1, "no GPU"
    rc = {{}}
    def run(i, name, args):
        cmd = [sys.executable, "train/exp/t46/dualnet.py", "--name", name, "--out", O] + args
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % ngpu))
        t = time.time()
        print("### RUN", f"gpu{{i % ngpu}}", " ".join(cmd[1:]), flush=True)
        with open(f"{{O}}/{{name}}.log", "w") as lf:
            p = subprocess.run(cmd, cwd=W, env=env, stdout=lf, stderr=subprocess.STDOUT)
        rc[name] = p.returncode
        tail = [l for l in open(f"{{O}}/{{name}}.log") if l.startswith(("params", "RESULT", "Traceback")) or "Error" in l]
        print("### DONE", name, "exit", p.returncode, f"{{(time.time() - t) / 60:.1f}} min", "".join(tail)[-2000:], flush=True)
    ts = [threading.Thread(target=run, args=(i, n, ar)) for i, (n, ar) in enumerate(jobs)]
    [t.start() for t in ts]; [t.join() for t in ts]
    print("RUNS", rc, f"wall {{(time.time() - T0) / 60:.1f}} min", flush=True)
    return rc
'''
body = '''
def ev(js, extra, newdb):
    cmd = [sys.executable, "train/exp/t57/t57_eval.py", "--json", f"{O}/{js}.json", "--pack", PACK, "--dadb", DADB,
           "--newdb", newdb] + extra
    print("### EVAL", " ".join(cmd[1:]), flush=True)
    with open(f"{O}/{js}.log", "w") as lf:
        p = subprocess.run(cmd, cwd=W, stdout=lf, stderr=subprocess.STDOUT)
    print(open(f"{O}/{js}.log").read()[-9000:], flush=True)
    print("### EVAL EXIT", js, p.returncode, flush=True)
    return p.returncode

if MODE in ("evalcheck", "prelim", "gpu", "eval"):
    PACK = find_dir("pack_V1.npz", "bh-t55-pack")
    DADB = find_dir("T47Db_v1_s0_val_scored.npy", "bh-t57-dadb")
if MODE == "evalcheck":
    sys.exit(ev("t57_eval_selftest", ["--self-test"], "/nonexistent"))
if MODE == "prelim":
    sys.exit(ev("t57_eval_prelim2seed", ["--db-seeds", "0,1"], "/nonexistent"))
if MODE == "eval":
    NEW = find_dir("T57Db_v1_s2_val_scored.npy", "bh-t57-db outputs")
    r1 = ev("t57_eval_selftest", ["--self-test"], NEW)
    sys.exit(max(r1, ev("t57_eval", [], NEW)))
if MODE == "gpu":
    rc = train([(f"T57Db_{f.lower()}_s2", ["--split", f, "--seed", "2", "--keep-hours", "0,1", "--light"])
                for f in ("V1", "VM")])
    assert not any(rc.values()), rc
    r1 = ev("t57_eval_selftest", ["--self-test"], O)
    r2 = ev("t57_eval", [], O)
    print("ALL", rc, "eval", r1, r2, f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
    sys.exit(0)        # the runs succeeded; an eval failure is in the log and re-runnable with `eval`
if MODE == "dbfull":
    rc = train([(f"T57Db_full_s{s}", ["--split", "full", "--seed", str(s), "--keep-hours", "0,1"]) for s in (0, 1, 2)])
    sys.exit(max(rc.values()))
if MODE == "build":
    env = dict(os.environ, BH_MODE="predict", BH_TARGET="C17b", BH_SMOKE="0", BH_OUT="/kaggle/working/nbout")
    cmd = [sys.executable, os.path.join(W, SCRIPT), "--out", O]
    print("### RUN", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd="/kaggle/working", env=env)
    print("### EXIT", p.returncode, f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
    sys.exit(p.returncode)
'''
open(out, "w").write(head + body)
EOF

cat > "$work/kernel-metadata.json" <<EOF
{"id": "$K", "title": "$SLUG", "code_file": "runner.py", "language": "python",
 "kernel_type": "script", "is_private": "true", "enable_gpu": "$GPU", "enable_internet": "false",
 "competition_sources": ["hackathon-ia-pucp-2026"], "dataset_sources": $DS, "kernel_sources": $SRC}
EOF
if [ "$GPU" = true ]; then
  timeout 600 kaggle kernels push -p "$work" --accelerator NvidiaTeslaT4
else
  timeout 600 kaggle kernels push -p "$work"
fi
echo "pushed $K $(date -u +%H:%M)"
