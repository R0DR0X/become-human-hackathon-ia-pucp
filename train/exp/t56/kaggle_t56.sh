#!/usr/bin/env bash
# T56: wider Da (10 seeds) + snapshot readout, all on PRIVATE Kaggle kernels (S25).  This PC only pushes kernels, uploads
# one small private dataset and fetches small result files.  Nothing is ever submitted.
#   bash train/exp/t56/kaggle_t56.sh da3              # private dataset bh-t56-da3: the C18a analog's 3 Da runs per fold
#                                                     #   (out/t46/T47Da_<f>_s0, _s1, out/t51/T51Da_<f>_s2; json + npy)
#   bash train/exp/t56/kaggle_t56.sh smoke            # CPU kernel bh-t56-smoke: check56.py + tiny runs + eval self-test/smoke
#   bash train/exp/t56/kaggle_t56.sh gpu              # GPU kernel bh-t56 (T4 x2): dualnet56 --single-head --ema-extra
#                                                     #   0.998,0.9995, seeds 0-9 x V1/VM (2 processes per GPU), then eval
#   bash train/exp/t56/kaggle_t56.sh eval             # CPU kernel bh-t56-eval: re-run the eval on bh-t56's outputs
#   bash train/exp/t56/kaggle_t56.sh full [seeds]     # GPU kernel bh-t56-full: --split full, default seeds 3-9
#   bash train/exp/t56/kaggle_t56.sh build [--smoke] [da10|s10]  # CPU kernel bh-t56-build[-smoke]: C17b + C18a rebuilt, C18c
#   bash train/exp/t56/kaggle_t56.sh status <slug>
#   bash train/exp/t56/kaggle_t56.sh fetch <slug> [pattern]   # into train/exp/t56/out/<slug>/ (default: json/log/txt)
set -euo pipefail
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
MODE="$1"; shift || true
USER_K=$(kaggle config view 2>/dev/null | awk '/username/{print $3}')
[ -n "$USER_K" ] || { echo "no kaggle user" >&2; exit 2; }

if [ "$MODE" = status ]; then
  kaggle kernels status "$USER_K/$1" 2>&1 | tail -1; exit 0
fi
if [ "$MODE" = fetch ]; then
  K="$USER_K/$1"; PAT="${2:-.*(\.json|\.log|\.txt)$}"; DEST="train/exp/t56/out/$1"
  mkdir -p "$DEST"
  work=$(mktemp -d); trap 'rm -rf "$work"' EXIT          # /tmp is RAM-backed: removed on exit
  for i in 1 2 3; do
    timeout 300 kaggle kernels output "$K" -p "$work" --file-pattern "$PAT" >/dev/null 2>&1 && break
    sleep 15
  done
  cp -r "$work/." "$DEST/"
  find "$DEST" -type f | head -80
  exit 0
fi

work=$(mktemp -d); trap 'rm -rf "$work"' EXIT

if [ "$MODE" = da3 ]; then
  mkdir "$work/p"
  for f in v1 vm; do
    for s in 0 1; do cp train/exp/out/t46/T47Da_${f}_s$s.json train/exp/out/t46/T47Da_${f}_s${s}_val_scored.npy "$work/p/"; done
    cp train/exp/out/t51/T51Da_${f}_s2.json train/exp/out/t51/T51Da_${f}_s2_val_scored.npy "$work/p/"
  done
  cat > "$work/p/dataset-metadata.json" <<EOF
{"title": "bh-t56-da3", "id": "$USER_K/bh-t56-da3", "licenses": [{"name": "unknown"}], "isPrivate": true}
EOF
  (cd "$work/p" && sha256sum *.npy *.json | tee ../sha.txt)
  du -sh "$work/p"
  for i in 1 2 3; do
    timeout 580 kaggle datasets create -p "$work/p" --dir-mode skip && break
    echo "retry $i"; sleep 20
  done
  echo "created $USER_K/bh-t56-da3 $(date -u +%H:%M)"
  exit 0
fi

SEEDS=""; SMOKE=0
FILES="train/common.py train/exp/t25/fitter.py train/exp/t46/dualnet.py train/exp/t56/dualnet56.py
       train/exp/t56/check56.py train/exp/t56/t56_eval.py"
DS="[\"$USER_K/bh-t55-pack\",\"$USER_K/bh-t56-da3\"]"; SRC="[]"
case "$MODE" in
  smoke) SLUG=bh-t56-smoke; GPU=false ;;
  gpu)   SLUG=bh-t56; GPU=true ;;
  eval)  SLUG=bh-t56-eval; GPU=false; SRC="[\"$USER_K/bh-t56\"]" ;;
  full)  SLUG=bh-t56-full; GPU=true; SEEDS="${1:-3,4,5,6,7,8,9}"; DS="[]"
         FILES="train/common.py train/exp/t56/dualnet56.py" ;;
  build)
    SEEDS=da10                                          # build: SEEDS carries the variant (da10 | s10)
    for x in "$@"; do case "$x" in --smoke) SMOKE=1 ;; da10|s10) SEEDS="$x" ;; esac; done
    SLUG="bh-t56-build$([ $SMOKE = 1 ] && echo -smoke || true)"; GPU=false
    FILES="train/common.py train/exp/unet.py train/exp/t8_eval.py train/exp/t12_pca.py train/exp/fam2/fam_b.py
           train/exp/t29/zoo.py train/exp/t25/h00.py train/exp/t41/zoo5_full.py train/exp/t22b/t22b_lgb.py
           train/exp/t23/ridge_oof.py train/nb/bh_repro.py models/manifest.json train/submission_notebook.ipynb
           train/exp/t56/t56_build.py"
    DS="[\"$USER_K/bh-weights\",\"$USER_K/bh-t52-c17bref\"]"
    SRC="[\"$USER_K/bh-t22b-full\",\"$USER_K/bh-t52-da\",\"$USER_K/bh-t52-build\",\"$USER_K/bh-t56-full\"]"
    [ $SMOKE = 1 ] && SRC="[\"$USER_K/bh-t22b-full\",\"$USER_K/bh-t52-da\",\"$USER_K/bh-t52-build\"]"
    ;;
  *) echo "mode: da3 | smoke | gpu | eval | full [seeds] | build [--smoke] | status <slug> | fetch <slug> [pattern]" >&2
     exit 2 ;;
esac
K="$USER_K/$SLUG"
sha256sum $FILES

python - "$MODE" "$SEEDS" "$SMOKE" "$work/runner.py" $FILES <<'EOF'
import base64, hashlib, sys
mode, seeds, smoke, out, *files = sys.argv[1:]
blob = {f: base64.b64encode(open(f, "rb").read()).decode() for f in files}
sha = {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}
head = f'''import base64, glob, hashlib, os, queue, subprocess, sys, threading, time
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
MODE, SEEDS, SMOKE = {mode!r}, {seeds!r}, {smoke!r}
print("start", time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "UTC | cpus", os.cpu_count(), "| mode", MODE, flush=True)

def pack_dirs():
    p = glob.glob("/kaggle/input/**/pack_V1.npz", recursive=True)
    d3 = glob.glob("/kaggle/input/**/T47Da_v1_s0.json", recursive=True)
    assert p and d3, ("bh-t55-pack / bh-t56-da3 not attached", p, d3)
    return os.path.dirname(p[0]), os.path.dirname(d3[0])

def ev(js, extra, outd):
    pack, da3 = pack_dirs()
    cmd = [sys.executable, "train/exp/t56/t56_eval.py", "--json", f"{{O}}/{{js}}.json", "--outd", outd, "--pack", pack,
           "--da3", da3] + extra
    print("### EVAL", " ".join(cmd[1:]), flush=True)
    with open(f"{{O}}/{{js}}.log", "w") as lf:
        p = subprocess.run(cmd, cwd=W, stdout=lf, stderr=subprocess.STDOUT)
    print(open(f"{{O}}/{{js}}.log").read()[-12000:], flush=True)
    print("### EVAL EXIT", js, p.returncode, flush=True)
    return p.returncode

def sweep(jobs, nw, gpu, extra):
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    rc = {{}}
    ngpu = max(1, nw // 2)
    def worker(w):
        while True:
            try:
                split, s = q.get_nowait()
            except queue.Empty:
                return
            name = f"T56Da_{{split.lower()}}_s{{s}}"
            cmd = [sys.executable, "train/exp/t56/dualnet56.py", "--name", name, "--split", split, "--seed", str(s),
                   "--single-head", "--ema-extra", "0.998,0.9995", "--out", O] + extra + ([] if split == "full" else ["--light"])
            env = dict(os.environ, OMP_NUM_THREADS="2")
            if gpu:
                env["CUDA_VISIBLE_DEVICES"] = str(w % ngpu)
            t = time.time()
            print("### RUN", f"w{{w}}", " ".join(cmd[1:]), flush=True)
            with open(f"{{O}}/{{name}}.log", "w") as lf:
                p = subprocess.run(cmd, cwd=W, env=env, stdout=lf, stderr=subprocess.STDOUT)
            rc[name] = p.returncode
            tail = [l for l in open(f"{{O}}/{{name}}.log") if l.startswith(("params", "RESULT", "SNAP", "Traceback")) or "Error" in l]
            print("### DONE", name, "exit", p.returncode, f"{{(time.time() - t) / 60:.1f}} min", "".join(tail)[-2500:], flush=True)
    ts = [threading.Thread(target=worker, args=(w,)) for w in range(nw)]
    [t.start() for t in ts]; [t.join() for t in ts]
    print("RUNS", rc, f"wall {{(time.time() - T0) / 60:.1f}} min", flush=True)
    return rc
'''
body = '''
if MODE == "smoke":
    p = subprocess.run([sys.executable, "train/exp/t56/check56.py", "--work", "/kaggle/working/c56", "--json",
                        f"{O}/check56.json"], cwd=W)
    r0 = p.returncode
    print("### CHECK56 EXIT", r0, f"{(time.time() - T0) / 60:.1f} min", flush=True)
    subprocess.run("rm -rf /kaggle/working/c56", shell=True)
    rc = sweep([(f, s) for f in ("V1", "VM") for s in (0, 1, 2, 3)], 2, False,
               ["--max-train", "64", "--epochs", "1"])
    r1 = ev("t56_eval_selftest", ["--self-test", "--smoke", "--seeds", "0,1,2,3"], O)
    r2 = ev("t56_eval_smoke", ["--smoke", "--seeds", "0,1,2,3"], O)
    print("ALL check56", r0, "runs", rc, "eval", r1, r2, f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
    sys.exit(max([r0, r1, r2] + list(rc.values())))

if MODE == "eval":
    src = glob.glob("/kaggle/input/**/T56Da_v1_s9.json", recursive=True)
    assert src, "bh-t56 outputs not attached"
    outd = os.path.dirname(src[0])
    r1 = ev("t56_eval_selftest", ["--self-test"], outd)
    r2 = ev("t56_eval", [], outd)
    sys.exit(max(r1, r2))

import torch
subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
ngpu = torch.cuda.device_count()
assert ngpu >= 1, "no GPU"
if MODE == "gpu":
    jobs = [(f, s) for f in ("V1", "VM") for s in range(10)]           # V1 (longest) first
    rc = sweep(jobs, 2 * ngpu, True, [])
    r1 = ev("t56_eval_selftest", ["--self-test"], O)
    r2 = ev("t56_eval", [], O)
    print("ALL", rc, "eval", r1, r2, f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
    sys.exit(max(list(rc.values()) + [r1, r2]))
if MODE == "full":
    jobs = [("full", int(s)) for s in SEEDS.split(",")]
    rc = sweep(jobs, 2 * ngpu, True, [])
    print("ALL", rc, f"wall {(time.time() - T0) / 60:.1f} min", flush=True)
    sys.exit(max(rc.values()))
'''
if mode == "build":
    body = f'''
env = dict(os.environ, BH_MODE="predict", BH_TARGET="C17b", BH_SMOKE="{smoke}", BH_OUT="/kaggle/working/nbout")
cmd = [sys.executable, os.path.join(W, "train/exp/t56/t56_build.py"), "--out", O, "--variant", "{seeds}"] + (["--smoke"] if "{smoke}" == "1" else [])
print("### RUN", " ".join(cmd), flush=True)
p = subprocess.run(cmd, cwd="/kaggle/working", env=env)
print("### EXIT", p.returncode, f"wall {{(time.time() - T0) / 60:.1f}} min", flush=True)
sys.exit(p.returncode)
'''
open(out, "w").write(head + body)
EOF

cat > "$work/kernel-metadata.json" <<EOF
{"id": "$K", "title": "$SLUG", "code_file": "runner.py", "language": "python",
 "kernel_type": "script", "is_private": "true", "enable_gpu": "$GPU", "enable_internet": "false",
 "competition_sources": ["hackathon-ia-pucp-2026"], "dataset_sources": $DS, "kernel_sources": $SRC}
EOF
python -c "import ast,sys; ast.parse(open('$work/runner.py').read()); print('runner.py parses')"
if [ "${DRY:-0}" = 1 ]; then                          # DRY=1: build and parse the runner only, no push
  grep -v '^    open(f"{W}/{k}", "wb")' "$work/runner.py" | sed -n '/^O = /,$p' | head -150; cat "$work/kernel-metadata.json"; exit 0
fi
if [ "$GPU" = true ]; then
  timeout 580 kaggle kernels push -p "$work" --accelerator NvidiaTeslaT4
else
  timeout 580 kaggle kernels push -p "$work"
fi
echo "pushed $K $(date -u +%H:%M)"
