#!/usr/bin/env bash
# RepNet width ablation pipeline (narrow 8,16,32 + wide 32,64,128) on physical GPUs 2 and 3 ONLY,
# followed by 4-emitter offline comparison across all 3 widths (baseline 16,32,64 from formal main_v4 read-only).
# Never sets/overrides formal main_v4; postprocess uses per-width isolated FIX_REVIEW_DIR so shared
# review_zips never gets its formal summary zip overwritten.
set -euo pipefail

cd ~/code/epilepsy
source ~/seizure-env/bin/activate
# Training script uses torch.device(f"cuda:{args.gpu}") directly -> clear inherited CUDA_VISIBLE_DEVICES
# so --gpu 2 and --gpu 3 address physical GPU 2 and GPU 3 unambiguously.
unset CUDA_VISIBLE_DEVICES

LOCK_TRAIN_SHA="f9a9d1cabf339d2b5642fffae0423be1a294b72bb9faffae3da37437a6c6fd53"
EVAL_SHA="f5ac6e48d8146db227adab74e0fee0f1fc67e40636476a69c038f8a7ab8b7eb3"

echo "${LOCK_TRAIN_SHA}  fix_repnet_loso_v4_20261230.py" | sha256sum -c -
echo "${EVAL_SHA}  fix_width_ablation_4emit_eval_20261230.py" | sha256sum -c -

exec 9>/tmp/repnet_width_ablation_20261230.lock
flock -n 9 || { echo "ERROR: another width ablation pipeline holds the lock; refusing duplicate launch."; exit 1; }

ROOT="$HOME/simulation/epilepsy_fix_20261229/repnet_r1_loso/width_ablation_20261230"
MAIN_DIR="$HOME/simulation/epilepsy_fix_20261229/repnet_r1_loso/main_v4"
mkdir -p "$ROOT"

echo "=== PIPELINE START $(date '+%F %T') ==="
echo "[gpus allowed] physical GPU 2 and GPU 3 only:"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv,noheader -i 2,3
echo "[disk free] $(df -h "$HOME/simulation" | tail -n 1)"

python - "$MAIN_DIR" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
fs = sorted((Path(sys.argv[1]) / "folds").glob("*.json"))
v = []
for f in fs:
    d = json.loads(f.read_text())
    if "train_and_eval_seconds" in d and d["train_and_eval_seconds"] is not None:
        v.append(float(d["train_and_eval_seconds"]))
if v:
    m = float(np.mean(v))
    print(f"[baseline ref] main_v4 fold JSONs={len(fs)}, mean train+eval={m:.1f}s/fold -> 50-fold shard baseline estimate ~{m*50/60:.1f} min (narrow faster, wide slower).", flush=True)
else:
    print("[baseline ref] no train_and_eval_seconds field found; continuing.", flush=True)
PY

python - "$MAIN_DIR" <<'PY'
import json, sys
from pathlib import Path
import fix_repnet_loso_v4_20261230 as L
base = json.loads((Path(sys.argv[1]) / "run_config_shard0.json").read_text())["train_config"]
for w in ("8,16,32", "32,64,128"):
    args = L.build_parser().parse_args(["--mode", "train", "--widths", w])
    tc = L._train_config_dict(args)
    diff = sorted(k for k in set(base) | set(tc) if base.get(k) != tc.get(k))
    assert diff == ["widths"], f"Pre-flight FAILED: formal main_v4 differs from parser default beyond widths: {diff}"
print("[pre-flight OK] parser defaults match formal main_v4 train_config on EVERY key except widths (no non-default hidden flags in formal baseline).", flush=True)
PY

run_one_width() {
    local WSTR="$1"
    local DIRNAME="$2"
    local OUT="$ROOT/$DIRNAME"
    if [ -f "$OUT/summary.json" ]; then
        echo "[skip train] $OUT/summary.json already present; will validate below."
        return 0
    fi
    mkdir -p "$OUT"
    echo "=== TRAIN START $WSTR -> $OUT : $(date '+%F %T') ==="
    python -u -B fix_repnet_loso_v4_20261230.py --mode train --widths "$WSTR" --num-shards 2 --shard 0 --gpu 2 --out "$OUT" --resume > "$OUT/train_shard0_gpu2.log" 2>&1 &
    local P0=$!
    python -u -B fix_repnet_loso_v4_20261230.py --mode train --widths "$WSTR" --num-shards 2 --shard 1 --gpu 3 --out "$OUT" --resume > "$OUT/train_shard1_gpu3.log" 2>&1 &
    local P1=$!
    echo "  shard0 PID=$P0 on physical GPU 2 ; shard1 PID=$P1 on physical GPU 3 (each 9 patients / 50 folds)"

    local RC0=0 RC1=0
    wait "$P0" || RC0=$?
    wait "$P1" || RC1=$?
    echo "  shard exit codes for $WSTR: shard0=$RC0 shard1=$RC1 at $(date '+%F %T')"
    if [ "$RC0" -ne 0 ] || [ "$RC1" -ne 0 ]; then
        echo "ERROR: training failed for width $WSTR (RC0=$RC0 RC1=$RC1). Inspect $OUT/train_shard0_gpu2.log and train_shard1_gpu3.log"
        exit 1
    fi

    echo "=== POSTPROCESS AGGREGATION for $WSTR : $(date '+%F %T') ==="
    FIX_REVIEW_DIR="$OUT/review_zips_isolated" python -u -B fix_repnet_loso_v4_20261230.py --mode postprocess --out "$OUT" --gpu 2 > "$OUT/postprocess.log" 2>&1 || {
        echo "ERROR: postprocess failed for $WSTR; see $OUT/postprocess.log"
        exit 1
    }
    echo "  [isolated review] $OUT/review_zips_isolated"
}

validate_width_summary() {
    local DIRNAME="$1"
    local EXPECT_W="$2"
    python - "$ROOT/$DIRNAME" "$EXPECT_W" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
s = json.loads((d / "summary.json").read_text())
exp_w = json.loads(sys.argv[2])
assert int(s["total_folds"]) == 100 and s["allow_partial"] is False and int(s["patient_count"]) == 18, (s["total_folds"], s["allow_partial"])
tcs = [json.loads(f.read_text())["train_config"] for f in sorted(d.glob("run_config_shard*.json"))]
assert len(tcs) == 2 and all(t["widths"] == exp_w for t in tcs), ("widths mismatch in train_config", tcs)
mc = s["systems"]["fixed"]["mmcd_causal_mc"]
print(f"[validated] {d.name}: 100 folds complete, widths={exp_w}, C0@0.5 hits={mc['hits']}/100, AUC causal MMCD={mc['auc_window_oof_fold_macro']:.4f}", flush=True)
PY
}

run_one_width "8,16,32" "w8_16_32"
validate_width_summary "w8_16_32" "[8,16,32]"

run_one_width "32,64,128" "w32_64_128"
validate_width_summary "w32_64_128" "[32,64,128]"

echo "=== WIDTH 4-EMITTER OFFLINE EVAL START $(date '+%F %T') ==="
python -u -B fix_width_ablation_4emit_eval_20261230.py > "$ROOT/width_4emit_eval.log" 2>&1 || {
    echo "ERROR: width 4-emitter eval failed; see $ROOT/width_4emit_eval.log"
    tail -n 30 "$ROOT/width_4emit_eval.log" || true
    exit 1
}
# Mirror eval stdout tables into master log so user sees them without second download
cat "$ROOT/width_4emit_eval.log"
echo "WIDTH_ABLATION_ALL_DONE $(date '+%F %T')"
