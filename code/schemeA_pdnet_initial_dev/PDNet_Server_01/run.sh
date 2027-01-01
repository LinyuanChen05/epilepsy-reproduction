#!/usr/bin/env bash
# Run with bash. The original scripts and experiment directories are read-only inputs.
set -eo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$here"
source "$HOME/seizure-env/bin/activate"
set -u
base="$HOME/simulation/epilepsy_repro_full"
out="$base/pdnet_prediction_01"
action=${1:-help}
gpu=${GPU:-2}
case "$action" in
    start|resume|smoke|audit)
        test -d "$base/pdnet" || { echo "Missing cache: $base/pdnet"; exit 1; }
        mkdir -p "$out"
        args=(python -u pdnet_prediction.py --root "$base/pdnet" --batch-size 128 --weighting balanced)
        if [[ "$action" == audit ]]; then
            dir=$(mktemp -d "$out/audit_XXXXXX")
            echo "Audit directory: $dir"
            exec "${args[@]}" --patients all --audit --out "$dir"
        fi
        export CUDA_VISIBLE_DEVICES="$gpu"
        python -c 'import torch,sys; sys.exit("CUDA unavailable. Check GPU number and environment.") if not torch.cuda.is_available() else print("GPU:",torch.cuda.get_device_name(0))'
        if [[ "$action" == smoke ]]; then
            dir=$(mktemp -d "$out/smoke_XXXXXX")
            echo "Test directory: $dir"
            exec "${args[@]}" --patients chb01 --epochs 2 --max-folds 1 --out "$dir"
        fi
        command -v flock >/dev/null || { echo "Linux flock is required."; exit 1; }
        args+=(--patients all --epochs 30 --out "$out/full")
        if [[ "$action" == start ]]; then
            mkdir "$out/full" || { echo "Existing run preserved. To continue it, use bash run.sh resume."; exit 1; }
        else
            [[ -f "$out/full/config.json" ]] || { echo "No existing config to resume."; exit 1; }
            args+=(--resume)
        fi
        exec 9>>"$out/training.lock"
        flock -n 9 || { echo "Already running."; exit 1; }
        nohup "${args[@]}" >>"$out/train.log" 2>&1 </dev/null &
        echo "PID=$!  GPU=$gpu  log=$out/train.log"
        ;;
    log) exec tail -n 40 -f "$out/train.log" ;;
    summary|repnet|replay|legacy)
        case "$action" in
            summary) args=(pdnet --root "$out/full") ;;
            repnet) args=(repnet --root "$base/repnet_patient_runs") ;;
            replay) args=(repnet --root "$base/repnet_patient_runs" --threshold 0.10) ;;
            legacy) args=(legacy --root "$base/pdnet_runs") ;;
        esac
        mkdir -p "$out/reports"
        exec python eeg_summary.py "${args[@]}" --save "$out/reports/${action}_$(date +%Y%m%d_%H%M%S)_$$.json"
        ;;
    *) echo 'Usage: bash run.sh {audit|smoke|start|resume|log|summary|repnet|replay|legacy}'; exit 2 ;;
esac
