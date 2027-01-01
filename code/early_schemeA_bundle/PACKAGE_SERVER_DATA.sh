#!/usr/bin/env bash
set -euo pipefail

OUT="${HOME}/epilepsy_delivery"
ROOT="${HOME}/simulation/epilepsy_repro_full"
mkdir -p "${OUT}"

if [ ! -d "${ROOT}" ]; then
  echo "missing: ${ROOT}" >&2
  exit 1
fi

echo "[1/4] packaging results/probabilities/JSON"
tar -czf "${OUT}/epilepsy_results_and_probs.tar.gz" \
  -C "${HOME}/simulation" \
  --exclude='*.npy' --exclude='*.pt' --exclude='*.pth' \
  epilepsy_repro_full

echo "[2/4] packaging all simulation data and checkpoints"
tar -czf "${OUT}/epilepsy_repro_full_all.tar.gz" \
  -C "${HOME}/simulation" epilepsy_repro_full

if [ -d "${HOME}/chb-mit" ]; then
  echo "[3/4] packaging raw CHB-MIT data"
  tar -czf "${OUT}/chb_mit_raw.tar.gz" -C "${HOME}" chb-mit
else
  echo "[3/4] skip raw data: ${HOME}/chb-mit not found"
fi

if [ -d "${HOME}/code/epilepsy" ]; then
  echo "[4/4] packaging server code"
  tar -czf "${OUT}/epilepsy_code_server.tar.gz" -C "${HOME}/code" epilepsy
else
  echo "[4/4] skip server code: ${HOME}/code/epilepsy not found"
fi

ls -lh "${OUT}"
