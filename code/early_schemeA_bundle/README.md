# Epilepsy Warning BCI: Code and Result Bundle

This bundle contains all Python code, command inventory, deployment utilities, and the English midterm-summary LaTeX source for the course project.

## Directory layout

```text
epilepsy_project_bundle/
├── README.md
├── CODE_AND_RESULTS.md
├── DATA_MANIFEST.md
├── PACKAGE_SERVER_DATA.sh
├── requirements.txt
├── ALL_COMMANDS.md
├── repro_data.py
├── repnet_full.py
├── repnet_strict_causal.py
├── repnet_infer_causal.py
├── repnet_deploy_causal.py
├── repro_data_nofilter.py
├── repnet_patch.py
├── repnet_train_final.py
├── repnet_infer.py
├── repnet_deploy.py
├── sweep_repnet.py
├── pdnet_full.py
├── sweep_pdnet.py
├── summarize_det_far.py
├── two_stage_eval.py
├── two_stage_adaptive.py
├── two_stage_fallback.py
├── pdnet_native_two_stage.py
├── pdnet_paper_two_stage.py
├── pdnet_two_stage_repro.py
├── pdnet_gate_e2e.py
├── random_predictor_baseline.py
├── train_gate.py
├── calibrate_pdnet.py
├── pdnet_context_head.py
├── repnet_ewc_meta.py
├── repnet_meta.py
├── repnet_meta_event.py
├── pdnet_meta.py
├── pdnet_temporal.py
├── pdnet_anomaly.py
├── legacy/
│   ├── data.py
│   ├── train.py
│   ├── eval_event.py
│   ├── train_detect.py
│   ├── eval_twostage.py
│   └── benchmark.py
└── paper/
    ├── midterm_summary.tex
    ├── midterm_reference.bib
    ├── template22.sty
    └── config.tex
```

## Important note on data

The raw CHB-MIT EDF files, int16 caches, model checkpoints, per-patient JSON files, and `probs.npz` files are large and live on the server, not in this zip. `CODE_AND_RESULTS.md` lists the exact server paths and the key result for each script; `DATA_MANIFEST.md` lists all data/result directories and packaging commands.

Typical server root:

```text
~/simulation/epilepsy_repro_full/
```

## Environment

```bash
python -m venv .venv
source .venv/bin/activate       # Linux
pip install -r requirements.txt
```

On the project server:

```bash
source ~/seizure-env/bin/activate
ulimit -n 65536
```

## Recommended run order

1. `repro_data.py` to build caches.
2. `repnet_patch.py` to fill missing channels for chb13/16/17/18/19.
3. `repnet_full.py` for RepNet-MMCD LOSO.
4. `pdnet_full.py` for PDNet training and prediction/detection.
5. `sweep_repnet.py` / `sweep_pdnet.py` for threshold sweeps.
6. `summarize_det_far.py` for event-level detection FAR.
7. `two_stage_eval.py`, `two_stage_adaptive.py`, and `two_stage_fallback.py` for integrated systems.
8. `pdnet_native_two_stage.py` for the PDNet-only offline two-stage replay.
9. `pdnet_gate_e2e.py` for gate pilots: `--gate-mode joint|frozen` and `--gate-scope both|rescue`.
10. `random_predictor_baseline.py` for matched Poisson random-predictor comparisons and one-sided p-values.
11. Optional experiments: `train_gate.py`, `calibrate_pdnet.py`, `pdnet_context_head.py`, `repnet_ewc_meta.py`, `repnet_meta.py`, `repnet_meta_event.py`, `pdnet_meta.py`, `pdnet_temporal.py`, `pdnet_anomaly.py`.

Exact commands are in `ALL_COMMANDS.md`.

## Final main results

- RepNet-MMCD original protocol: Sn 89.25%, FPR 0.0353/h, AUC 0.9586.
- RepNet-MMCD strict/causal revalidation: Sn 89.25%, FPR 1.1543/h, AUC 0.9196; random-predictor p=5.32e-20.
- PDNet detection (event-level): Sn 97.03%, latency 3.95 s, FAR 2.5052/h.
- PDNet prediction: not reproduced; best full Sn 29.70%, FAR 5.844/h, AUC 0.7513.
- Heterogeneous two-stage strict revalidation (17 patients/84 folds): Sn 86.90%, FPR 0.1332/h, FA 37, latency 4.42 s.
- Heterogeneous ictal fallback: combined Sn 96.43%, rescue 9.52%, fallback FPR 35.3052/h.
- Strict confidence gate: c=0.15 Sn 83.33%/FA 31/detector 7.46%; c=0.25 Sn 79.76%/FPR 0.0936; c=0.30 Sn 72.62%/FPR 0.0468; c=0.40 Sn 71.43%/FPR 0.0432.
- New ResConv+Eq.9-GFL+alpha-ratio+epoch-resampling variant: negative (prediction 0/101, detection event FAR 10.7246/h).

## Paper source

`paper/midterm_summary.tex` is the English two-page midterm summary using the course NeurIPS-style template. Compile with:

```bash
cd paper
pdflatex midterm_summary.tex
bibtex midterm_summary
pdflatex midterm_summary.tex
pdflatex midterm_summary.tex
```
