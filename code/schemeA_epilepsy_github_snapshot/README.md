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
├── pdnet_gate_e2e.py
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
10. Optional experiments: `train_gate.py`, `calibrate_pdnet.py`, `pdnet_context_head.py`, `repnet_ewc_meta.py`, `repnet_meta.py`, `repnet_meta_event.py`, `pdnet_meta.py`, `pdnet_temporal.py`, `pdnet_anomaly.py`.

Exact commands are in `ALL_COMMANDS.md`.

## Final main results

- RepNet-MMCD: Sn 89.25%, FPR 0.0353/h, AUC 0.9586.
- PDNet detection (event-level): Sn 97.03%, latency 3.95 s, FAR 2.5052/h.
- PDNet prediction: not reproduced; best full Sn 29.70%, FAR 5.844/h, AUC 0.7513.
- Two-stage system: Sn 86.90%, FPR 0.0014/h, FA 2, latency 4.29 s.
- Confidence gate c=0.15: same Sn/FA, detector-active fraction 43.39% to 40.18%.

## Paper source

`paper/midterm_summary.tex` is the English two-page midterm summary using the course NeurIPS-style template. Compile with:

```bash
cd paper
pdflatex midterm_summary.tex
bibtex midterm_summary
pdflatex midterm_summary.tex
pdflatex midterm_summary.tex
```
