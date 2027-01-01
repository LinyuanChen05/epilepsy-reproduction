# Code purposes and result index

All paths below are relative to the server unless marked otherwise. The bundle contains code and commands; large caches, checkpoints, per-patient JSON and probability files remain on the server.

## 1. Data preparation

| File | Purpose | Output / actual data |
|---|---|---|
| `repro_data.py` | Reads CHB-MIT EDFs, selects channels, filters PDNet EEG at 0.5–45 Hz, writes int16 caches and `meta.json`. | `~/simulation/epilepsy_repro_full/repnet/` and `pdnet/`. Audit: RepNet 18 patients, 93/105 seizures, 308.58 h interictal; PDNet 20 patients, 101/110 seizures. |
| `repro_data_nofilter.py` | Separate data-builder copy with `--no-filter` for the PDNet preprocessing ablation; original `repro_data.py` unchanged. | `--paper pdnet --no-filter --out .../raw16` writes `raw16/pdnet/` caches. |
| `repnet_patch.py` | Zero-fills missing `P7-T7`, `T7-FT9`, `FT9-FT10`, `FT10-T8` for chb13, chb16, chb17, chb18, chb19 and rebuilds meta. | Updated RepNet caches/meta for those patients. |

## 2. RepNet-MMCD

| File | Purpose | Output / actual data |
|---|---|---|
| `repnet_full.py` | Full RepNet Table II model, Reparam fusion, MCD/MMCD, patient-specific LOSO, threshold/k/n sweeps. Supports `--widths`. | `~/simulation/epilepsy_repro_full/repnet_patient_runs/`. Final: Sn 89.25%, FPR 0.0353/h, AUC 0.9586, 83/93. Baseline params 175,570. Narrow 8/16/32: 88.17%/0.0100/0.9511, 82/93, 45,162 params. Wide 32/64/128: 86.02%/0.0006/0.9490, 80/93, 692,130 params. |
| `sweep_repnet.py` | Re-evaluates saved RepNet probabilities at a given threshold, k, n. | `repnet_threshold_0.10.json`. At threshold 0.1, k=8/n=10: Sn 89.25%, FPR 0.0353/h, AUC 0.9586. |
| `repnet_strict_causal.py` | New standalone evaluator with `--strict-interictal` and `--causal-mmcd`; original `repnet_full.py` unchanged. | `repnet_patient_runs_strict_v2/`: Sn 89.25%, FPR 1.1543/h, AUC 0.9196, 83/93; strict width results in `repnet_patient_runs_strict_w8/` and `_w32/`. |
| `repnet_train_final.py` | Trains a deployment RepNet on all available seizures of one patient, no held-out fold. | Checkpoint in `~/simulation/epilepsy_repro_full/repnet_final/`. No held-out benchmark; deployment utility. |
| `repnet_infer.py` | Loads a final RepNet checkpoint and scores one EDF file. | Original offline inference utility; block MMCD. |
| `repnet_infer_causal.py` | New causal-MMCD single-EDF inference script; original `repnet_infer.py` unchanged. | Default causal MMCD; `--noncausal-mmcd` for legacy block averaging. |
| `repnet_deploy.py` | Trains/saves a final RepNet checkpoint and runs one EDF. | Original deployment utility; block MMCD. |
| `repnet_deploy_causal.py` | New causal-MMCD deployment script; original `repnet_deploy.py` unchanged. | Default causal MMCD; `--noncausal-mmcd` for legacy block averaging. |

## 3. PDNet

| File | Purpose | Output / actual data |
|---|---|---|
| `pdnet_full.py` | PDNet shared grouped 1D CNN, prediction/detection heads, CSL/GFL, temporal-ensemble MSE, LOSO, APT/SOP. Supports `--pred-label-min`, `--det-pretrain`, `--pred-only`. | `~/simulation/epilepsy_repro_full/pdnet_runs/`. Window-level detection: Sn 95.42%, latency 4.88 s. Prediction best full: Sn 29.70%, FAR 5.844/h, AUC 0.7513, 30/101. Variants: auto6 0.6558, auto10 0.6754, auto30 0.7081 AUC, all 0/101 at threshold 0.5. |
| `pdnet_full_resconv_gfl.py` | New standalone PDNet implementation with explicit ResConv residual shortcut, paper Eq.9 segmented Gaussian focal loss, alpha=training positive ratio, per-epoch detection negative resampling, and current grouped 1D SharedStem; original `pdnet_full.py` unchanged. | `pdnet_runs_resconv_gfl/` negative: prediction 0/101, AUC 0.7056; detection event Sn 96.04%, FAR 10.7246/h; requires retraining and new checkpoints. |
| `sweep_pdnet.py` | Threshold sweep for saved PDNet probabilities. | `pdnet_threshold_sweep.json` in each run directory. For `pdnet_runs_auto30`, per-patient best-threshold scan reached 9.90%, 10/101. |
| `summarize_det_far.py` | Merges consecutive 4/5/6 detection windows into detection events and computes event-level FAR, with window-level FAR as reference. | `~/simulation/epilepsy_repro_full/pdnet_detection_far.json`. Event-level: Sn 97.03%, latency 3.95 s, event FAR 2.5052/h, 10,842 false events, window FAR 36.7997/h. Paper detection: 99.0%, 2.34 s, 0.43/h. |

## 4. Two-stage integration

| File | Purpose | Output / actual data |
|---|---|---|
| `two_stage_eval.py` | Evaluates fixed gating of RepNet prediction by PDNet detection on the common patient set. | `two_stage_results.json`. Common 17 patients/84 folds: Stage1 Sn 90.48%, Stage2 Sn 96.43%/4.28 s, Two-stage Sn 86.90%, FPR 0.0014/h, FA 2, latency 4.29 s. |
| `two_stage_adaptive.py` | Compares fixed gating and MCD/MMCD confidence gating; reports trigger rate and detector-active fraction. | `two_stage_fixed_adaptive.json`, `two_stage_confidence_v2_c*.json`. Fixed: 86.90%/FA 2/detector 43.39%. c=0.15: 86.90%/FA 2/detector 40.18%, trigger 93.62%. c=0.20: 84.52%/FA 1/detector 39.02%. |
| `two_stage_fallback.py` | Evaluates preictal early warning and ictal rescue (ictal prediction trigger and/or detection-only fallback), with separate early/rescue/combined Sn, FAR and latency. | `two_stage_fallback.json`; use `--fallback both` for the dual path, or `prediction`/`detection` for ablations. |
| `pdnet_native_two_stage.py` | Offline replay of a native PDNet two-stage system using only saved PDNet `pred`/`det` probabilities: PDNet preictal alarm + PDNet detection confirmation, plus optional ictal prediction/detection rescue. | `pdnet_native_two_stage_*.json`; run `--fallback none` for early-only, `both` for early+ictal fallback, and add `--det-prob-threshold`/`--det-min-windows` for gated detection. `early_fpr` uses prediction-label hours; `fallback_fpr` uses all non-ictal hours, matching event-level detection FAR. This is a replay, not a new end-to-end training result. |
| `pdnet_paper_two_stage.py` | Paper-style predictor-gated offline protocol replay from saved PDNet probabilities; predictor alarm activates detector, false alarm closes after APT/SOP, ictal prediction alarm included, no detection-only rescue. | `pdnet_paper_two_stage.json`: predictor Sn 44.55%/FAR 5.844; detector-only 97.03%/3.781/4.37s; two-stage 44.55%/FAR 1.4441/10.89s/active 14.7%. Diagnostic, not full paper reproduction. |
| `pdnet_two_stage_repro.py` | New end-to-end training + paper Fig.5 predictor-gated two-stage evaluation script (ResConv/GFL/alpha ratio/epoch detection resampling); evaluates live model outputs in the same fold, not saved-probability replay. | `pdnet_runs_paper_two_stage/`; `pdnet_aggregate.json` includes two-stage Sn/latency/FAR/active fraction (not yet run). |
| `pdnet_gate_e2e.py` | Pilot of a PDNet confirmation gate with two training modes (`joint`, `frozen`) and two evaluation scopes (`both`, `rescue`). `frozen` trains PDNet first, freezes it, then trains only gate; `rescue` keeps early confirmation raw and gates only rescue. | `pdnet_gate_e2e_*` directories with patient JSON, gate probability NPZ, and `pdnet_gate_e2e_summary.json`. Fixed gate threshold 0.5; exploratory pilot only. |
| `random_predictor_baseline.py` | Baseline and significance audit: matches the observed FAR with a Poisson random predictor, computes expected hits per fold and exact one-sided Poisson-binomial p-values for RepNet prediction, PDNet prediction, and PDNet event-level detection. | `random_predictor_baseline.json`; reads existing patient/aggregate JSON, no retraining. Primary rate matching uses reported mean FPR/FAR for prediction and pooled event FAR for detection; also outputs pooled-rate and row-rate sensitivity analyses. |
| `train_gate.py` | Trains a learned confirmation layer on event candidates; supports preictal/success labels, OOF thresholds, high-confidence bypass. | `pdnet_gate_preictal_oof.json`, `pdnet_gate_hybrid_fixed05.json`. Learned gate: 83.33%/FA 0. Hybrid: 84.52%/FA 0. Both below fixed two-stage 86.90%/FA 2. |

## 5. Uncertainty, continual-learning and temporal experiments

| File | Purpose | Output / actual data |
|---|---|---|
| `calibrate_pdnet.py` | Post-hoc temperature-scaling diagnostic for saved PDNet probabilities. | `pdnet_calibration_*.json`. chb10 before 0/7, FAR 0; after temperature calibration 2/7, FAR 0.0744/h; diagnostic only. |
| `pdnet_context_head.py` | Trains detection-only shared stem, freezes it, and fine-tunes a detection head with causal RepNet context; supports real/zero/random context. | `pdnet_context_pilot/`, `pdnet_context_zero/`, `pdnet_context_random/`. Stage B FA: real 3219, zero 3220, random 3334; context adds no stable value. |
| `repnet_ewc_meta.py` | Sequential seizure-task EWC with Fisher penalty, low-importance weight reset, and MCD/MMCD meta-calibration. | `repnet_ewc_meta_pilot/`. Base/meta Sn 52.38%/52.38%; AUC 0.8535/0.8566; forgetting 0.1490. Negative. |
| `repnet_meta.py` | No-EWC window-level RepNet meta-calibration. | `repnet_meta_chb03/`. chb03 base Sn 85.71%, meta 71.43%; negative. |
| `repnet_meta_event.py` | Event-level RepNet meta-calibration with meta-validation seizures and relaxed event harvesting. | `repnet_meta_event_chb03_v3/`, `repnet_meta_event_chb10_v3/`. chb03 base/meta Sn 71.43%/85.71% but AUC 0.9714/0.8661; chb10 both 71.43%, meta FPR 0.0913. Negative/unstable. |
| `pdnet_meta.py` | PDNet prediction meta-confirmation; prediction-only features, validation-fold threshold, event balancing, fixed-FAR target. | `pdnet_meta_chb03_chb10_v2.json`. Base/meta Sn 14.29%/35.71%; FPR 0.1094→1.7951/h; AUC 0.7237→0.7621. Negative. |
| `pdnet_temporal.py` | Prediction-only PDNet with 15/30 consecutive 2 s windows, GRU/temporal mean, file-grouped validation. | `pdnet_temporal_c15_grouped/`. chb03 test AUC 0.5381, Sn 0, FAR 0.4160; fixed-FAR sweep best threshold 0.60, Sn 0, FAR 0.2647. Negative; single-fold variance large. |
| `pdnet_anomaly.py` | Normal-only reconstruction/anomaly detector using PDNet SharedStem; exploratory. | `pdnet_anomaly_results.json` when run. Not used in final main result; exploratory negative branch. |

## 6. Deployment utilities

| File | Purpose | Output |
|---|---|---|
| `repnet_train_final.py` | Final patient-specific RepNet training, no held-out. | Checkpoint under `repnet_final/`. |
| `repnet_infer.py` | Single-EDF RepNet inference from checkpoint. | JSON with window probabilities and alarms. |
| `repnet_deploy.py` | Combined final training and single-EDF deployment. | Checkpoint and JSON result. |

## 7. Legacy baseline code

`legacy/data.py`, `legacy/train.py`, `legacy/eval_event.py`, `legacy/train_detect.py`, `legacy/eval_twostage.py`, `legacy/benchmark.py` are the early simplified baseline and event-level experiment code. They are retained for traceability and are not the source of the final report numbers. Their outputs are early checkpoints/plots; the final results are in the directories listed above.

## 8. Result directories

| Directory / file | Content |
|---|---|
| `~/simulation/epilepsy_repro_full/repnet_patient_runs/` | RepNet baseline patient JSON, per-fold probability files, aggregate, threshold sweep. |
| `~/simulation/epilepsy_repro_full/repnet_patient_runs_w8/` | Narrow RepNet 8/16/32 results. |
| `~/simulation/epilepsy_repro_full/repnet_patient_runs_w32/` | Wide RepNet 32/64/128 results. |
| `~/simulation/epilepsy_repro_full/pdnet_runs/` | PDNet main 101-fold results and probabilities. |
| `~/simulation/epilepsy_repro_full/pdnet_runs_auto6/`, `auto10/`, `auto30/` | PDNet alpha/epoch variants. |
| `~/simulation/epilepsy_repro_full/pdnet_detection_far.json` | Event-level detection FAR summary. |
| `~/simulation/epilepsy_repro_full/two_stage_results.json` | Fixed two-stage evaluation. |
| `~/simulation/epilepsy_repro_full/two_stage_fixed_adaptive.json` | Fixed-gate trigger and detector-time metrics. |
| `~/simulation/epilepsy_repro_full/two_stage_confidence_v2_c*.json` | Confidence-gating sweep. |
| `~/simulation/epilepsy_repro_full/pdnet_gate_*.json` | Learned/ hybrid gate results. |
| `~/simulation/epilepsy_repro_full/pdnet_context_*/` | Context-head real/zero/random ablations. |
| `~/simulation/epilepsy_repro_full/repnet_ewc_meta_pilot/`, `repnet_meta_chb03/`, `repnet_meta_event_chb03_v3/`, `repnet_meta_event_chb10_v3/` | Continual-learning and RepNet meta results. |
| `~/simulation/epilepsy_repro_full/pdnet_meta_chb03_chb10_v2.json` | PDNet prediction meta results. |
| `~/simulation/epilepsy_repro_full/pdnet_temporal_c15_grouped/` | Temporal-context prediction results and saved probabilities. |

## 9. Metric conventions

- RepNet FPR in the main report is the mean of per-patient/per-fold FPR; total FA counts are also reported in the width ablation.
- PDNet detection has both window-level FAR and event-level FAR. The paper-comparable number is event-level FAR 2.5052/h, not window-level 36.7997/h.
- Two-stage FPR is total final false alarms divided by summed fold interictal hours; it is not the same convention as RepNet's mean per-patient FPR.
- Negative experiments are retained as negative results. They are not used to replace the main RepNet, PDNet detection, or fixed two-stage results.
