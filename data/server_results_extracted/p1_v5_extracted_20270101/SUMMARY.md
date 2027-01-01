# Offline gap / MMCD / paired-test summary (offline pure-CPU rescoring)

- Seed = 20270101, B = 5000 (where MC enabled). Script SHA-256 = `633bfe9c67318524e74121b01d9841667fdf8f64e6df3a27c14860a5172d893d`.

- This archive uses NEW standalone code and writes only to its own new out directory. Locked scripts, run dirs, caches and old zips were not modified.

- Interpretation guardrails: p values on saved probabilities test phase-locking under the stated conditional null model; they do NOT remove training-test overlap or lookahead bias in Scheme A original protocol, and do NOT make an oracle offline gate causally deployable. Pooled FA hour denominators across folds sum per-fold model evaluation hours (overlapping physical clock time counted more than once).


## Part 1 — Common-domain 2x2 PD bridge (same matched target pairs, same common window/FA domain, same fh)

- Matched exact [onset,end] pairs: **95** across 20 patients (unmatched Scheme A (pdnet_runs) folds = 6, unmatched Scheme B (main_classbal_eq9) folds = 3; see `part1_unmatched_folds.csv`).

- Rule: Scheme A local concatenated clock mapped to Scheme B epoch clock per EDF file by exact constant offset (clean abs_start minus legacy offset) matched by EDF basename, then sorted chronologically by epoch window-end time; exact [onset,end] matched target pairs (tol 1e-3 s, endpoints taken from Scheme B); common monitored window timestamps present in BOTH fold test streams (match tol 1e-3 s, times taken from Scheme B); piece ids seg_c split at spacing > 2.0001 s; identical dom_c and identical false_domain (= dom_c minus all_global_seizures_abs) for all 4 cells.

- Per-EDF clock mapping aligned A folds = 101 (skipped host-missing folds = 0); see `part1_clock_alignment.csv` and `part1_edf_file_offsets.csv`.

- Exact [onset,end] pairs before common-domain filter = 95; skipped sparse common-domain pairs = 0.

| Cell | Scheme | Criterion | n | Sn micro | Sn macro | FA | FA hours | FAR pooled/h | Null hits (fold/pat) | p (fold/pat) | Dual sig |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A_strict | Scheme A (pdnet_runs) | strict_start | 95 | 73.68% | 73.85% | 2578 | 931.9494 | 2.7662 | 8.36/8.32 | <=0.0002/<=0.0002 | 1 |
| A_overlap | Scheme A (pdnet_runs) | overlap_exemption | 95 | 96.84% | 95.42% | 2536 | 931.9494 | 2.7212 | 13.78/13.73 | <=0.0002/<=0.0002 | 1 |
| B_strict | Scheme B (main_classbal_eq9) | strict_start | 95 | 55.79% | 57.90% | 8230 | 931.9494 | 8.8310 | 16.66/16.62 | <=0.0002/<=0.0002 | 1 |
| B_overlap | Scheme B (main_classbal_eq9) | overlap_exemption | 95 | 100.00% | 100.00% | 8148 | 931.9494 | 8.7430 | 29.35/29.31 | <=0.0002/<=0.0002 | 1 |

## Part 1b — PD overlap-exemption envelope light-time and exemption wash (full 98 folds)

- Strict FA count = 8324, overlap FA count = 8241, non-ictal denominator (summed fold hours) = 953.1458 h.

- Non-exempt envelope light fraction of non-ictal domain (before ictal-touch exemption) = **12.15%** (115.793 h of envelope non-ictal coverage).

- Of non-ictal envelope hours, **22.23%** are in ictal-touch-exempt envelopes (25.741 h) vs non-exempt FA envelopes (90.052 h). Within exempt envelopes, 12.340 h lie before first onset and 13.401 h after it.

- First hit envelope non-ictal pre-onset seconds per hit fold (n=97): median 1.0, IQR [0.0, 61.00000000000001], mean 248.01; fraction >30s = 0.27835051546391754, >60s = 0.26804123711340205, >300s = 0.14432989690721648.

