# Offline gap / MMCD / paired-test summary (offline pure-CPU rescoring)

- Seed = 20270101, B = 5000 (where MC enabled). Script SHA-256 = `95574d603909bda4db179c369b040f313decbf132d8878aa3e3552f63c3d3c52`.

- This archive uses NEW standalone code and writes only to its own new out directory. Locked scripts, run dirs, caches and old zips were not modified.

- Interpretation guardrails: p values on saved probabilities test phase-locking under the stated conditional null model; they do NOT remove training-test overlap or lookahead bias in Scheme A original protocol, and do NOT make an oracle offline gate causally deployable. Pooled FA hour denominators across folds sum per-fold model evaluation hours (overlapping physical clock time counted more than once).


## Part 2 — MMCD input/smoothing ablation at fixed th=0.5 (k=8/n=10, refr=1800 s)

- Note: `mmcd_causal_mc` and `mmcd_paper_mc` use `pred_mc1` (one MC-dropout stochastic pass per window, dropout ON); `mmcd_causal_eval` and `mmcd_paper_eval` use `pred_eval` (dropout OFF). None of these equals `MCD T=5` cascaded into MMCD.

| Mode | Criterion | Hits | Sn micro | Clean FA | FAR pool/h | Null hits (fold/pat) | p (fold/pat) | Dual sig |
|---|---|---|---|---|---|---|---|---|
| mmcd_causal_mc | C0 | 39/100 | 39.00% | 58 | 0.1647 | 13.08/13.02 | <=0.0002/<=0.0002 | 1 |
| mmcd_causal_mc | C1 | 52/100 | 52.00% | 58 | 0.1647 | 16.05/16.19 | <=0.0002/<=0.0002 | 1 |
| mmcd_paper_mc | C0 | 38/100 | 38.00% | 61 | 0.1733 | 13.12/13.11 | <=0.0002/<=0.0002 | 1 |
| mmcd_paper_mc | C1 | 52/100 | 52.00% | 61 | 0.1733 | 16.16/16.25 | <=0.0002/<=0.0002 | 1 |
| mmcd_causal_eval | C0 | 39/100 | 39.00% | 57 | 0.1619 | 13.08/13.04 | <=0.0002/<=0.0002 | 1 |
| mmcd_causal_eval | C1 | 52/100 | 52.00% | 57 | 0.1619 | 15.96/16.03 | <=0.0002/<=0.0002 | 1 |
| mmcd_paper_eval | C0 | 38/100 | 38.00% | 61 | 0.1733 | 13.03/13.08 | <=0.0002/<=0.0002 | 1 |
| mmcd_paper_eval | C1 | 52/100 | 52.00% | 61 | 0.1733 | 16.19/16.10 | <=0.0002/<=0.0002 | 1 |

### Part 2 C2 alarm-state time partition (exact disjoint domain hours decomposition)

| th | Clean hits | Clean FA seg | Clean light % (fa_iv) | Cond hours target/clean/SIH-blind/out | Share of cond hours target/clean/SIH-blind |
|---|---|---|---|---|---|
| 0.5 | 79 | 90 | 0.942% | 29.83/3.32/243.44/0.0011 h | 10.79% / 1.20% / 88.01% |
| 0.05 | 87 | 243 | 3.782% | 34.56/13.32/285.07/0.0011 h | 10.38% / 4.00% / 85.62% |

## Part 3 — Hetero 75-pair PAIRED difference tests (Strategy B minus RepNet-alone under shared shifts)

- Same shift d_i on pair i applied simultaneously to both streams on every draw. Two-sided p = min(1, 2*min(p_up, p_lo)); Holm columns adjust these two-sided p's over stated families.

| Comparison | Scope | Metric | Obs A | Obs B | Obs diff | Null mean diff | p_two | Holm (within metric/scope) | Holm (across scopes & comps) |
|---|---|---|---|---|---|---|---|---|---|
| Strategy_B minus S1_raw | pair | pre_micro_hits_diff | 39 | 38 | 1 | 1.615 | 0.9718 | 1 | 1 |
| Strategy_B minus S1_raw | pair | sys_micro_hits_diff | 50 | 44 | 6 | 1.285 | 0.188 | 0.2551 | 0.5103 |
| Strategy_B minus S1_raw | pair | pre_patient_macro_diff | 0.5007 | 0.4793 | 0.02143 | 0.0222 | 0.9866 | 1 | 1 |
| Strategy_B minus S1_raw | pair | sys_patient_macro_diff | 0.6539 | 0.573 | 0.08095 | 0.02234 | 0.1712 | 0.2176 | 0.4351 |
| Strategy_B minus S1_raw | pair | fa_count_diff | 970 | 304 | 666 | 722.7 | 0.04799 | 0.05119 | 0.144 |
| Strategy_B minus S1_official | pair | pre_micro_hits_diff | 39 | 33 | 6 | 5.335 | 0.9818 | 1 | 1 |
| Strategy_B minus S1_official | pair | sys_micro_hits_diff | 50 | 40 | 10 | 4.366 | 0.1276 | 0.2551 | 0.5103 |
| Strategy_B minus S1_official | pair | pre_patient_macro_diff | 0.5007 | 0.4101 | 0.09062 | 0.07302 | 0.7323 | 1 | 1 |
| Strategy_B minus S1_official | pair | sys_patient_macro_diff | 0.6539 | 0.5155 | 0.1384 | 0.06382 | 0.1088 | 0.2176 | 0.4351 |
| Strategy_B minus S1_official | pair | fa_count_diff | 970 | 155 | 815 | 882.8 | 0.02559 | 0.05119 | 0.1024 |
| Strategy_B minus S1_raw | patient | pre_micro_hits_diff | 39 | 38 | 1 | 1.532 | 1 | 1 | 1 |
| Strategy_B minus S1_raw | patient | sys_micro_hits_diff | 50 | 44 | 6 | 1.156 | 0.2136 | 0.3295 | 0.5103 |
| Strategy_B minus S1_raw | patient | pre_patient_macro_diff | 0.5007 | 0.4793 | 0.02143 | 0.0212 | 0.9882 | 1 | 1 |
| Strategy_B minus S1_raw | patient | sys_patient_macro_diff | 0.6539 | 0.573 | 0.08095 | 0.02091 | 0.1828 | 0.2416 | 0.4351 |
| Strategy_B minus S1_raw | patient | fa_count_diff | 970 | 304 | 666 | 722.7 | 0.1324 | 0.1616 | 0.1616 |
| Strategy_B minus S1_official | patient | pre_micro_hits_diff | 39 | 33 | 6 | 5.178 | 0.927 | 1 | 1 |
| Strategy_B minus S1_official | patient | sys_micro_hits_diff | 50 | 40 | 10 | 4.167 | 0.1648 | 0.3295 | 0.5103 |
| Strategy_B minus S1_official | patient | pre_patient_macro_diff | 0.5007 | 0.4101 | 0.09062 | 0.07104 | 0.7003 | 1 | 1 |
| Strategy_B minus S1_official | patient | sys_patient_macro_diff | 0.6539 | 0.5155 | 0.1384 | 0.06137 | 0.1208 | 0.2416 | 0.4351 |
| Strategy_B minus S1_official | patient | fa_count_diff | 970 | 155 | 815 | 882.8 | 0.08078 | 0.1616 | 0.1616 |
