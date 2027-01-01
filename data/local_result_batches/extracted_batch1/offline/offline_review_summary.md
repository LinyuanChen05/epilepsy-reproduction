# 离线只读重算与随机基线审查摘要（P0-2 / P0-3 / P0-6 / P0-8）

- 对齐/输入错误数：**0**（0 表示没有因为时间或标签对不上而跳过的 fold）
- 导出的时间平移随机基线 bundle 数：28；每个 bundle 快速检验重复次数：1000。
- 随机基线方法：每段内对模型实际后处理报警流做循环时间平移，保留报警次数与相对间隔，在完全固定的目标窗与 false 小时分母上评分（替代旧的泊松公式）。

## 1. 旧汇总复现校验（证明读取和旧公式正确）

- PDNet 与 `pdnet_detection_far.json` 对齐校验：{'stored_file': '/home/xchen/simulation/epilepsy_repro_full/pdnet_detection_far.json', 'exists': True, 'stored_overall': {'folds': 101, 'event_sn': 0.9702970297029703, 'event_far': 2.5052426833501436, 'event_latency': 3.9489795918367347, 'event_false': 10842}, 'recomputed_legacy_overall': {'folds': 101, 'event_sn': 0.9702970297029703, 'event_far': 2.5052426833501436, 'event_latency': 3.9489795918367347, 'event_false': 10842}, 'matches_stored': True, 'legacy_prediction_far_exact_match_folds': '101/101'}
- 异构旧 two-stage 与 stored JSON 校验：[{'file': '/home/xchen/simulation/epilepsy_repro_full/two_stage_results_strict.json', 'stored_sn': 0.8690476190476191, 'repro_sn': 0.8690476190476191, 'matches': True}, {'file': '/home/xchen/simulation/epilepsy_repro_full/two_stage_results.json', 'stored_sn': 0.8690476190476191, 'repro_sn': 0.8690476190476191, 'matches': False}]

## 2. PDNet detection 逐项修正桥接

```json
{
  "A_legacy_full_stream_reproduced": {
    "folds": 101,
    "event_false": 10842,
    "nonictal_hours": 4327.72444444444,
    "event_far": 2.5052426833501436,
    "event_sn": 0.9702970297029703,
    "event_latency": 3.9489795918367347
  },
  "B_full_stream_clean_event_rule_and_file_resets_complete_patients": {
    "patients": 20,
    "folds": 101,
    "sn_patient_macro": 0.7423809523809524,
    "sn_fold_micro": 0.7326732673267327,
    "far_patient_macro": 3.611992944712931,
    "far_pooled_fold_domains": 2.569945770750094,
    "latency_patient_macro": 105.16511904761906,
    "latency_fold_micro": 32.24324324324324,
    "total_hits": 74,
    "total_false_events": 11122,
    "total_false_hours": 4327.71777777778
  },
  "C_unseen_fold_domain_clean_event_rule_paper_macro_and_pooled_complete_patients": {
    "patients": 20,
    "folds": 101,
    "sn_patient_macro": 0.9,
    "sn_fold_micro": 0.900990099009901,
    "far_patient_macro": 5.336474765223156,
    "far_pooled_fold_domains": 5.64743535344964,
    "latency_patient_macro": 115.0,
    "latency_fold_micro": 99.16483516483517,
    "total_hits": 91,
    "total_false_events": 1941,
    "total_false_hours": 343.695833333333
  },
  "D_unseen_fold_clean_rule_excluding_chb08": {
    "patients": 19,
    "folds": 96,
    "sn_patient_macro": 0.8947368421052632,
    "sn_fold_micro": 0.8958333333333334,
    "far_patient_macro": 4.959538482867429,
    "far_pooled_fold_domains": 5.224084888375909,
    "latency_patient_macro": 121.58823529411765,
    "latency_fold_micro": 104.75581395348837,
    "total_hits": 86,
    "total_false_events": 1691,
    "total_false_hours": 323.6930555555553
  }
}
```

## 3. PDNet prediction 事件去重桥接（同一 label0 分母/SOP，只改持续段合并）

- 旧重复窗计数平均 FAR：5.3263/h
- 仅做持续报警段去重后的平均 FAR：0.3684/h

## 4. RepNet 按论文口径（Sn微平均、FPR按小时pooled、AUC病人宏平均）

- orig_repnet | all_used_patients | saved_mmcd: Sn_micro=0.5376, FPR_paper_pooled=0.0065/h, FPR_macro参考=0.0069/h, AUC_macro=0.9603 (folds=93, FA=2, H=308.5792)
- orig_repnet | all_used_patients | block_mmcd_seg_reset: Sn_micro=0.5269, FPR_paper_pooled=0.0065/h, FPR_macro参考=0.0069/h, AUC_macro=0.9602 (folds=93, FA=2, H=308.5792)
- orig_repnet | all_used_patients | causal_mmcd_seg_reset: Sn_micro=0.5376, FPR_paper_pooled=0.0000/h, FPR_macro参考=0.0000/h, AUC_macro=0.9604 (folds=93, FA=0, H=308.5792)
- orig_repnet | excluding_chb08_sensitivity | saved_mmcd: Sn_micro=0.5568, FPR_paper_pooled=0.0065/h, FPR_macro参考=0.0073/h, AUC_macro=0.9633 (folds=88, FA=2, H=308.2292)
- orig_repnet | excluding_chb08_sensitivity | block_mmcd_seg_reset: Sn_micro=0.5455, FPR_paper_pooled=0.0065/h, FPR_macro参考=0.0073/h, AUC_macro=0.9632 (folds=88, FA=2, H=308.2292)
- orig_repnet | excluding_chb08_sensitivity | causal_mmcd_seg_reset: Sn_micro=0.5568, FPR_paper_pooled=0.0000/h, FPR_macro参考=0.0000/h, AUC_macro=0.9633 (folds=88, FA=0, H=308.2292)
- strict_v2_repnet | all_used_patients | saved_mmcd: Sn_micro=0.4839, FPR_paper_pooled=0.2063/h, FPR_macro参考=0.3996/h, AUC_macro=0.9144 (folds=93, FA=41, H=198.7083)
- strict_v2_repnet | all_used_patients | block_mmcd_seg_reset: Sn_micro=0.4946, FPR_paper_pooled=0.2214/h, FPR_macro参考=0.4181/h, AUC_macro=0.9149 (folds=93, FA=44, H=198.7083)
- strict_v2_repnet | all_used_patients | causal_mmcd_seg_reset: Sn_micro=0.4839, FPR_paper_pooled=0.2063/h, FPR_macro参考=0.3996/h, AUC_macro=0.9144 (folds=93, FA=41, H=198.7083)
- strict_v2_repnet | excluding_chb08_sensitivity | saved_mmcd: Sn_micro=0.4886, FPR_paper_pooled=0.2066/h, FPR_macro参考=0.4231/h, AUC_macro=0.9107 (folds=88, FA=41, H=198.4792)
- strict_v2_repnet | excluding_chb08_sensitivity | block_mmcd_seg_reset: Sn_micro=0.5000, FPR_paper_pooled=0.2217/h, FPR_macro参考=0.4427/h, AUC_macro=0.9110 (folds=88, FA=44, H=198.4792)
- strict_v2_repnet | excluding_chb08_sensitivity | causal_mmcd_seg_reset: Sn_micro=0.4886, FPR_paper_pooled=0.2066/h, FPR_macro参考=0.4231/h, AUC_macro=0.9107 (folds=88, FA=41, H=198.4792)
- repnet_patient_runs_w32 | all_used_patients | saved_mmcd: Sn_micro=0.5054, FPR_paper_pooled=0.0000/h, FPR_macro参考=0.0000/h, AUC_macro=0.9458 (folds=93, FA=0, H=308.5792)
- repnet_patient_runs_w32 | all_used_patients | block_mmcd_seg_reset: Sn_micro=0.5054, FPR_paper_pooled=0.0000/h, FPR_macro参考=0.0000/h, AUC_macro=0.9460 (folds=93, FA=0, H=308.5792)
- repnet_patient_runs_w32 | all_used_patients | causal_mmcd_seg_reset: Sn_micro=0.5054, FPR_paper_pooled=0.0000/h, FPR_macro参考=0.0000/h, AUC_macro=0.9451 (folds=93, FA=0, H=308.5792)
- repnet_patient_runs_w32 | excluding_chb08_sensitivity | saved_mmcd: Sn_micro=0.5114, FPR_paper_pooled=0.0000/h, FPR_macro参考=0.0000/h, AUC_macro=0.9532 (folds=88, FA=0, H=308.2292)
- repnet_patient_runs_w32 | excluding_chb08_sensitivity | block_mmcd_seg_reset: Sn_micro=0.5114, FPR_paper_pooled=0.0000/h, FPR_macro参考=0.0000/h, AUC_macro=0.9534 (folds=88, FA=0, H=308.2292)
- repnet_patient_runs_w32 | excluding_chb08_sensitivity | causal_mmcd_seg_reset: Sn_micro=0.5114, FPR_paper_pooled=0.0000/h, FPR_macro参考=0.0000/h, AUC_macro=0.9527 (folds=88, FA=0, H=308.2292)
- repnet_patient_runs_w8 | all_used_patients | saved_mmcd: Sn_micro=0.4839, FPR_paper_pooled=0.0130/h, FPR_macro参考=0.0172/h, AUC_macro=0.9448 (folds=93, FA=4, H=308.5792)
- repnet_patient_runs_w8 | all_used_patients | block_mmcd_seg_reset: Sn_micro=0.4839, FPR_paper_pooled=0.0130/h, FPR_macro参考=0.0172/h, AUC_macro=0.9450 (folds=93, FA=4, H=308.5792)
- repnet_patient_runs_w8 | all_used_patients | causal_mmcd_seg_reset: Sn_micro=0.5054, FPR_paper_pooled=0.0130/h, FPR_macro参考=0.0172/h, AUC_macro=0.9445 (folds=93, FA=4, H=308.5792)
- repnet_patient_runs_w8 | excluding_chb08_sensitivity | saved_mmcd: Sn_micro=0.5000, FPR_paper_pooled=0.0130/h, FPR_macro参考=0.0182/h, AUC_macro=0.9470 (folds=88, FA=4, H=308.2292)
- repnet_patient_runs_w8 | excluding_chb08_sensitivity | block_mmcd_seg_reset: Sn_micro=0.5000, FPR_paper_pooled=0.0130/h, FPR_macro参考=0.0182/h, AUC_macro=0.9472 (folds=88, FA=4, H=308.2292)
- repnet_patient_runs_w8 | excluding_chb08_sensitivity | causal_mmcd_seg_reset: Sn_micro=0.5227, FPR_paper_pooled=0.0130/h, FPR_macro参考=0.0182/h, AUC_macro=0.9467 (folds=88, FA=4, H=308.2292)
- repnet_patient_runs_strict_w32 | all_used_patients | saved_mmcd: Sn_micro=0.4731, FPR_paper_pooled=0.1862/h, FPR_macro参考=0.3778/h, AUC_macro=0.9202 (folds=93, FA=37, H=198.7083)
- repnet_patient_runs_strict_w32 | all_used_patients | block_mmcd_seg_reset: Sn_micro=0.4624, FPR_paper_pooled=0.2164/h, FPR_macro参考=0.3812/h, AUC_macro=0.9208 (folds=93, FA=43, H=198.7083)
- repnet_patient_runs_strict_w32 | all_used_patients | causal_mmcd_seg_reset: Sn_micro=0.4731, FPR_paper_pooled=0.1862/h, FPR_macro参考=0.3778/h, AUC_macro=0.9212 (folds=93, FA=37, H=198.7083)
- repnet_patient_runs_strict_w32 | excluding_chb08_sensitivity | saved_mmcd: Sn_micro=0.4886, FPR_paper_pooled=0.1864/h, FPR_macro参考=0.4000/h, AUC_macro=0.9237 (folds=88, FA=37, H=198.4792)
- repnet_patient_runs_strict_w32 | excluding_chb08_sensitivity | block_mmcd_seg_reset: Sn_micro=0.4773, FPR_paper_pooled=0.2166/h, FPR_macro参考=0.4036/h, AUC_macro=0.9235 (folds=88, FA=43, H=198.4792)
- repnet_patient_runs_strict_w32 | excluding_chb08_sensitivity | causal_mmcd_seg_reset: Sn_micro=0.4886, FPR_paper_pooled=0.1864/h, FPR_macro参考=0.4000/h, AUC_macro=0.9237 (folds=88, FA=37, H=198.4792)
- repnet_patient_runs_strict_w8 | all_used_patients | saved_mmcd: Sn_micro=0.4839, FPR_paper_pooled=0.2315/h, FPR_macro参考=0.4510/h, AUC_macro=0.9115 (folds=93, FA=46, H=198.7083)
- repnet_patient_runs_strict_w8 | all_used_patients | block_mmcd_seg_reset: Sn_micro=0.4839, FPR_paper_pooled=0.2466/h, FPR_macro参考=0.4392/h, AUC_macro=0.9115 (folds=93, FA=49, H=198.7083)
- repnet_patient_runs_strict_w8 | all_used_patients | causal_mmcd_seg_reset: Sn_micro=0.4839, FPR_paper_pooled=0.2315/h, FPR_macro参考=0.4510/h, AUC_macro=0.9119 (folds=93, FA=46, H=198.7083)
- repnet_patient_runs_strict_w8 | excluding_chb08_sensitivity | saved_mmcd: Sn_micro=0.5000, FPR_paper_pooled=0.2318/h, FPR_macro参考=0.4776/h, AUC_macro=0.9120 (folds=88, FA=46, H=198.4792)
- repnet_patient_runs_strict_w8 | excluding_chb08_sensitivity | block_mmcd_seg_reset: Sn_micro=0.5000, FPR_paper_pooled=0.2469/h, FPR_macro参考=0.4650/h, AUC_macro=0.9117 (folds=88, FA=49, H=198.4792)
- repnet_patient_runs_strict_w8 | excluding_chb08_sensitivity | causal_mmcd_seg_reset: Sn_micro=0.5000, FPR_paper_pooled=0.2318/h, FPR_macro参考=0.4776/h, AUC_macro=0.9121 (folds=88, FA=46, H=198.4792)

## 5. 异构“预测+检测”（仿 PDNet two-stage）修正后因果用户报警策略（摘要行）

- causal_mmcd_seg_reset confidence_c_0.15: PolicyA即时Sn=0.4405/FAR=0.3805/h；PolicyB确认后报警Sn=0.4048、首次用户报警相对onset均值=-915.2794s、FAR=1.0726/h；PolicyC含连续fallback combined Sn=0.5833、总FAR=3.0979/h、detector common-domain active=0.3049
- causal_mmcd_seg_reset confidence_c_0.25: PolicyA即时Sn=0.4167/FAR=0.3065/h；PolicyB确认后报警Sn=0.3690、首次用户报警相对onset均值=-575.0308s、FAR=0.9041/h；PolicyC含连续fallback combined Sn=0.5833、总FAR=3.0979/h、detector common-domain active=0.2537
- causal_mmcd_seg_reset confidence_c_0.3: PolicyA即时Sn=0.3571/FAR=0.2605/h；PolicyB确认后报警Sn=0.3214、首次用户报警相对onset均值=-1299.8393s、FAR=0.7994/h；PolicyC含连续fallback combined Sn=0.5833、总FAR=3.0979/h、detector common-domain active=0.2048
- causal_mmcd_seg_reset confidence_c_0.4: PolicyA即时Sn=0.3452/FAR=0.2273/h；PolicyB确认后报警Sn=0.2857、首次用户报警相对onset均值=-845.9074s、FAR=0.6691/h；PolicyC含连续fallback combined Sn=0.5833、总FAR=3.0979/h、detector common-domain active=0.1818
- causal_mmcd_seg_reset fixed_gate: PolicyA即时Sn=0.5119/FAR=0.4316/h；PolicyB确认后报警Sn=0.5119、首次用户报警相对onset均值=-4032.6216s、FAR=1.6013/h；PolicyC含连续fallback combined Sn=0.5833、总FAR=3.0979/h、detector common-domain active=0.4109
- saved_mmcd confidence_c_0.15: PolicyA即时Sn=0.4405/FAR=0.3805/h；PolicyB确认后报警Sn=0.4048、首次用户报警相对onset均值=-915.2794s、FAR=1.0726/h；PolicyC含连续fallback combined Sn=0.5833、总FAR=3.0979/h、detector common-domain active=0.3049
- saved_mmcd confidence_c_0.25: PolicyA即时Sn=0.4167/FAR=0.3065/h；PolicyB确认后报警Sn=0.3690、首次用户报警相对onset均值=-575.0308s、FAR=0.9041/h；PolicyC含连续fallback combined Sn=0.5833、总FAR=3.0979/h、detector common-domain active=0.2537
- saved_mmcd confidence_c_0.3: PolicyA即时Sn=0.3571/FAR=0.2605/h；PolicyB确认后报警Sn=0.3214、首次用户报警相对onset均值=-1299.8393s、FAR=0.7994/h；PolicyC含连续fallback combined Sn=0.5833、总FAR=3.0979/h、detector common-domain active=0.2048
- saved_mmcd confidence_c_0.4: PolicyA即时Sn=0.3452/FAR=0.2273/h；PolicyB确认后报警Sn=0.2857、首次用户报警相对onset均值=-845.9074s、FAR=0.6691/h；PolicyC含连续fallback combined Sn=0.5833、总FAR=3.0979/h、detector common-domain active=0.1818
- saved_mmcd fixed_gate: PolicyA即时Sn=0.5119/FAR=0.4316/h；PolicyB确认后报警Sn=0.5119、首次用户报警相对onset均值=-4032.6216s、FAR=1.6013/h；PolicyC含连续fallback combined Sn=0.5833、总FAR=3.0979/h、detector common-domain active=0.4109
