# 修正版 PDNet 结果摘要（全部为项目自身结果）

- 病人数：20；fold 总数：98；pilot 部分标志：False

## fixed
- **prediction_preictal**：sn_patient_macro=0.8471, sn_fold_micro=0.8367, far_patient_macro=11.6747, far_pooled_fold_domains=11.8226, auc_oof_patient_macro=0.7116, mean_lead_sec_over_predicted=1796.8000, total_false_events=10525, total_false_hours=890.2420
- **detector_alone**：sn_patient_macro=0.5840, sn_fold_micro=0.5612, far_patient_macro=9.1658, far_pooled_fold_domains=8.7332, latency_patient_macro=56.2558, total_false_events=8324, total_false_monitoring_hours=953.1458
- **two_stage_paper_fig5_ictal_tolerant**：sn_patient_macro=0.4637, sn_fold_micro=0.4286, far_patient_macro=6.4264, far_pooled_fold_domains=6.3747, latency_patient_macro=65.5343, total_false_events=6076, total_false_monitoring_hours=953.1458, detector_active_fraction_patient_macro=0.5933, analytical_avg_macs_paper_runtime_formula=5361035.2021, analytical_mac_reduction_vs_detector_alone=0.2729
- **two_stage_preictal_only**：sn_patient_macro=0.4412, sn_fold_micro=0.4082, far_patient_macro=0.6643, far_pooled_fold_domains=0.5267, latency_patient_macro=66.7912, total_false_events=502, total_false_monitoring_hours=953.1458, detector_active_fraction_patient_macro=0.0584, analytical_avg_macs_paper_runtime_formula=2713827.3385, analytical_mac_reduction_vs_detector_alone=0.6319

## calibrate_oof
- **prediction_preictal**：sn_patient_macro=0.0833, sn_fold_micro=0.0714, far_patient_macro=0.2496, far_pooled_fold_domains=0.1584, auc_oof_patient_macro=0.7116, mean_lead_sec_over_predicted=1220.7333, total_false_events=141, total_false_hours=890.2420
- **detector_alone**：sn_patient_macro=0.5840, sn_fold_micro=0.5612, far_patient_macro=9.1658, far_pooled_fold_domains=8.7332, latency_patient_macro=56.2558, total_false_events=8324, total_false_monitoring_hours=953.1458
- **two_stage_paper_fig5_ictal_tolerant**：sn_patient_macro=0.1783, sn_fold_micro=0.1837, far_patient_macro=0.4299, far_pooled_fold_domains=0.2938, latency_patient_macro=17.5714, total_false_events=280, total_false_monitoring_hours=953.1458, detector_active_fraction_patient_macro=0.0322, analytical_avg_macs_paper_runtime_formula=2584453.7656, analytical_mac_reduction_vs_detector_alone=0.6495
- **two_stage_preictal_only**：sn_patient_macro=0.0733, sn_fold_micro=0.0612, far_patient_macro=0.0983, far_pooled_fold_domains=0.0525, latency_patient_macro=4.8333, total_false_events=50, total_false_monitoring_hours=953.1458, detector_active_fraction_patient_macro=0.0074, analytical_avg_macs_paper_runtime_formula=2461678.7088, analytical_mac_reduction_vs_detector_alone=0.6661
