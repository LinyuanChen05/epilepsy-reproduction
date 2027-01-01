# 服务器与离线实验脚本索引（扁平目录）

本目录脚本在服务器/本地相互 import，且离线脚本会校验同目录模块 SHA-256，**请保持文件名和扁平结构不变**（离线脚本运行时需同目录有对应锁定模块）。

本地纯报告改稿/Word 批处理辅助脚本与代码打包脚本已按要求剔除（不属于实验代码）；早期代码版本生成器、画图脚本和本地数据小工具分别放在 `code/script_version_generators/`、`code/plot_scripts/`、`code/local_data_analysis/`。

| 脚本 | 分类 | SHA-256（前 16 位） | 大小 (KB) | 说明 |
|---|---|---|---:|---|
| `bench_deploy_latency_20261229.py` | additional_fix_or_eval_script | `c41f11947fdadc36` | 9.8 | 补充评估/部署基准脚本（含部分早期口径，注意对应数据说明） |
| `diag_pd_clock_p1_20270101.py` | superseded_or_failed_do_not_rerun | `0a5ff539d25cd148` | 16.4 | 历史旧版/失败/诊断脚本（保留作代码历史，禁止重跑） |
| `diag_pd_clock_p1_20270101_v2.py` | superseded_or_failed_do_not_rerun | `35f0af058df78d72` | 14.0 | 历史旧版/失败/诊断脚本（保留作代码历史，禁止重跑） |
| `fix_c2_lowthr_scan_20261230.py` | verified_offline_or_training | `4c118b76f787c0d4` | 11.3 | 已验证的正式离线重算/检验脚本（含推荐使用的 _v2 与 _v5） |
| `fix_common_20261229.py` | locked_core_module | `3598b99eeb740f69` | 50.8 | 锁定核心模块/正式主脚本（SHA-256 受离线脚本自检约束，勿改内容） |
| `fix_hetero_best2_rep005_pdoof4_20261231.py` | superseded_or_failed_do_not_rerun | `2bf9b220be3ef887` | 77.3 | 历史旧版/失败/诊断脚本（保留作代码历史，禁止重跑） |
| `fix_hetero_best2_rep005_pdoof4_v2_20261231.py` | verified_offline_or_training | `1cc73c69d3d27a8e` | 80.9 | 已验证的正式离线重算/检验脚本（含推荐使用的 _v2 与 _v5） |
| `fix_hetero_c2_convention_20261230.py` | verified_offline_or_training | `80d8d4eac0532128` | 38.1 | 已验证的正式离线重算/检验脚本（含推荐使用的 _v2 与 _v5） |
| `fix_hetero_repnet_pdnet_clean_20261230.py` | locked_core_module | `5dbad2c5567b9b10` | 55.0 | 锁定核心模块/正式主脚本（SHA-256 受离线脚本自检约束，勿改内容） |
| `fix_hetero_stage1_thr_scan_20261230.py` | verified_offline_or_training | `e9c7f0931c09d6a1` | 49.5 | 已验证的正式离线重算/检验脚本（含推荐使用的 _v2 与 _v5） |
| `fix_newpdnet_exact_random_20261229.py` | additional_fix_or_eval_script | `9ee777b33e419402` | 10.6 | 补充评估/部署基准脚本（含部分早期口径，注意对应数据说明） |
| `fix_newrepnet_exact_random_20261230.py` | verified_offline_or_training | `dfb749ae4571cd58` | 11.0 | 已验证的正式离线重算/检验脚本（含推荐使用的 _v2 与 _v5） |
| `fix_offline_metrics_20261229.py` | additional_fix_or_eval_script | `40f0f192e9d2cf43` | 93.7 | 补充评估/部署基准脚本（含部分早期口径，注意对应数据说明） |
| `fix_pdnet_det_oof2b_offline_20261230.py` | verified_offline_or_training | `1016b59487d84586` | 36.0 | 已验证的正式离线重算/检验脚本（含推荐使用的 _v2 与 _v5） |
| `fix_pdnet_det_overlap_4emit_20261231.py` | superseded_or_failed_do_not_rerun | `c580e54693db0259` | 76.7 | 历史旧版/失败/诊断脚本（保留作代码历史，禁止重跑） |
| `fix_pdnet_det_overlap_4emit_v2_20261231.py` | locked_core_module | `fa7655e9996de393` | 79.9 | 锁定核心模块/正式主脚本（SHA-256 受离线脚本自检约束，勿改内容） |
| `fix_pdnet_det_pathA_offline_20261230.py` | locked_core_module | `156d599e2f8c83e4` | 60.1 | 锁定核心模块/正式主脚本（SHA-256 受离线脚本自检约束，勿改内容） |
| `fix_pdnet_exact_random_20261229.py` | additional_fix_or_eval_script | `948b52e065181eb2` | 29.9 | 补充评估/部署基准脚本（含部分早期口径，注意对应数据说明） |
| `fix_pdnet_paper_20261229.py` | locked_core_module | `31fb31adadb581f2` | 62.9 | 锁定核心模块/正式主脚本（SHA-256 受离线脚本自检约束，勿改内容） |
| `fix_random_baseline_20261229.py` | additional_fix_or_eval_script | `e54b21b3291ce388` | 29.6 | 补充评估/部署基准脚本（含部分早期口径，注意对应数据说明） |
| `fix_repnet_deploy_20261229.py` | additional_fix_or_eval_script | `9c1a8abeb80958e7` | 51.2 | 补充评估/部署基准脚本（含部分早期口径，注意对应数据说明） |
| `fix_repnet_loso_20261229.py` | superseded_or_failed_do_not_rerun | `b4553e71c919f74f` | 80.2 | 历史旧版/失败/诊断脚本（保留作代码历史，禁止重跑） |
| `fix_repnet_loso_v2_20261230.py` | superseded_or_failed_do_not_rerun | `769f90b6f2c69a56` | 82.0 | 历史旧版/失败/诊断脚本（保留作代码历史，禁止重跑） |
| `fix_repnet_loso_v3_20261230.py` | superseded_or_failed_do_not_rerun | `10a8914a841feade` | 83.9 | 历史旧版/失败/诊断脚本（保留作代码历史，禁止重跑） |
| `fix_repnet_loso_v4_20261230.py` | locked_core_module | `f9a9d1cabf339d2b` | 85.5 | 锁定核心模块/正式主脚本（SHA-256 受离线脚本自检约束，勿改内容） |
| `fix_repnet_old_vs_new_postproc_20261230.py` | superseded_or_failed_do_not_rerun | `291091012553e1aa` | 48.9 | 历史旧版/失败/诊断脚本（保留作代码历史，禁止重跑） |
| `fix_repnet_old_vs_new_postproc_v2_20261230.py` | verified_offline_or_training | `46400bb3e5732b26` | 51.9 | 已验证的正式离线重算/检验脚本（含推荐使用的 _v2 与 _v5） |
| `fix_repnet_v4_rescore_conventions_20261230.py` | locked_core_module | `36aaf0db9a2ee403` | 100.4 | 锁定核心模块/正式主脚本（SHA-256 受离线脚本自检约束，勿改内容） |
| `fix_schemeA_circular_random_20261231.py` | superseded_or_failed_do_not_rerun | `d5b12d942baa23c4` | 107.7 | 历史旧版/失败/诊断脚本（保留作代码历史，禁止重跑） |
| `fix_schemeA_circular_random_v2_20261231.py` | superseded_or_failed_do_not_rerun | `11f118bdec2d0fbe` | 110.4 | 历史旧版/失败/诊断脚本（保留作代码历史，禁止重跑） |
| `fix_schemeA_circular_random_v3_20261231.py` | superseded_or_failed_do_not_rerun | `0e4b9ebc97fbaf73` | 121.0 | 历史旧版/失败/诊断脚本（保留作代码历史，禁止重跑） |
| `fix_schemeA_circular_random_v4_20261231.py` | superseded_or_failed_do_not_rerun | `1d6a323f8cdd1063` | 121.0 | 历史旧版/失败/诊断脚本（保留作代码历史，禁止重跑） |
| `fix_schemeA_circular_random_v5_20261231.py` | locked_core_module | `6f96dca67c8567d0` | 155.5 | 锁定核心模块/正式主脚本（SHA-256 受离线脚本自检约束，勿改内容） |
| `fix_timeline_cache_20261229.py` | locked_core_module | `81aae33c1641222d` | 27.4 | 锁定核心模块/正式主脚本（SHA-256 受离线脚本自检约束，勿改内容） |
| `fix_twostage_four_emitters_compare_20261230.py` | verified_offline_or_training | `9967c80b3e571b98` | 49.0 | 已验证的正式离线重算/检验脚本（含推荐使用的 _v2 与 _v5） |
| `fix_width_ablation_4emit_eval_20261230.py` | superseded_or_failed_do_not_rerun | `f5ac6e48d8146db2` | 21.3 | 历史旧版/失败/诊断脚本（保留作代码历史，禁止重跑） |
| `fix_width_ablation_4emit_eval_v2_20261230.py` | verified_offline_or_training | `b56981ac64338ac4` | 37.8 | 已验证的正式离线重算/检验脚本（含推荐使用的 _v2 与 _v5） |
| `offline_gap_mmcd_pair_20270101.py` | superseded_or_failed_do_not_rerun | `10bdc880095c9a2e` | 74.5 | 历史旧版/失败/诊断脚本（保留作代码历史，禁止重跑） |
| `offline_gap_mmcd_pair_20270101_v2.py` | verified_offline_or_training | `95574d603909bda4` | 77.3 | 已验证的正式离线重算/检验脚本（含推荐使用的 _v2 与 _v5） |
| `offline_gap_mmcd_pair_20270101_v3.py` | superseded_or_failed_do_not_rerun | `ce4f3d5fa57a6832` | 87.8 | 历史旧版/失败/诊断脚本（保留作代码历史，禁止重跑） |
| `offline_gap_mmcd_pair_20270101_v4.py` | superseded_or_failed_do_not_rerun | `d6d757866f6323f0` | 105.2 | 历史旧版/失败/诊断脚本（保留作代码历史，禁止重跑） |
| `offline_gap_mmcd_pair_20270101_v5.py` | verified_offline_or_training | `633bfe9c67318524` | 110.0 | 已验证的正式离线重算/检验脚本（含推荐使用的 _v2 与 _v5） |
| `probe_edf_meta_order_20270101.py` | readonly_probe | `fabda815e7fcb7c0` | 14.1 | 只读时钟/meta 审计探针 |
| `probe_pd_ictal_clock_20270101.py` | readonly_probe | `29bba753b8a92044` | 14.8 | 只读时钟/meta 审计探针 |
| `run_repnet_width_ablation_20261230.sh` | verified_offline_or_training | `e45827029132d6a7` | 5.9 | RepNet 三宽度消融服务器训练与评估主控 shell 脚本 |
