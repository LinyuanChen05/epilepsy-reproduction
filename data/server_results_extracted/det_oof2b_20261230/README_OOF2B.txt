PDNet OOF2b 补充说明：OOF 候选剔除 sum_ictal_prob，只保留 argmax_ictal 与 max_ictal_prob。
- 命中/FA/随机检验规则与上一轮 fix_pdnet_det_pathA_offline_20261230.py 逐字相同（直接 hash-pin 导入其函数）。
- oof2b_summary.csv：18 行 = 前 6 行原 OOF2（含 sum，已与上一轮跨运行硬对账一致）+ 中间 6 行 OOF2b（refr30 固定，8 候选）+ 后 6 行 OOF3b（剔 sum 且开放 refr 0/10/30，24 候选）。
- OOF 选择严格物理隔离目标 fold 记录，仅用同病人其他 fold 的 OOF 流；无偏 OOF 每行附带延迟宏均值与命中折延迟中位数。
- oof_per_fold_results.csv 与 fixed_per_fold_results.csv 给出逐 fold 命中与延迟，可复核任意病人或选中配置组的表现。
