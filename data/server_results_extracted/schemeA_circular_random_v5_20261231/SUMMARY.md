# 方案 A 正式主结果循环时间平移随机检验（B=5000，双尺度，纯 CPU 离线补算，v5）

- 随机重复次数 B=5000，随机种子基数 20261231；任务数：点/窗口环任务 31 个 + 事件包络圆环任务 4 个（含多终点与异构等价流稳健性合计 63 行指标记录）。
- 检验前预核验：全部任务的所有折均通过“s=0（或 d=0）观测命中/误报与已发布 JSON 逐折字段硬相等 + 独立字面参考函数多随机位移比对”，全部通过后才允许抽样；运行输出目录为全新目录，未修改任何锁定脚本或早期结果文件。
- `p_fold / p_pat` 中 `p_fold` 为逐折（或逐事件项）独立相位尺度、`p_pat` 为同患者共享相位尺度；双显著 = 两尺度 p 均 <0.05。
- 随机检验统计量与该行报告 Sn 口径一致：除 `det_success` 参考行为病人宏检出率外，其余各行随机 p 检验微平均 fold 命中率；两阶段行平移第一级预测报警序列（第二级检测固定）；PD 事件包络行平移事件包络。方案 A 异构行报告 MC 覆盖等价报警流中的保守 max-p（首选流 p 与范围见第 4 节）。
- 来源对账备注：repnet_patient_runs base: 逐折命中与逐折误报同 modes JSON 完全一致 93/93（汇总命中率/FPR 同 patient_aggregate.json 一致）；npz 重算原始报警时间戳列表与内存记录逐点相同折数 91/93；循环平移以 npz 复算报警窗口序列为平移对象、逐折指标对账为准。
- 来源对账备注：repnet_patient_runs mcd: 逐折命中与逐折误报同 modes JSON 完全一致 93/93（汇总命中率/FPR 同 patient_aggregate.json 一致）；npz 重算原始报警时间戳列表与内存记录逐点相同折数 91/93；循环平移以 npz 复算报警窗口序列为平移对象、逐折指标对账为准。
- 来源对账备注：repnet_patient_runs mmcd: 逐折命中与逐折误报同 modes JSON 完全一致 93/93（汇总命中率/FPR 同 patient_aggregate.json 一致）；npz 重算原始报警时间戳列表与内存记录逐点相同折数 91/93；循环平移以 npz 复算报警窗口序列为平移对象、逐折指标对账为准。
- 来源对账备注：repnet_patient_runs_strict_v2 base: 逐折命中与逐折误报同 modes JSON 完全一致 93/93（汇总命中率/FPR 同 patient_aggregate.json 一致）；npz 重算原始报警时间戳列表与内存记录逐点相同折数 93/93；循环平移以 npz 复算报警窗口序列为平移对象、逐折指标对账为准。
- 来源对账备注：repnet_patient_runs_strict_v2 mcd: 逐折命中与逐折误报同 modes JSON 完全一致 93/93（汇总命中率/FPR 同 patient_aggregate.json 一致）；npz 重算原始报警时间戳列表与内存记录逐点相同折数 93/93；循环平移以 npz 复算报警窗口序列为平移对象、逐折指标对账为准。
- 来源对账备注：repnet_patient_runs_strict_v2 mmcd: 逐折命中与逐折误报同 modes JSON 完全一致 93/93（汇总命中率/FPR 同 patient_aggregate.json 一致）；npz 重算原始报警时间戳列表与内存记录逐点相同折数 93/93；循环平移以 npz 复算报警窗口序列为平移对象、逐折指标对账为准。
- 来源对账备注：HET_FIX_ORIG 报警流组#0（代表参数 {'mode': 'mmcd', 'threshold': 0.1, 'k': 8, 'n': 10, 'refractory': 1800.0}）；sop 取自 JSON folds_detail.sop
- 来源对账备注：HET_FIX_STRICT 报警流组#0（代表参数 {'mode': 'mmcd', 'threshold': 0.1, 'k': 8, 'n': 10, 'refractory': 1800.0}）；sop 取自 JSON folds_detail.sop
- 来源对账备注：HET_FB_BOTH_ORIG 报警流组#0（代表参数 {'mode': 'mmcd', 'threshold': 0.1, 'k': 8, 'n': 10, 'refractory': 1800.0, 'det_prob_threshold': 0.0, 'det_min_windows': 1, 'gate_pred_threshold': 0.0, 'event_gap': 2.0, 'det_refractory': 30.0}）；sop 取自 JSON folds_detail.sop
- 来源对账备注：HET_FB_BOTH_STRICT 报警流组#0（代表参数 {'mode': 'mmcd', 'threshold': 0.1, 'k': 8, 'n': 10, 'refractory': 1800.0, 'det_prob_threshold': 0.0, 'det_min_windows': 1, 'gate_pred_threshold': 0.0, 'event_gap': 2.0, 'det_refractory': 30.0}）；sop 取自 JSON folds_detail.sop
- 来源对账备注：HET_FB_GATED 报警流组#0（代表参数 {'mode': 'mmcd', 'threshold': 0.1, 'k': 8, 'n': 10, 'refractory': 1800.0, 'det_prob_threshold': 0.8, 'det_min_windows': 2, 'gate_pred_threshold': 0.0, 'event_gap': 2.0, 'det_refractory': 30.0}）；sop 取自 JSON folds_detail.sop
- 来源对账备注：HET_CONF_C015 异构第一级流参数 {'mode': 'mmcd', 'threshold': 0.1, 'k': 8, 'n': 10, 'refractory': 1800.0}，JSON sop 固定目标窗，s=0 与多随机位移独立字面参考全折对账通过；HET_CONF_C015 报警流组#0（代表参数 {'mode': 'mmcd', 'threshold': 0.1, 'k': 8, 'n': 10, 'refractory': 1800.0}）；sop 取自 JSON folds_detail.sop
- 来源对账备注：HET_FIX_ORIG 报警流组#1（代表参数 {'mode': 'mmcd', 'threshold': 0.09, 'k': 8, 'n': 10, 'refractory': 1800.0}）；sop 取自 JSON folds_detail.sop
- 来源对账备注：HET_FB_BOTH_ORIG 报警流组#1（代表参数 {'mode': 'mmcd', 'threshold': 0.08, 'k': 8, 'n': 10, 'refractory': 1800.0, 'det_prob_threshold': 0.0, 'det_min_windows': 1, 'gate_pred_threshold': 0.0, 'event_gap': 2.0, 'det_refractory': 30.0}）；sop 取自 JSON folds_detail.sop
- 来源对账备注：HET_FB_BOTH_ORIG 报警流组#2（代表参数 {'mode': 'mmcd', 'threshold': 0.09, 'k': 8, 'n': 10, 'refractory': 1800.0, 'det_prob_threshold': 0.0, 'det_min_windows': 1, 'gate_pred_threshold': 0.0, 'event_gap': 2.0, 'det_refractory': 30.0}）；sop 取自 JSON folds_detail.sop
- 来源对账备注：HET_FB_BOTH_STRICT 报警流组#1（代表参数 {'mode': 'mmcd', 'threshold': 0.08, 'k': 8, 'n': 10, 'refractory': 1800.0, 'det_prob_threshold': 0.0, 'det_min_windows': 1, 'gate_pred_threshold': 0.0, 'event_gap': 2.0, 'det_refractory': 30.0}）；sop 取自 JSON folds_detail.sop
- 来源对账备注：HET_FB_BOTH_STRICT 报警流组#2（代表参数 {'mode': 'mmcd', 'threshold': 0.09, 'k': 8, 'n': 10, 'refractory': 1800.0, 'det_prob_threshold': 0.0, 'det_min_windows': 1, 'gate_pred_threshold': 0.0, 'event_gap': 2.0, 'det_refractory': 30.0}）；sop 取自 JSON folds_detail.sop
- 来源对账备注：HET_FB_GATED 报警流组#1（代表参数 {'mode': 'mmcd', 'threshold': 0.08, 'k': 8, 'n': 10, 'refractory': 1800.0, 'det_prob_threshold': 0.8, 'det_min_windows': 2, 'gate_pred_threshold': 0.0, 'event_gap': 2.0, 'det_refractory': 30.0}）；sop 取自 JSON folds_detail.sop
- 来源对账备注：HET_FB_GATED 报警流组#2（代表参数 {'mode': 'mmcd', 'threshold': 0.09, 'k': 8, 'n': 10, 'refractory': 1800.0, 'det_prob_threshold': 0.8, 'det_min_windows': 2, 'gate_pred_threshold': 0.0, 'event_gap': 2.0, 'det_refractory': 30.0}）；sop 取自 JSON folds_detail.sop

## 1. 新正文汇总表（拟新增为 表 3-15，置于 表 3-14 之后）

| 类别 | 工作点与口径 | 观测Sn(命中/分母) | 随机期望Sn | p_fold / p_pat | 双显著 |
|---|---|---|---|---|---|
| PD检测 | 事件级重叠豁免（表3-1行1） | 97.03% (98/101) | 14.48% (14.62折) | ≤0.0002 / ≤0.0002 | 是 |
| PD检测 | det_success 折二值宏口径（表3-1行2） | 95.42%(宏) | 13.10%(宏) | ≤0.0002 / ≤0.0002 | 是 |
| PD检测 | paper-style detector-only（表3-1行3） | 97.03% (98/101) | 14.50% (14.65折) | ≤0.0002 / ≤0.0002 | 是 |
| PD检测 | ResConv+GFL 变体事件级（表3-1行5） | 96.04% (97/101) | 28.16% (28.44折) | ≤0.0002 / ≤0.0002 | 是 |
| PD预测 | 固定0.5 自适应SOP（表3-3行1） | 29.70% (30/101) | 15.36% (15.52折) | ≤0.0002 / 0.0005999 | 是 |
| PD预测 | paper-style predictor（表3-3行2） | 44.55% (45/101) | 15.96% (16.12折) | ≤0.0002 / ≤0.0002 | 是 |
| RepNet | 原协议聚合 base（表3-7行1） | 81.72% (76/93) | 35.76% (33.26折) | ≤0.0002 / ≤0.0002 | 是 |
| RepNet | 原协议聚合 mcd（表3-7行2） | 82.80% (77/93) | 36.00% (33.48折) | ≤0.0002 / ≤0.0002 | 是 |
| RepNet | 原协议聚合 mmcd（表3-7行3） | 84.95% (79/93) | 37.12% (34.52折) | ≤0.0002 / ≤0.0002 | 是 |
| RepNet | 原协议固化 th=0.1 mmcd（表3-7行4） | 89.25% (83/93) | 43.84% (40.77折) | ≤0.0002 / ≤0.0002 | 是 |
| RepNet | strict 聚合 base（表3-7行5） | 82.80% (77/93) | 38.13% (35.46折) | ≤0.0002 / ≤0.0002 | 是 |
| RepNet | strict 聚合 mcd（表3-7行6） | 81.72% (76/93) | 38.21% (35.53折) | ≤0.0002 / ≤0.0002 | 是 |
| RepNet | strict 聚合 mmcd（表3-7行7） | 83.87% (78/93) | 39.04% (36.30折) | ≤0.0002 / ≤0.0002 | 是 |
| RepNet | strict 固化 th=0.1（表3-7行8） | 89.25% (83/93) | 47.19% (43.89折) | ≤0.0002 / ≤0.0002 | 是 |
| PD原生 | none 回放 Early Sn（Combined 同值） | 29.70% (30/101) | 15.47% (15.63折) | ≤0.0002 / 0.0007998 | 是 |
| PD原生 | raw both 回放 Rescue Sn | 67.33% (68/101) | 81.61% (82.43折) | 1 / 1 | 否 |
| PD原生 | raw both 回放 Combined Sn | 97.03% (98/101) | 97.03% (98.00折) | 1 / 1 | 否 |
| PD原生 | p≥0.70 门控回放 Rescue Sn | 37.62% (38/101) | 43.61% (44.05折) | 0.9986 / 0.998 | 否 |
| PD原生 | p≥0.70 门控回放 Combined Sn | 67.33% (68/101) | 59.03% (59.62折) | 0.0007998 / 0.0016 | 是 |
| PD原生 | paper-style Two-stage（包络） | 44.55% (45/101) | 7.73% (7.80折) | ≤0.0002 / ≤0.0002 | 是 |
| 异构A | 固定门控原协议流·第一级 Sn | 90.48% (76/84) | 45.22% (37.99折) | ≤0.0002 / ≤0.0002 | 是 |
| 异构A | 固定门控原协议流·two-stage Sn | 86.90% (73/84) | 44.49% (37.37折) | ≤0.0002 / ≤0.0002 | 是 |
| 异构A | 固定门控strict流·第一级 Sn | 90.48% (76/84) | 51.91% (43.61折) | ≤0.0002 / ≤0.0002 | 是 |
| 异构A | 固定门控strict流·two-stage Sn | 86.90% (73/84) | 50.97% (42.82折) | ≤0.0002 / ≤0.0002 | 是 |
| 异构A | 原协议流 fallback both Combined | 96.43% (81/84) | 96.43% (81.00折) | 1 / 1 | 否 |
| 异构A | strict 流 Early+ictal fallback | 96.43% (81/84) | 96.43% (81.00折) | 1 / 1 | 否 |
| 异构A | det_p=0.8,minW=2 门控 Combined | 86.90% (73/84) | 47.72% (40.09折) | ≤0.0002 / ≤0.0002 | 是 |
| 异构A | 置信度门控 c=0.15,uw=2 two-stage | 83.33% (70/84) | 46.01% (38.65折) | ≤0.0002 / ≤0.0002 | 是 |

## 2. 原表补丁映射（23 个单元格，全部已核验行键唯一）

| 表题前缀 | 行匹配 | 列1限定 | 列名 | 新值 | job_id |
|---|---|---|---|---|---|
| 表 3-1 | 事件级重叠豁免 |  | 随机p(fold/pat) | ≤0.0002 / ≤0.0002 | PD_DET_OV_MAIN |
| 表 3-1 | 窗口级检测参考 |  | 随机p(fold/pat) | ≤0.0002 / ≤0.0002 | PD_DET_AGG_DETSUCCESS |
| 表 3-1 | paper-style 回放内 detector-only |  | 随机p(fold/pat) | ≤0.0002 / ≤0.0002 | PD_DET_PAPER_DETONLY |
| 表 3-1 | ResConv+GFL 变体事件级检测 |  | 随机p(fold/pat) | ≤0.0002 / ≤0.0002 | PD_DET_RESCONV |
| 表 3-3 | 主运行固定 0.5 |  | 随机p(fold/pat) | ≤0.0002 / 0.0005999 | PD_PRED_MAIN05 |
| 表 3-3 | paper-style 回放内 predictor |  | 随机p(fold/pat) | ≤0.0002 / ≤0.0002 | PD_PRED_PAPER_PRED |
| 表 3-7 | 原协议默认聚合 | base | 随机p(fold/pat) | ≤0.0002 / ≤0.0002 | REP_AGG_原协议_base |
| 表 3-7 | 原协议默认聚合 | mcd | 随机p(fold/pat) | ≤0.0002 / ≤0.0002 | REP_AGG_原协议_mcd |
| 表 3-7 | 原协议默认聚合 | mmcd | 随机p(fold/pat) | ≤0.0002 / ≤0.0002 | REP_AGG_原协议_mmcd |
| 表 3-7 | 原协议主结果固化 |  | 随机p(fold/pat) | ≤0.0002 / ≤0.0002 | REP_SWEEP_ORIG |
| 表 3-7 | strict_v2 默认聚合 | base | 随机p(fold/pat) | ≤0.0002 / ≤0.0002 | REP_AGG_strict_v2_base |
| 表 3-7 | strict_v2 默认聚合 | mcd | 随机p(fold/pat) | ≤0.0002 / ≤0.0002 | REP_AGG_strict_v2_mcd |
| 表 3-7 | strict_v2 默认聚合 | mmcd | 随机p(fold/pat) | ≤0.0002 / ≤0.0002 | REP_AGG_strict_v2_mmcd |
| 表 3-7 | strict_v2 主结果固化 |  | 随机p(fold/pat) | ≤0.0002 / ≤0.0002 | REP_SWEEP_STRICT |
| 表 A-3 | 早期主报告事件级重叠豁免 |  | 随机期望命中 | 14.62 | PD_DET_OV_MAIN |
| 表 A-3 | 早期主报告事件级重叠豁免 |  | p_fold | ≤0.0002 | PD_DET_OV_MAIN |
| 表 A-3 | 早期主报告事件级重叠豁免 |  | p_pat | ≤0.0002 | PD_DET_OV_MAIN |
| 表 A-19 | 窄 8/16/32（原协议） |  | 随机p | ≤0.0002 / ≤0.0002 | REP_W8_ORIG |
| 表 A-19 | 基线 16/32/64（原协议） |  | 随机p | ≤0.0002 / ≤0.0002 | REP_SWEEP_ORIG |
| 表 A-19 | 宽 32/64/128（原协议） |  | 随机p | ≤0.0002 / ≤0.0002 | REP_W32_ORIG |
| 表 A-19 | 窄 8/16/32（strict） |  | 随机p | ≤0.0002 / ≤0.0002 | REP_W8_STRICT |
| 表 A-19 | 基线 16/32/64（strict） |  | 随机p | ≤0.0002 / ≤0.0002 | REP_SWEEP_STRICT |
| 表 A-19 | 宽 32/64/128（strict） |  | 随机p | ≤0.0002 / ≤0.0002 | REP_W32_STRICT |

## 3. 全部指标（主工作点行为论文采用 p；异构等价流 Alt 行为各流自身 p）

| job_id | metric | 观测Sn微(命中/折) | 随机期望命中 | p_fold | p_pat | 双显著 | obs_FA(随机均值FA) |
|---|---|---|---|---|---|---|---|
| PD_DET_AGG_DETSUCCESS | main | 97.03% (98/101) | 14.46 | ≤0.0002 | ≤0.0002 | 是 | — |
| PD_PRED_MAIN05 | main | 29.70% (30/101) | 15.52 | ≤0.0002 | 0.0005999 | 是 | 5931（117953.7） |
| PD_PRED_PAPER_PRED | main | 44.55% (45/101) | 16.12 | ≤0.0002 | ≤0.0002 | 是 | 5931（118196.2） |
| REP_AGG_原协议_base | main | 81.72% (76/93) | 33.26 | ≤0.0002 | ≤0.0002 | 是 | 0（887.0） |
| REP_AGG_原协议_mcd | main | 82.80% (77/93) | 33.48 | ≤0.0002 | ≤0.0002 | 是 | 0（884.8） |
| REP_AGG_原协议_mmcd | main | 84.95% (79/93) | 34.52 | ≤0.0002 | ≤0.0002 | 是 | 0（909.1） |
| REP_AGG_strict_v2_base | main | 82.80% (77/93) | 35.46 | ≤0.0002 | ≤0.0002 | 是 | 45（185.4） |
| REP_AGG_strict_v2_mcd | main | 81.72% (76/93) | 35.53 | ≤0.0002 | ≤0.0002 | 是 | 45（185.1） |
| REP_AGG_strict_v2_mmcd | main | 83.87% (78/93) | 36.30 | ≤0.0002 | ≤0.0002 | 是 | 47（186.4） |
| REP_SWEEP_ORIG | main | 89.25% (83/93) | 40.77 | ≤0.0002 | ≤0.0002 | 是 | 4（1009.1） |
| REP_SWEEP_STRICT | main | 89.25% (83/93) | 43.89 | ≤0.0002 | ≤0.0002 | 是 | 86（221.1） |
| REP_W8_ORIG | main | 88.17% (82/93) | 41.11 | ≤0.0002 | ≤0.0002 | 是 | 7（1021.6） |
| REP_W32_ORIG | main | 86.02% (80/93) | 39.82 | ≤0.0002 | ≤0.0002 | 是 | 1（1002.0） |
| REP_W8_STRICT | main | 88.17% (82/93) | 43.84 | ≤0.0002 | ≤0.0002 | 是 | 90（220.3） |
| REP_W32_STRICT | main | 88.17% (82/93) | 42.56 | ≤0.0002 | ≤0.0002 | 是 | 80（217.2） |
| PD_NAT_NAT_NONE | early | 29.70% (30/101) | 15.63 | ≤0.0002 | 0.0007998 | 是 | 5848（62210.6） |
| PD_NAT_NAT_NONE | rescue | 0.00% (0/101) | 0.00 | 1 | 1 | 否 | — |
| PD_NAT_NAT_NONE | combined | 29.70% (30/101) | 15.63 | ≤0.0002 | 0.0007998 | 是 | — |
| PD_NAT_NAT_BOTH_C | early | 29.70% (30/101) | 15.57 | ≤0.0002 | ≤0.0002 | 是 | 5848（61956.9） |
| PD_NAT_NAT_BOTH_C | rescue | 67.33% (68/101) | 82.43 | 1 | 1 | 否 | — |
| PD_NAT_NAT_BOTH_C | combined | 97.03% (98/101) | 98.00 | 1 | 1 | 否 | — |
| PD_NAT_NAT_GATE_C | early | 29.70% (30/101) | 15.58 | ≤0.0002 | 0.0005999 | 是 | 5848（62038.0） |
| PD_NAT_NAT_GATE_C | rescue | 37.62% (38/101) | 44.05 | 0.9986 | 0.998 | 否 | — |
| PD_NAT_NAT_GATE_C | combined | 67.33% (68/101) | 59.62 | 0.0007998 | 0.0016 | 是 | — |
| HET_FIX_ORIG | stage1 | 90.48% (76/84) | 37.99 | ≤0.0002 | ≤0.0002 | 是 | 4（889.1） |
| HET_FIX_ORIG | two_stage | 86.90% (73/84) | 37.37 | ≤0.0002 | ≤0.0002 | 是 | 2（307.1） |
| HET_FIX_STRICT | stage1 | 90.48% (76/84) | 43.61 | ≤0.0002 | ≤0.0002 | 是 | 74（196.5） |
| HET_FIX_STRICT | two_stage | 86.90% (73/84) | 42.82 | ≤0.0002 | ≤0.0002 | 是 | 37（78.5） |
| HET_FB_BOTH_ORIG | early | 86.90% (73/84) | 37.32 | ≤0.0002 | ≤0.0002 | 是 | 2（306.4） |
| HET_FB_BOTH_ORIG | rescue | 9.52% (8/84) | 43.68 | 1 | 1 | 否 | — |
| HET_FB_BOTH_ORIG | combined | 96.43% (81/84) | 81.00 | 1 | 1 | 否 | — |
| HET_FB_BOTH_STRICT | early | 86.90% (73/84) | 42.78 | ≤0.0002 | ≤0.0002 | 是 | 37（78.4） |
| HET_FB_BOTH_STRICT | rescue | 9.52% (8/84) | 38.22 | 1 | 1 | 否 | — |
| HET_FB_BOTH_STRICT | combined | 96.43% (81/84) | 81.00 | 1 | 1 | 否 | — |
| HET_FB_GATED | early | 86.90% (73/84) | 37.28 | ≤0.0002 | ≤0.0002 | 是 | 2（307.0） |
| HET_FB_GATED | rescue | 0.00% (0/84) | 2.80 | 1 | 1 | 否 | — |
| HET_FB_GATED | combined | 86.90% (73/84) | 40.09 | ≤0.0002 | ≤0.0002 | 是 | — |
| HET_CONF_C015 | two_stage | 83.33% (70/84) | 38.65 | ≤0.0002 | ≤0.0002 | 是 | 31（9.2） |
| HET_CONF_C015 | stage1 | 90.48% (76/84) | 43.53 | ≤0.0002 | ≤0.0002 | 是 | 74（196.7） |
| HET_FIX_ORIG__S1 | stage1 | 90.48% (76/84) | 38.16 | ≤0.0002 | ≤0.0002 | 是 | 4（890.1） |
| HET_FIX_ORIG__S1 | two_stage | 86.90% (73/84) | 37.55 | ≤0.0002 | ≤0.0002 | 是 | 2（307.8） |
| HET_FB_BOTH_ORIG__S1 | early | 86.90% (73/84) | 37.55 | ≤0.0002 | ≤0.0002 | 是 | 2（309.6） |
| HET_FB_BOTH_ORIG__S1 | rescue | 9.52% (8/84) | 43.45 | 1 | 1 | 否 | — |
| HET_FB_BOTH_ORIG__S1 | combined | 96.43% (81/84) | 81.00 | 1 | 1 | 否 | — |
| HET_FB_BOTH_ORIG__S2 | early | 86.90% (73/84) | 37.51 | ≤0.0002 | ≤0.0002 | 是 | 2（307.4） |
| HET_FB_BOTH_ORIG__S2 | rescue | 9.52% (8/84) | 43.49 | 1 | 1 | 否 | — |
| HET_FB_BOTH_ORIG__S2 | combined | 96.43% (81/84) | 81.00 | 1 | 1 | 否 | — |
| HET_FB_BOTH_STRICT__S1 | early | 86.90% (73/84) | 43.09 | ≤0.0002 | ≤0.0002 | 是 | 37（79.3） |
| HET_FB_BOTH_STRICT__S1 | rescue | 9.52% (8/84) | 37.91 | 1 | 1 | 否 | — |
| HET_FB_BOTH_STRICT__S1 | combined | 96.43% (81/84) | 81.00 | 1 | 1 | 否 | — |
| HET_FB_BOTH_STRICT__S2 | early | 86.90% (73/84) | 42.93 | ≤0.0002 | ≤0.0002 | 是 | 37（79.2） |
| HET_FB_BOTH_STRICT__S2 | rescue | 9.52% (8/84) | 38.07 | 1 | 1 | 否 | — |
| HET_FB_BOTH_STRICT__S2 | combined | 96.43% (81/84) | 81.00 | 1 | 1 | 否 | — |
| HET_FB_GATED__S1 | early | 86.90% (73/84) | 37.62 | ≤0.0002 | ≤0.0002 | 是 | 2（308.3） |
| HET_FB_GATED__S1 | rescue | 0.00% (0/84) | 2.70 | 1 | 1 | 否 | — |
| HET_FB_GATED__S1 | combined | 86.90% (73/84) | 40.31 | ≤0.0002 | ≤0.0002 | 是 | — |
| HET_FB_GATED__S2 | early | 86.90% (73/84) | 37.41 | ≤0.0002 | ≤0.0002 | 是 | 2（308.1） |
| HET_FB_GATED__S2 | rescue | 0.00% (0/84) | 2.76 | 1 | 1 | 否 | — |
| HET_FB_GATED__S2 | combined | 86.90% (73/84) | 40.17 | ≤0.0002 | ≤0.0002 | 是 | — |
| PD_DET_OV_MAIN | main | 97.03% (98/101) | 14.62 | ≤0.0002 | ≤0.0002 | 是 | 10842（11273.3） |
| PD_DET_PAPER_DETONLY | main | 97.03% (98/101) | 14.65 | ≤0.0002 | ≤0.0002 | 是 | 10842（11273.4） |
| PD_DET_RESCONV | main | 96.04% (97/101) | 28.44 | ≤0.0002 | ≤0.0002 | 是 | 46413（46802.5） |
| PD_PAPER_TWO_STAGE | main | 44.55% (45/101) | 7.80 | ≤0.0002 | ≤0.0002 | 是 | 3689（3950.9） |

## 4. 方案 A 异构第一级参数搜索与多等价报警流稳健性明细

口径说明：异构两阶段各折目标窗固定取已发布 JSON 的 `folds_detail.sop`（`[onset-sop, onset)`），第二级 PD 检测与全部标签固定，仅平移第一级报警流。参数搜索要求候选参数在该 JSON 全部共同患者全部折上的逐折命中/误报以及时间戳/区间级字段与 JSON 100% 相等。通过参数按实际报警窗口索引流 `w_al` 分组；首选组优先包含文档默认参数（`mmcd, th=0.1, k=8, n=10, refr=1800`）的组。对最多 8 个不同 `w_al` 组各跑完整双尺度 MC；正文 `表 3-15` 与汇总行的 `p_fold / p_pat` 采用这些 MC 覆盖等价流中的最大（最保守）p 值，`首选流 p` 与各流范围同时列出以便审计。

| 工作点 | 通过参数组数 | 不同w_al流总数 | 本次MC覆盖流数 | 是否截断 | 首选参数 |
|---|---|---|---|---|---|
| HET_FIX_ORIG | 2 | 2 | 2 | 否 | `{"mode": "mmcd", "threshold": 0.1, "k": 8, "n": 10, "refractory": 1800.0}` |
| HET_FIX_STRICT | 1 | 1 | 1 | 否 | `{"mode": "mmcd", "threshold": 0.1, "k": 8, "n": 10, "refractory": 1800.0}` |
| HET_FB_BOTH_ORIG | 6 | 3 | 3 | 否 | `{"mode": "mmcd", "threshold": 0.1, "k": 8, "n": 10, "refractory": 1800.0, "det_prob_threshold": 0.0, "det_min_windows": 1, "gate_pred_threshold": 0.0, "event_gap": 2.0, "det_refractory": 30.0}` |
| HET_FB_BOTH_STRICT | 6 | 3 | 3 | 否 | `{"mode": "mmcd", "threshold": 0.1, "k": 8, "n": 10, "refractory": 1800.0, "det_prob_threshold": 0.0, "det_min_windows": 1, "gate_pred_threshold": 0.0, "event_gap": 2.0, "det_refractory": 30.0}` |
| HET_FB_GATED | 3 | 3 | 3 | 否 | `{"mode": "mmcd", "threshold": 0.1, "k": 8, "n": 10, "refractory": 1800.0, "det_prob_threshold": 0.8, "det_min_windows": 2, "gate_pred_threshold": 0.0, "event_gap": 2.0, "det_refractory": 30.0}` |
| HET_CONF_C015 | 1 | 1 | 1 | 否 | `{"mode": "mmcd", "threshold": 0.1, "k": 8, "n": 10, "refractory": 1800.0}` |

| 工作点 | 指标 | 观测命中/折 | 首选流 p_fold / p_pat | MC 覆盖流 p_fold 范围 | MC 覆盖流 p_pat 范围 | 论文采用保守 p_fold / p_pat | 双显著 | 各覆盖流双显著结论一致 |
|---|---|---|---|---|---|---|---|---|
| HET_FIX_ORIG | stage1 | 76/84 | ≤0.0002 / ≤0.0002 | ≤0.0002~≤0.0002 | ≤0.0002~≤0.0002 | ≤0.0002 / ≤0.0002 | 是 | 是 |
| HET_FIX_ORIG | two_stage | 73/84 | ≤0.0002 / ≤0.0002 | ≤0.0002~≤0.0002 | ≤0.0002~≤0.0002 | ≤0.0002 / ≤0.0002 | 是 | 是 |
| HET_FIX_STRICT | stage1 | 76/84 | ≤0.0002 / ≤0.0002 | ≤0.0002~≤0.0002 | ≤0.0002~≤0.0002 | ≤0.0002 / ≤0.0002 | 是 | 是 |
| HET_FIX_STRICT | two_stage | 73/84 | ≤0.0002 / ≤0.0002 | ≤0.0002~≤0.0002 | ≤0.0002~≤0.0002 | ≤0.0002 / ≤0.0002 | 是 | 是 |
| HET_FB_BOTH_ORIG | combined | 81/84 | 1 / 1 | 1~1 | 1~1 | 1 / 1 | 否 | 是 |
| HET_FB_BOTH_ORIG | early | 73/84 | ≤0.0002 / ≤0.0002 | ≤0.0002~≤0.0002 | ≤0.0002~≤0.0002 | ≤0.0002 / ≤0.0002 | 是 | 是 |
| HET_FB_BOTH_ORIG | rescue | 8/84 | 1 / 1 | 1~1 | 1~1 | 1 / 1 | 否 | 是 |
| HET_FB_BOTH_STRICT | combined | 81/84 | 1 / 1 | 1~1 | 1~1 | 1 / 1 | 否 | 是 |
| HET_FB_BOTH_STRICT | early | 73/84 | ≤0.0002 / ≤0.0002 | ≤0.0002~≤0.0002 | ≤0.0002~≤0.0002 | ≤0.0002 / ≤0.0002 | 是 | 是 |
| HET_FB_BOTH_STRICT | rescue | 8/84 | 1 / 1 | 1~1 | 1~1 | 1 / 1 | 否 | 是 |
| HET_FB_GATED | combined | 73/84 | ≤0.0002 / ≤0.0002 | ≤0.0002~≤0.0002 | ≤0.0002~≤0.0002 | ≤0.0002 / ≤0.0002 | 是 | 是 |
| HET_FB_GATED | early | 73/84 | ≤0.0002 / ≤0.0002 | ≤0.0002~≤0.0002 | ≤0.0002~≤0.0002 | ≤0.0002 / ≤0.0002 | 是 | 是 |
| HET_FB_GATED | rescue | 0/84 | 1 / 1 | 1~1 | 1~1 | 1 / 1 | 否 | 是 |
| HET_CONF_C015 | stage1 | 76/84 | ≤0.0002 / ≤0.0002 | ≤0.0002~≤0.0002 | ≤0.0002~≤0.0002 | ≤0.0002 / ≤0.0002 | 是 | 是 |
| HET_CONF_C015 | two_stage | 70/84 | ≤0.0002 / ≤0.0002 | ≤0.0002~≤0.0002 | ≤0.0002~≤0.0002 | ≤0.0002 / ≤0.0002 | 是 | 是 |
