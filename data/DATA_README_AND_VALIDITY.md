# 数据目录说明与有效性边界（纯数据说明，不含报告）

本目录只收录**实验数据文件与运行记录**（JSON / CSV / 小型 npz / review zip 数据归档 / 运行日志 / 实验事件轨迹图）。不放 Word/PDF/LaTeX 报告，也不放报告配图。

## 目录清单

| 路径 | 内容 |
|---|---|
| `schemeA_delivery_non_npz/` | **最初方案 A 结果与概率大包 `epilepsy_results_and_probs.tar.gz` 里的全部非 `.npz` 数据**：711 个 `.json`（含各运行目录 `meta.json`、逐患者指标 JSON、阈值扫描/回放结果 JSON）+ 5 个 `.csv` + 1 个运行 `.log`，完全保留 tar 内 `epilepsy_repro_full/...` 原始相对目录 |
| `schemeA_delivery_manifest.json` / `schemeA_delivery_npz_index.json` | 上述 tar 包的 SHA-256、两个 Release 分卷的大小/SHA-256/本地原路径、717 个已提取文件的 SHA-256、以及 tar 内全部 **1248 个 `.npz`** 的文件名与字节大小索引 |
| `early_json_csv_extracted/` | 早期方案 A 服务器 JSON/CSV 归档解压（`pdnet_aggregate.json`、`pdnet_detection_far.json`、回放、原生 two-stage、各变体等，839 个文件） |
| `early_ablation_json_extracted/` | 早期额外消融（`raw16`、`longpre30` 等）JSON |
| `local_result_batches/` | 本地保存的早期离线批次、方案 B 早期 PD/RepNet `summary.json`、精确随机基线 JSON/CSV |
| `server_results_extracted/` | 方案 B 与后续各专项服务器离线检验 zip 解压出的 JSON/CSV/summary.md（Path A、overlap、OOF2b、rescore、异构、宽度、4 发射器、Pass 1–3 离线检验等） |
| `review_zips_dedup/` + `review_zips_index.json` | 全部服务器 review zip 原归档按 SHA-256 去重保存（28 个唯一 zip，原字节未动）；`review_zips_index.json` 给出每个原始来源路径对应的归档文件 |
| `timeline_audit/` | `timeline_audit.json` 与逐患者时间线审计 CSV（182/16/198 与合并 fold 核对来源） |
| `server_terminal_logs_from_chat/` | 用户在对话中粘贴的服务器终端运行记录（命令 + 控制台输出）15 份，`logs_index.json` 记录来源与 SHA-256 |
| `schemeA_initial_trace_plots/` | 最初 `epilepsy/` 目录下 3 张原始事件轨迹实验输出图（`event_trace.png` 等） |
| `reference_verification/` | 参考文献摘要/Crossref 核验 JSON 等核验数据 |
| `../archives/early_json_bundles/` | 早期 JSON 服务器打包原件 `.tar.gz`（字节未动） |
| `../archives/smoke_test_only_not_real_data/` | **仅为本机单元/冒烟测试的小样本输出**（合成波形的 score npz 和 summary json），文件名已标明 `SMOKE_TEST_ONLY`，**严禁当作真实 CHB-MIT 实验结果引用** |

## 关于 2 GB 逐窗概率 `.npz` 数据

`epilepsy_results_and_probs.tar.gz`（2.07 GiB，含 1248 个 `.npz` 概率数组）体积超过 GitHub git 单文件 100 MB 硬限制（也超过单个 Release 文件 2 GB 限制，因此必须用它已切好的两个分卷 `.part-aa` / `.part-ab` 上传到 **GitHub Releases 附件**）。
上传与下载合并步骤见根目录 `README.md` 与 `docs/SERVER_DATA_AND_WEIGHTS.md`。仓库内 `data/schemeA_delivery_non_npz/` 已经包含了该包里全部指标/元数据 JSON 与 CSV，无需下载大附件即可在 GitHub 网页直接查看所有数值结果。

## 有效性警示（避免误引旧数据）

1. **正式随机显著性证据只用循环时间平移双尺度检验**（B=5000，非泊松近似）。旧 `README`/`ALL_COMMANDS` 中的泊松 `p`（如 `5.32e-20`）不作正式显著性证据。
2. `random_repnet_r1_review.zip` 及旧 `random_baseline_v4`（`EXACT_MATCH=False`，`n_targets=98, obs=35`）为异常作废批次，**严禁引用**；有效 RepNet C0 随机基线用 `newrepnet_exact_random_review.zip` 与 rescore 结果。
3. `offline_metrics_review.zip` 对应 `fix_offline_metrics_20261229.py` 的 line-600 桥接指标 C/D 有已知 bug，**C/D 严禁引用**。
4. `pdnet_aggregate.json` 的 `detection_sensitivity` 是**逐折二值 `det_success` 的病人宏平均**（`0.9541666666666666 = 95.4167%`），不是窗口级灵敏度；窗口级 FAR 见 `pdnet_detection_far.json`（`window_far = 36.7997/h`）。
5. `data/schemeA_delivery_non_npz/` 中一些早期变体目录（如 `pdnet_leak_firstfold`、pilot 目录、`*_nochb04_*` 等）是早期排错/试跑/非正式配置，正式主结果请以 `pdnet_runs`（方案 A 主运行）、`repnet_patient_runs` 及 `SCRIPTS_INDEX.md` 标注的正式方案 B 结果为准。
