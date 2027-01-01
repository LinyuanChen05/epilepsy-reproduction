# 癫痫预测与检测复现：纯代码与实验数据包（不含报告）

本仓库按需求**只包含代码、实验数据文件和代码/数据说明**——**不包含任何 Word/PDF/LaTeX 论文报告、报告配图或报告排版工具**。完整包含了**最初方案 A 的原始代码与原始结果/概率数据**，以及后续方案 A 扩展代码、方案 B 锁定训练/离线代码和全部本地派生实验结果数据。

## 1. 最初方案 A 的代码与数据放在哪里（重点核对）

| 内容 | 本仓库位置 | 原始来源（本机原文件均未改动） |
|---|---|---|
| **最初方案 A 原始代码**（`epilepsy_code_all.zip` 原字节归档 + 28 个成员原样解包） | 原 zip：`archives/initial_schemeA_code/epilepsy_code_all.zip`<br>解包源码：`code/schemeA_initial_code_archive/`（含最早 `epilepsy/` 下 `train.py`、`data.py`、`eval_event.py`、`eval_twostage.py`、`train_detect.py`、`benchmark.py` 6 个原始脚本及首批 21 个 PDNet/RepNet/两阶段 `.py`） | `C:\Users\天选5pro\Documents\Qoder\2026-12-02\33f42957\epilepsy_code_all.zip`（SHA-256 `9588491c506cddf65540cb37cb34515f2209822b0a1835eb00386bd51ec31200`） |
| **最初 `epilepsy/` 原始 6 脚本与事件轨迹图** | `code/early_schemeA_bundle/legacy/`（6 脚本与最初字节一致）<br>`data/schemeA_initial_trace_plots/`（3 张原始轨迹图） | `C:\Users\天选5pro\Documents\Qoder\2026-12-02\33f42957\epilepsy` |
| **早期 `epilepsy_github` 代码快照**（含最早 `.gitignore` 与当时 README/命令文档，不含 `.git` 与报告 docx） | `code/schemeA_epilepsy_github_snapshot/` | `C:\Users\天选5pro\Documents\Qoder\2026-12-02\33f42957\epilepsy_github` |
| **最初 PDNet 服务器版开发脚本与原始 3 个代码 zip**（`pdnet_prediction.py`、`pdnet_route_a_sop.py`、`pdnet_route_a_joint.py`、`PDNet_A3.zip`、`PDNet_Prediction.zip`、`PDNet_Server_01.zip` 等） | `code/schemeA_pdnet_initial_dev/` | `C:\Users\天选5pro\Documents\Codex\2026-12-14\xia\outputs` |
| **最初方案 A 结果与概率数据**（`epilepsy_results_and_probs.tar.gz`：1248 个 `.npz` 概率 + 711 个 `.json` + 5 个 `.csv` + 1 个 `.log`） | **全部 JSON/CSV/log 已解出直接放进 git**：`data/schemeA_delivery_non_npz/`（717 个文件，GitHub 网页可直接查看）<br>`.npz` 清单与索引：`data/schemeA_delivery_npz_index.json` | `C:\Users\天选5pro\Documents\Qoder\2026-12-02\33f42957\epilepsy_delivery\epilepsy_results_and_probs.tar.gz`（SHA-256 `8b6a52ad9e215ea1d40892a133df8718555eca924becd4268f69a5ed1702d575`） |
| **1248 个逐窗概率 `.npz`（大附件，2.07 GiB）** | 按 GitHub 规则**不进 git 历史**，通过 **GitHub Releases 附件** 分发；上传用已切好的两个分卷（拼接后与本 tar 逐字节一致） | 两个分卷就在本机原路径（见 `docs/SERVER_DATA_AND_WEIGHTS.md`，无需额外复制 2 GB 文件） |

> **上传 GitHub 时请注意**：两个大分卷文件（1.80 GB 和 0.32 GB）**故意不放进本仓库文件夹**，留在上面的原始目录里。推送完代码后，在 GitHub 仓库网页 **Releases → Create a new release** 直接把这两个 `.part-aa`、`.part-ab` 拖进附件区上传即可（网页单个附件上限 2 GiB，两个都没超）。详细图文步骤和下载合并脚本用法见 **[`docs/SERVER_DATA_AND_WEIGHTS.md`](docs/SERVER_DATA_AND_WEIGHTS.md)**，仓库里也附了合并校验工具 `tools/merge_and_verify_schemeA_probs.py`。

## 2. 代码目录结构

```text
epilepsy_code_data/
├── README.md / requirements.txt / .gitignore / MANIFEST_SHA256.json / SHA256SUMS.txt
├── code/
│   ├── schemeA_initial_code_archive/    # 最初 epilepsy_code_all.zip 原样解包（28 个文件，含 epilepsy/ 6 原始脚本）
│   ├── schemeA_epilepsy_github_snapshot/# 早期 epilepsy_github 代码与命令文档快照（已剔除报告 docx 与中期 LaTeX）
│   ├── schemeA_pdnet_initial_dev/       # Codex 最初 PDNet 开发脚本 + PDNet_A3.zip 等 3 个原始代码 zip
│   ├── early_schemeA_bundle/            # 方案 A 扩展完整代码包（38 个 .py、legacy/、README/ALL_COMMANDS 等；剔除 paper/ 中期 LaTeX）
│   ├── server_and_fix_scripts/          # 方案 B 训练/缓存锁定模块 + 全部正式离线重算/检验脚本（45 个文件，扁平结构勿改名）
│   │   └── SCRIPTS_INDEX.md / .csv      # 脚本分类、完整 SHA-256 与“推荐 / 禁止重跑”说明
│   ├── local_data_analysis/             # 本地数据合并/校验/参数探针小工具（4 个 .py）
│   ├── plot_scripts/                    # 实验曲线绘制脚本（9 个 .py）
│   └── script_version_generators/       # 早期离线脚本版本生成器（3 个 .py，仅历史记录）
├── data/                                # 全部本地实验数据文件（详见 data/DATA_README_AND_VALIDITY.md）
│   ├── schemeA_delivery_non_npz/        # 最初 2 GB 方案 A 包内全部 711 JSON + 5 CSV + 1 日志（原始目录树）
│   ├── early_json_csv_extracted/        # 早期方案 A 服务器 JSON/CSV 解压（839 文件）
│   ├── early_ablation_json_extracted/   # 早期额外消融 JSON（69 文件）
│   ├── local_result_batches/            # 本地早期批次与方案 B summary JSON/CSV
│   ├── server_results_extracted/        # 方案 B 与后续离线检验解压结果（JSON/CSV/MD）
│   ├── review_zips_dedup/               # 28 个去重后的服务器 review zip 原归档 + review_zips_index.json
│   ├── timeline_audit/                  # 时间线与 fold 审计 JSON/CSV
│   ├── server_terminal_logs_from_chat/  # 15 份服务器真实运行终端日志 + 来源索引
│   ├── schemeA_initial_trace_plots/     # 最初 3 张实验事件轨迹图
│   └── reference_verification/          # 参考文献核验 JSON
├── archives/
│   ├── initial_schemeA_code/epilepsy_code_all.zip   # 最初代码 zip 原字节归档
│   ├── locked_code_zips/                           # 代码提交包_20261230.zip / _20261231.zip（原字节未改）
│   ├── code_pkg_20261230_unpacked/                 # 20261230 代码包解包目录（代码与代码说明）
│   ├── early_json_bundles/                         # 早期 JSON 服务器打包原件 .tar.gz（2 个）
│   └── smoke_test_only_not_real_data/              # 明确标注 SMOKE_TEST_ONLY 的本机合成测试小输出 zip（非真实实验数据）
├── docs/
│   ├── DATA 相关见 data/DATA_README_AND_VALIDITY.md
│   ├── SERVER_DATA_AND_WEIGHTS.md      # 大文件上传 Releases 步骤、下载合并方法、服务器权重/缓存拉取路径
│   ├── LEGACY_DOCS_NOTES.md            # 早期命令文档注意事项（泊松 p 不作正式证据等）
│   └── code_guides/                    # 纯 Markdown 代码说明（代码说明_20261230.md / 代码说明_20261231.md）
└── tools/
    ├── verify_manifest.py              # 全仓库文件 SHA-256 自检（跨平台，纯标准库）
    └── merge_and_verify_schemeA_probs.py # Release 分卷合并、SHA-256 校验与解压工具（带 --self-test）
```

> 按要求**未收录**的内容：所有报告（最终/历史 `.docx`、`.pdf`、英文 LaTeX 工程与 Overleaf zip、报告配图）、报告生成/改 Word 辅助脚本、代码 zip 内本来就不存在的模型权重 `.pt`（仍在服务器，拉取命令见 `docs/SERVER_DATA_AND_WEIGHTS.md`）、以及 Codex 本地测试用的 54 个合成 `.npy` 波形与 41 个临时测试 `.pt` 权重（纯假数据，原件仍在本机未删）。
> 早期 `code/early_schemeA_bundle/DATA_MANIFEST.md` 与快照里的同名文件含当时服务器 IP，**包内副本已替换为 `<SERVER_IP>`**；原始文件未动。

## 3. 完整性与安全检查

在本目录运行（跨平台，退出码 `0` 表示全部通过）：

```bash
python tools/verify_manifest.py
# 期望输出末尾包含 MANIFEST_OK，退出码为 0；非 0 说明有文件缺失或被改动
```

Linux/macOS 也可运行 `sha256sum -c SHA256SUMS.txt`。

本包构建时已自动验证：
- 仓库解包目录中 **0 个 PDF、0 个 Word（doc/docx）、0 个 PPT、0 个 LaTeX 文件**；全部 `.zip` 内部也检查不含任何论文报告（唯二例外是两个**锁定原字节未改**的代码 zip `代码提交包_20261230/20261231.zip` 内各自附带的代码使用说明 `代码说明.docx`，同一 zip 内已含等价 `代码说明.md`，不属于论文报告）。
- 所有单个文件 **< 50 MB**（远低于 GitHub 100 MB 硬限制，无需 Git LFS）。
- 最初 `code/schemeA_initial_code_archive/` 的 28 个文件与 `epilepsy_code_all.zip` 内成员**逐字节一致**。
- `data/schemeA_delivery_non_npz/` 中全部 **711 个 JSON 均通过 `json.loads` 解析**，且每个文件大小与 SHA-256 与 tar 包内成员一致。
- 方案 B 离线脚本（`_v5`、`_v2`）的 `LOCK_SHA` 锁定模块在本包扁平目录中**全部存在且 SHA-256 匹配**。
- 全部文本文件及所有 zip 内文本成员扫描：**0 密码/token、0 私钥、0 原服务器 IP**。
- 分卷 `part-aa + part-ab` 拼接字节流 SHA-256 与完整 tar.gz（`8b6a52ad9e215ea1d40892a133df8718555eca924becd4268f69a5ed1702d575`）一致。

## 4. 复现与运行提示

1. 安装依赖：`pip install -r requirements.txt`（训练用 CUDA GPU；所有 `offline_gap_mmcd_pair_20270101*.py` 强制 `CUDA_VISIBLE_DEVICES=-1` 纯 CPU）。
2. **离线重算前先看 `code/server_and_fix_scripts/SCRIPTS_INDEX.md`**：`superseded_or_failed_do_not_rerun` 分类下的 16 个旧版/失败脚本仅作代码历史保留，**不要重跑**。推荐使用的离线重算示例（在 `code/server_and_fix_scripts` 目录下运行）：
   ```bash
   python -B offline_gap_mmcd_pair_20270101_v2.py --self-test
   python -B offline_gap_mmcd_pair_20270101_v2.py --parts 2,3 --out ./runs_review/p23_v2_out --zip-out ./runs_review/p23_v2_review.zip

   python -B offline_gap_mmcd_pair_20270101_v5.py --self-test
   python -B offline_gap_mmcd_pair_20270101_v5.py --parts 1 --out ./runs_review/p1_v5_out --zip-out ./runs_review/p1_v5_review.zip
   ```
   （服务器完整训练与回放需先按 `docs/SERVER_DATA_AND_WEIGHTS.md` 准备原始 CHB-MIT EEG 和缓存/npz 路径。）
3. 引用数据前请阅读 `data/DATA_README_AND_VALIDITY.md` 的有效性警示（旧泊松 p、作废随机批次、line-600 C/D bug、`95.42%` 为宏平均 `det_success` 等）。

## 5. 上传到 GitHub 的步骤（两步：先推代码仓库，再传大附件 Release）

### 第一步：推送本仓库（GitHub Desktop 图形界面，最简单）

1. 打开 **GitHub Desktop** 并登录。
2. `File` → `Add local repository…`，选择本文件夹（若提示不是 git 仓库，点提示中的 `create a repository` 初始化本地仓库）。
3. 左下角填提交说明（如 `Add Scheme A/B code and derived data`）→ **Commit to main**。
4. 点顶部 **Publish repository**：填仓库名，按需选择 Public 或 Private → **Publish Repository**。全部文件都小于 5 MB，推送很快。

或者用 **本地 PowerShell** 命令（先在 GitHub 网页 `New repository` 建一个**不勾选 README** 的空仓库）：

```powershell
cd "C:\Users\天选5pro\Desktop\epilepsy_code_data"
git init
git branch -M main
git add .
git status
echo $LASTEXITCODE
git config user.name "你的GitHub用户名"
git config user.email "你的GitHub邮箱"
git commit -m "Add epilepsy reproduction code and experiment data"
git remote add origin <粘贴你在GitHub新建的空仓库HTTPS地址>
git push -u origin main
echo $LASTEXITCODE
```
- 说明：`git status` 和最后 `echo $LASTEXITCODE` 输出 `0` 即成功。首次 `git push` 会弹出浏览器登录授权窗口（Git Credential Manager），**不要把密码或 token 写进命令行**。`.gitignore` 已防止误提交那 2 个 GB 级分卷文件。

### 第二步：上传方案 A 逐窗概率大附件到 Releases

按 `docs/SERVER_DATA_AND_WEIGHTS.md` 第 1 节，在 GitHub 网页创建一个 Release（tag 如 `v1.0-data`），把这两个文件拖进附件区上传：
- `C:\Users\天选5pro\Documents\Qoder\2026-12-02\33f42957\epilepsy_delivery\epilepsy_results1.part-aa`
- `C:\Users\天选5pro\Documents\Qoder\2026-12-02\33f42957\epilepsy_delivery\epilepsy_results2.part-ab`

上传完成后把 Release 链接发给别人即可，他们用 `tools/merge_and_verify_schemeA_probs.py` 一行命令就能合并、校验并解压全部 1248 个概率 `.npz`。

---

## 大附件下载：训练好的模型与逐窗概率数据（GitHub Releases）

代码与本地派生指标数据都在本仓库内；模型权重（847 个 `.pt`）与方案 A 逐窗概率大数组（1,248 个 `.npz`）体积较大，放在 Releases 附件中：

- **训练好的模型权重（847 个 `.pt`）**：见 [Release v1.0-models](https://github.com/LinyuanChen05/epilepsy-reproduction/releases/tag/v1.0-models)。
  - `schemeB_PDNet_main_classbal_eq9.tar.gz`：方案 B 正式 PDNet 全部 98 折权重（98 个 `.pt`）。
  - `schemeB_RepNet_main_v4.tar.gz`：方案 B 正式 RepNet（`main_v4`）全部 100 折权重（100 个 `.pt`）。
  - `schemeB_other_runs_pt.tar.gz`：方案 B 宽度消融窄模型（`w8_16_32`）与宽模型（`w32_64_128`）各 100 折完整权重，以及历史与测试重训权重（共 406 个 `.pt`；smoke 目录仅测试用）。
  - `schemeA_all_pt_weights.tar.gz`：方案 A 已有完整预测/联合/部署模型及部分检测预训练/多头子模块权重（共 243 个 `.pt`）。
  - 校验压缩包可用随附的 `SHA256SUMS.txt`；Windows 10/11 与 Linux 均可用 `tar -xzf <包名>` 解压（解压后位于 `simulation/...` 目录结构）。
- **方案 A 逐窗概率数组（1,248 个 `.npz`）**：见 [Release v1.0-probs](https://github.com/LinyuanChen05/epilepsy-reproduction/releases/tag/v1.0-probs)。
  - 下载 `epilepsy_results1.part-aa` 与 `epilepsy_results2.part-ab` 到同一目录后，用本仓库脚本一键合并、核对 SHA-256 并解压：
    `python tools/merge_and_verify_schemeA_probs.py --parts-dir "<两个part所在目录>" --extract-to "<解压目标目录>"`
