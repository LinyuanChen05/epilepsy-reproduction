# 癫痫预测与检测复现：纯代码与实验数据包

本仓库收录癫痫预测与检测（RepNet-MMCD、PDNet 复现及两阶段门控对比）相关代码与实验数据文件，包含方案 A 与方案 B 及最初方案 A 的原始代码与结果数据，**不含论文报告**。模型权重和逐窗概率大数据通过 GitHub Releases 附件提供。

## 目录简介

| 路径 | 说明 |
|---|---|
| `code/` | 代码目录：最初方案 A 解包代码（`schemeA_initial_code_archive/`）、早期代码包与快照（`early_schemeA_bundle/` 等）、最初 PDNet 开发脚本（`schemeA_pdnet_initial_dev/`）、方案 B 与离线检验脚本（`server_and_fix_scripts/`，脚本说明见其中 `SCRIPTS_INDEX.md`） |
| `data/` | 本地实验结果数据（JSON、CSV、小型 npz、去重后的服务器 review zip 等）。其中 `schemeA_delivery_non_npz/` 是最初方案 A 数据包里的全部 JSON/CSV（717 个文件）；数据引用注意事项见 `data/DATA_README_AND_VALIDITY.md` |
| `archives/` | 原始代码 zip、代码提交包 zip 和早期 JSON 数据压缩包的原归档（字节未改动） |
| `docs/` | 代码说明（`code_guides/`）与大文件下载/服务器路径说明 |
| `tools/` | 哈希自检脚本 `verify_manifest.py` 与概率分卷合并工具 `merge_and_verify_schemeA_probs.py` |

## 模型权重与逐窗概率下载（GitHub Releases）

- 训练好的模型权重（847 个 `.pt`，含方案 B 正式 PDNet 98 折与 RepNet 100 折）：[Release v1.0-models](https://github.com/LinyuanChen05/epilepsy-reproduction/releases/tag/v1.0-models)
- 方案 A 逐窗概率数组（1,248 个 `.npz`，两个分卷）：[Release v1.0-probs](https://github.com/LinyuanChen05/epilepsy-reproduction/releases/tag/v1.0-probs)

概率分卷下载到同一目录后，运行下面命令自动合并、校验并解压：

```bash
python tools/merge_and_verify_schemeA_probs.py --parts-dir "<两个part所在目录>" --extract-to "<解压目标目录>"
```

## 环境与校验

- 安装 Python 依赖：`pip install -r requirements.txt`（模型训练需 GPU；离线重算脚本默认纯 CPU 运行）。原始 CHB-MIT EEG 请从 PhysioNet（数据集名 `CHB-MIT Scalp EEG Database`）获取。
- 仓库文件哈希自检：运行 `python tools/verify_manifest.py`，输出 `MANIFEST_OK` 即通过（Linux/macOS 也可运行 `sha256sum -c SHA256SUMS.txt`）。
