# 代码包快速入口

配套报告：`癫痫预警脑机接口算法训练与部署报告20261230.docx`（rev67）。

- 详细文档：请先阅读 `代码说明.md`（纯文本/Markdown 阅读器直接打开）或同目录下的 `代码说明.docx`（用 Word 打开，内容与 `代码说明.md` 相同）。
- 哈希核对：21 个 `.py` 文件与 `SHA256SUMS.txt` 中的 SHA-256 一一对应。Linux 下在本目录执行 `sha256sum -c SHA256SUMS.txt`，21 行全部显示 `OK` 即完整。
- 目录约束：21 个 `.py` 必须保持平铺在同一目录，不要改名、移入子文件夹或修改内容（多数脚本按同目录文件做 SHA-256 锁定校验）。
- 依赖安装：`pip install -r requirements.txt`（仅 `numpy`、`torch`、`mne` 三个第三方包）；正式环境为服务器 `~/seizure-env`。
- 自检示例：`python -B fix_width_ablation_4emit_eval_v2_20261230.py --self-test`（所有脚本均有 `--self-test`）。
- 训练用卡：训练脚本 `--gpu 2` 或 `--gpu 3` 且 `unset CUDA_VISIBLE_DEVICES`；纯 CPU 离线评估脚本自动禁用 CUDA。重跑请使用全新 `--out` 并设置独立的 `FIX_REVIEW_DIR`（见 `代码说明.md` 第 2、4 节）。
