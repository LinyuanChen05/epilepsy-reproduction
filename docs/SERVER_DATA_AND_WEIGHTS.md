# 大数据文件（逐窗概率 npz、服务器权重 pt、EEG 缓存）位置与 GitHub Releases 分发指南

## 1. 已经在本机的方案 A 大数据包（无需再从服务器下载）

文件位置（在本机硬盘上，**不在 git 仓库文件夹内**，避免误提交）：
- 完整压缩包：`C:\Users\天选5pro\Documents\Qoder\2026-12-02\33f42957\epilepsy_delivery\epilepsy_results_and_probs.tar.gz`
  - 字节数：`2225858891`，SHA-256：`8b6a52ad9e215ea1d40892a133df8718555eca924becd4268f69a5ed1702d575`
  - 内容：`1248` 个 `.npz` 逐窗概率数组（解压后约 2.17 GB）+ `711` 个 `.json` + `5` 个 `.csv` + 1 个 `.log`（**不含 `.pt` 权重，也不含 `.npy` 原始缓存**）。
  - 其中所有 JSON/CSV/log **已经提取并收进本 git 仓库**的 `data/schemeA_delivery_non_npz/`。

已为你预先切好的两个分卷（**上传 GitHub Releases 就用这两个文件**）：

| 附件文件名 | 本机完整路径 | 大小 | SHA-256 |
|---|---|---|---|
| `epilepsy_results1.part-aa` | `C:\Users\天选5pro\Documents\Qoder\2026-12-02\33f42957\epilepsy_delivery\epilepsy_results1.part-aa` | 1,887,436,800 B（1.80 GB / 1800 MiB，小于 GitHub 单个 Release 附件 2 GiB 上限） | `0500ab2a26e24bc7b7a75f391823d4778994359fb1f2ee58304f971e8c67d837` |
| `epilepsy_results2.part-ab` | `C:\Users\天选5pro\Documents\Qoder\2026-12-02\33f42957\epilepsy_delivery\epilepsy_results2.part-ab` | 338,422,091 B（322.7 MB） | `dffec5b31104b87982bcb8b6f5ff67d6922c088145a3fa3d44b15bbda871ad4a` |

已实测验证：`part-aa` 与 `part-ab` 按顺序直接拼接，字节数与 SHA-256 和完整 `epilepsy_results_and_probs.tar.gz` **完全一致**。

### 用 GitHub 网页上传这两个大附件（纯图形界面，最简单）

1. 先把本仓库代码推到 GitHub（见根 `README.md`）。
2. 打开你的 GitHub 仓库网页 → 右侧 **Releases** → **Create a new release**（或 **Draft a new release**）。
3. **Choose a tag** → 输入 `v1.0-data` 并选 **Create new tag: v1.0-data on publish**；Title 填 `Scheme A probabilities and results (v1.0)`。
4. 把下面这两个文件一起拖进页面底部的 **Attach binaries by dropping them here or selecting them** 区域（或点击 `selecting them` 多选）：
   - `C:\Users\天选5pro\Documents\Qoder\2026-12-02\33f42957\epilepsy_delivery\epilepsy_results1.part-aa`
   - `C:\Users\天选5pro\Documents\Qoder\2026-12-02\33f42957\epilepsy_delivery\epilepsy_results2.part-ab`
   等两个文件都显示绿色上传完成（大文件上传需要几分钟，别中途关页面）。
5. 点 **Publish release**。然后把该 Release 页面地址（形如 `https://github.com/你的用户名/仓库名/releases/tag/v1.0-data`）补充到根 `README.md` 对应位置，或提交代码时写进说明。

### 别人（或你在另一台电脑）下载后如何还原

把两个附件下载到同一个文件夹，然后运行本仓库自带工具（自动合并 + 核对字节数与 SHA-256，可选自动解压）：
```bash
# 合并并校验（0 退出码且打印 SHA256_OK 即通过）
python tools/merge_and_verify_schemeA_probs.py --parts-dir "<下载目录>" --out "<下载目录>/epilepsy_results_and_probs.tar.gz"
# 合并、校验并直接解压到指定目录
python tools/merge_and_verify_schemeA_probs.py --parts-dir "<下载目录>" --extract-to "<解压目标目录>"
```

## 2. 仍然只在服务器上的大文件（本机没有）

以下内容本机磁盘上没有，仍保存在原服务器（把 `<USER>`、`<SERVER_IP>` 换成你自己的账号与服务器地址，密码只在 SSH 交互提示时输入）：

| 服务器路径 | 内容 | 如何获取 |
|---|---|
| `~/chb-mit/chbXX/` | 原始 CHB-MIT `.edf` EEG 与 summary 注释 | 公开数据建议从 PhysioNet（数据集名 `CHB-MIT Scalp EEG Database, v1.0.0`）自行下载，不建议二次分发原始 EEG |
| `~/simulation/epilepsy_repro_full/repnet/chbXX/`、`pdnet/chbXX/` | 方案 A int16 `.npy` 缓存与 `meta.json` | 可用 `repro_data.py` 从原始 EDF 重新生成，或按需 scp |
| `~/simulation/epilepsy_repro_full/*/检查点与 final`（如 `repnet_final/`、`pdnet_runs/` 内 `.pt`） | 方案 A 模型权重 `.pt`（当初打包时被 `--exclude='*.pt'` 排除） | 见下方 tar 命令 |
| `~/simulation/epilepsy_fix_20261229/p07_data/cache/pdnet`、`.../repnet` | 方案 B `float16-uV` 干净缓存 | 由 `fix_timeline_cache_20261229.py` 重新生成，或按需下载 |
| `~/simulation/epilepsy_fix_20261229/p05_pdnet/main_classbal_eq9/`（`folds/*.npz` 与 `.pt`） | 方案 B PDNet 正式 98 折逐窗概率 npz 与权重 | 见下方 tar 命令 |
| `~/simulation/epilepsy_fix_20261229/repnet_r1_loso/main_v4/` | 方案 B RepNet 正式 100 折逐窗概率 npz 与权重 | 见下方 tar 命令 |

服务器上打包模型权重 `.pt`（不含大缓存，写入服务器你自己的新目录）：
```bash
mkdir -p ~/release_bundles
find ~/simulation/epilepsy_repro_full -name '*.pt' -print0 | tar --null -czf ~/release_bundles/schemeA_ckpt_pt.tar.gz --files-from=-
find ~/simulation/epilepsy_fix_20261229 -name '*.pt' -print0 | tar --null -czf ~/release_bundles/schemeB_ckpt_pt.tar.gz --files-from=-
tar -czf ~/release_bundles/schemeB_pdnet_formal_probs.tar.gz -C ~/simulation/epilepsy_fix_20261229/p05_pdnet/main_classbal_eq9 folds --exclude='*.pt'
ls -lh ~/release_bundles
```
拉到本地（本地 PowerShell / 终端执行，`scp` 会交互提示输入密码）：
```bash
scp <USER>@<SERVER_IP>:release_bundles/schemeA_ckpt_pt.tar.gz .
scp <USER>@<SERVER_IP>:release_bundles/schemeB_ckpt_pt.tar.gz .
```
如果单个 tar 包超过 GitHub Releases 单附件 2 GiB 限制，可用 `split -b 1800M 文件.tar.gz 前缀.part-` 分卷后按上面同样方法上传，并在 Release 说明里附各分卷 SHA-256（`sha256sum 文件`）。
