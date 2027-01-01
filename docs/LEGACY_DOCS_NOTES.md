# 早期代码说明文档阅读注意事项

仓库保留了早期代码包自带的 `README.md`、`ALL_COMMANDS.md`、`CODE_AND_RESULTS.md`（在 `code/early_schemeA_bundle/`、`code/schemeA_epilepsy_github_snapshot/` 中）以及 Markdown 版代码说明（`docs/code_guides/`）。阅读时注意：

1. 早期文档里的**泊松随机 `p` 值（如 `p=5.32e-20`）不作为最终正式显著性证据**；正式结论统一用循环时间平移双尺度检验（B=5000，fold/patient 两尺度）。
2. 文档中的 `~/simulation/...`、`~/seizure-env`、`~/code/epilepsy` 是原服务器路径；在新机器复现时按你的实际目录调整。
3. 服务器原始数据打包脚本 `code/early_schemeA_bundle/PACKAGE_SERVER_DATA.sh` 生成的就是 `epilepsy_results_and_probs.tar.gz`（排除 `.npy` 缓存和 `.pt` 权重的概率与结果包）。
4. 早期文档 `DATA_MANIFEST.md` 中的原服务器 IP 在仓库**解压副本**里已替换为 `<SERVER_IP>`（原始本地文件未改动）；纯代码原 zip `archives/initial_schemeA_code/epilepsy_code_all.zip` 内不含该 IP。
