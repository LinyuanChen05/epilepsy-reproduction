# PDNet Prediction｜CHB-MIT 患者内发作前预测

本包用于离线科研实验。主脚本可独立运行，沿用原工程 `pdnet_full.py` 的 SharedStem 和 PredictionHead（共 15,146 个可训练参数），只训练预测分支。无需导入旧工程，也不修改旧代码和缓存。没有包含 CHB-MIT 数据、预训练权重或实测结果。

## 1　环境与数据

推荐 Python 3.10+、NumPy 1.22+、PyTorch 2.1+，已安装这两项依赖时无需重装。需要 CUDA 时使用与你的 GPU 驱动兼容的 PyTorch 版本。下列命令均在解压后的目录内运行。

```bash
python -B test_prediction.py
python pdnet_prediction.py --help
```

测试仅使用自动生成的模拟信号，验证代码流程。默认用 CPU，Linux 下可用 `TEST_GPU=0 python -B test_prediction.py` 测试可见的第一张 GPU。若系统临时目录受限，可指定 `PDNET_TEST_DIR=./test_work`，此时会保留模拟测试文件。

默认数据根目录为 `~/simulation/epilepsy_repro_full/pdnet`，可用 `--root` 指向其他位置。目录结构与原工程的 `repro_data.py --paper pdnet` 一致。

```text
pdnet/
  chb01/
    meta.json
    chb01_01.npy
    chb01_02.npy
    ...
  chb02/
    ...
```

每个缓存为 int16 数组，形状 [16, 采样点数]，256 Hz，0.5–45 Hz，按 meta.json 的 scale 恢复为微伏。导联顺序须与主脚本 CHANNELS 一致。原始 EDF 还未转换时可使用原项目提供的预处理脚本，此包不含 EDF 转换器。

## 2　推荐运行顺序

先检查分组，再跑小实验。输出目录必须为空或不存在，保留旧实验时换一个新目录。

```bash
python pdnet_prediction.py --patients all --audit --out runs/audit
python pdnet_prediction.py --patients chb01 --epochs 2 --max-folds 1 --out runs/smoke
python pdnet_prediction.py --patients chb01,chb03,chb10 --out runs/pilot
python pdnet_prediction.py --patients all --out runs/full
```

- `all` 固定使用原工程的 20 人名单。默认只跑 chb01。用 `--gpu -1` 强制 CPU，`--gpu 0` 使用第一张可见 GPU。显存紧张时可加 `--batch-size 32`。默认单进程读取，可在 Linux 上试用 `--workers 2`。
- 同一实验中断后，使用完全相同的参数和输出目录，追加 `--resume`。程序跳过已写完的折，中断的折从头训练。变更数据或代码后使用新目录。不要并发写同一目录。
- 审计结果保存在 `audit.json`。counts 依次为训练、验证、测试三组窗口数，其中 -1 为未标注、0 为间期、1 为发作前。排除区间不计入 counts。若文件缺失或某折无法训练，程序保留可用结果，写入 problems 并以非零状态结束。此时不可将结果称为完整队列成绩。

## 3　如何判读实验

| 文件 | 关键信息 |
|---|---|
| config.json、audit.json | 实验参数、数据覆盖情况、无法运行的折 |
| summary.json | complete、命中数、已评估事件数、已知事件数、每小时误报、提前量中位数、分患者结果 |
| chb01/fold_00/metrics.json | 三组文件列表、训练曲线、所选轮次与阈值、逐事件命中及报警时间 |
| chb01/fold_00/scores.npz | 测试概率 pred、标签 labels、文件索引 file_index、文件名 files、全局 times 和文件内 local_sec |
| chb01/fold_00/model.pt | 该折的预测模型、输入约定和报警参数，用于回放 |

检查 `complete` 与 `problems` 后再看指标。complete 只针对本次指定的患者。sensitivity 是按全部已评估发作汇总的事件灵敏度，patient_mean_sensitivity 是有结果的患者灵敏度均值。两项取值范围为 0 到 1。目标为前者严格大于 0.90 时，需同时报告 hits/events、far_h、inter_hours 和 median_lead_sec。没有间期暴露时 FAR 为 null，无命中时提前量为 null。模拟测试的数值不能用于课题报告。

## 4　评估约定与原工程差异

1. 每名患者单独训练。每个有发作的 EDF 形成一组，同文件内间隔不足 30 分钟的发作合并。无发作 EDF 按有效间期时长分给各组。轮流留一组测试，按循环顺序在剩余组中选首个能使训练和验证均有两类样本的组做验证。至少需要 3 个独立的发作 EDF。同一折内三组文件互斥，每个 EDF 仅在一个外层折中测试。该方案是回顾性分组交叉验证，不等于按时间向未来预测的前瞻验证。
2. 默认命中区间为发作前 300 秒至发作开始前，左闭右开。报警时间取最后一个已完成窗口的结束时间。正样本要求整个 2 秒窗口在区间内且结束时间严格早于右端点。间期数据需在所有发作前后 2 小时以外。更早的同文件发作前片段在 2 小时内作为未标注数据，排除发作和发作后 5 分钟。文件开头历史不足的事件仍保留在分母里，并标记 full_history。缓存 offset 沿用原工程的拼接时间，不能恢复采集空档。
3. 使用固定预测区间，未使用论文自适应 SOP。默认允许很短的提前量。若要求提前至少 5 分钟，可预先指定 `--sph-sec 300 --sop-sec 1800`，此时训练正窗和命中区间同时改为发作前 35 至 5 分钟。不同区间、文件分组、预测单分支和联合训练的结果需分别报告。此代码不构成原论文 95% 的复现。
4. 训练默认用逆频率加权 Focal Loss，gamma 为 2。每个训练窗口每轮最多出现一次，时间集成按已完成轮次修正偏差，动量 0.6，默认仅对未标注样本施加一致性损失。验证窗口 AUC 选最佳轮次，默认最多 30 轮、耐心值 6 轮。测试集不参与选择。
5. 每个 EDF 单独投票，最近 15 个完整窗口中至少 9 个越过阈值时激活，连续激活只在起点报警一次。仅在验证集搜索阈值 0.01–1.00，默认要求每小时间期误报数 ≤ 0.05、间期激活时间占比 ≤ 5%，优先选择命中多、误报少、激活占比低的阈值。1.01 表示所有正常阈值都不满足约束，停报并如实计入漏报。验证时间较短时，零误报不能证明真实误报率很低。
6. FAR 只统计起点落在合格间期内的报警事件，分母为对应的间期小时。其他时段的报警保存在 alarms 中。active_all 是全部窗口的激活占比。旧脚本可能按连续阳性窗口累计多次误报，数字不宜直接对比。
7. 阈值和投票只使用截至当前的窗口。原有缓存可能采用整段双向滤波，本包只用于离线实验。实时应用须另外采用因果预处理、重新训练验证并测试实际时延。不可用于临床决策。

## 5　对照实验和单文件推理

每次只改变一个因素，使用相同患者、数据分组和随机种子。先在开发数据上比较，最终评估前锁定方案。请勿依据测试集反复选择最优配置。

```bash
python pdnet_prediction.py --patients chb01 --out runs/balanced
python pdnet_prediction.py --patients chb01 --weighting original --out runs/original_weight
python pdnet_prediction.py --patients chb01 --scope all --out runs/all_mse
python pdnet_prediction.py --patients chb01 --mse 0 --out runs/no_mse
```

original 仅恢复原代码的类别权重公式，其他流程仍是当前实现。可在 metrics.json 的 files.test 中找到可回放的文件名。把下面示例的文件名换成相应文件。单文件推理没有 meta.json 校验，需自行确保患者、滤波、导联顺序和量化比例与训练相同。

```bash
python pdnet_prediction.py --checkpoint runs/balanced/chb01/fold_00/model.pt \
  --predict ~/simulation/epilepsy_repro_full/pdnet/chb01/chb01_01.npy \
  --out runs/replay
```

输出 JSON 中的 times_sec 为文件内窗口结束时间，pred 为概率，alarms_sec 为合并后的报警起点。只能用留出的文件做性能评估。
