# 路线 A　PDNet 联合训练小实验

## 怎么运行

解压到新目录，或仅把 pdnet_route_a_joint.py 放到已有的 PDNet_Server_01，确保同目录有 pdnet_prediction.py 和 pdnet_route_a_sop.py。沿用原服务器的 seizure-env、V2 缓存和 V2 全量分折。默认 chb01、chb03、chb10，各 7 折。程序从头训练新模型，旧实验仅供读取。不要让两份任务同时写同一输出目录。

~~~bash
source ~/seizure-env/bin/activate
python pdnet_route_a_joint.py --check
CUDA_VISIBLE_DEVICES=2 nohup python -u pdnet_route_a_joint.py --alpha paper >> a3_paper.log 2>&1 &
tail -f a3_paper.log
~~~

按 Ctrl+C 退出日志查看。用以下命令看已完成的折。若任务已中断，重新执行原训练命令会跳过已经有 result.json 的折。

~~~bash
python pdnet_route_a_joint.py --alpha paper --summary
~~~

单变量对照只切换预测 Focal Loss 的类别权重，两个任务的输出目录独立。

~~~bash
CUDA_VISIBLE_DEVICES=3 nohup python -u pdnet_route_a_joint.py --alpha inverse >> a3_inverse.log 2>&1 &
python pdnet_route_a_joint.py --alpha inverse --summary
~~~

如需检查短流程，使用独立目录。结果只用于验证代码能运行。

~~~bash
CUDA_VISIBLE_DEVICES=2 python pdnet_route_a_joint.py --patients chb01 --max-folds 1 --epochs 2 --out ~/simulation/epilepsy_repro_full/a3_smoke
~~~

## 原文与实现

按 Qiu 等人 2025 年论文图 1、表 II、算法 1 及式（4）至（10）重建。未获得作者源码，以下细节属于复现选择。

- 同一个时间卷积网络逐导联处理 16 路信号，展平后接预测与检测头。ResConv5–7 以 1×1 投影对齐残差，卷积和全连接均无偏置。按每个分支均含共享层统计，预测有 5,336 个参数、2,424,960 次 MAC，检测有 44,568 个参数、7,373,504 次 MAC。计数不含激活、池化和残差加法。计算规模吻合不能证明结构唯一。
- Adam，学习率 0.001，每批 256，Dropout 0.5。每个训练窗口每轮最多出现一次。预测按原分布取样，检测每轮保留全部发作窗和等量随机非发作窗，按掩码参与联合损失。早停依据独立验证组预测 AUC，默认至多 30 轮，耐心值 6。噪声标准差 0.05 微伏，Temporal Ensembling 动量 0.6，第一轮关闭一致性损失，随后升至第 10 轮，最大权重 1。前期偏差修正使用已完成轮数。
- paper 使用训练有标签窗口的正样本比例作为正类系数，inverse 取其补数。默认按算法 1 仅在未标注样本上计算一致性损失。如需按正文覆盖全部预测样本，可另设 --scope all 并使用新 --out。
- 检测软标签为 11 类循环高斯，标准差取 1，类别 4 至 6 判定发作。发作前后各 300 秒均分为三段。文件内发作间的其余时间按前半段类别 10、后半段类别 0 处理，文件开始和纯正常文件使用 0，末次发作后恢复期结束后使用 10。式（9）印刷符号有歧义，采用非负 Gaussian Focal Loss，仅中心为正，其余位置按软标签衰减，按 11 类求均值。β=1.5，λ=3。
- 为与 V2 比较，外层保留整份 EDF 测试并单独留验证组。同一 EDF 内间隔小于 30 分钟合并。与原文每折训练 N−1 次发作的方式有区别。同一训练文件内，取发作前 1 小时首个未分配的有效报警，成功事件提前量均值作为 APT，无成功时主结果回退 300 秒，另报回退 3600 秒结果。每份文件重置报警状态，短历史保留在分母。不可据此声称完全复现原文。
- 预测使用 9/15 投票，只统计由未激活转为激活的时点。独立检测及两阶段结果也合并连续检测窗口，按检测开始时间评分。两阶段按时间顺序回放，可在发作开始后触发，允许触发窗立即做检测。未确认时至 SOP 超时关门，已确认时在首个阴性窗关闭。推理门控不读取发作标签。检测延迟由窗口结束时间计算，未计设备推理耗时。旧缓存可能使用整段双向滤波，仅适于离线研究。

## 判读

输出位于 ~/simulation/epilepsy_repro_full/pdnet_route_a_joint_01/paper 或 inverse。各折保存 model.pt、scores.npz、result.json。全程结束后写 summary.json。

1. 主对照是 fixed050 下的 adaptive，用固定 0.5 概率阈值和训练 APT。validation 使用验证组在固定 5 分钟区间选阈值，是附加分析。每个阈值下分别列出 fixed、adaptive 和 max60。请同时看 Sn、patientMean、FA、间期 FAR、allWarning、noAPT 和 incompleteHistory。allWarning 为报警后 SOP 覆盖区间的并集时长占全部记录的比例，matchedLead 仅累计成功报警提前量，两者不可互换。
2. 预测 FAR 的分母是合格间期时长。Detection alone 和 Two-stage 的分母是非发作时长，不与预测 FAR 横向比较。Two-stage 的命中可能发生在发作后，不计入预测成功。detector_fraction 来自离线回放，不代表实测功耗。
3. 与相同患者、相同分折和相同阈值策略下的 V2 比较。三名患者已经用于探索，不能当作未接触过的最终验证集。请在扩大范围前固定训练方案和主要指标，保留全部失败折。不能用放宽 SOP、事后选择阈值或筛选患者代替模型改进。
