# 癫痫预警 BCI 项目：全部运行命令

## 0. 环境

```bash
cd ~/code/epilepsy
source ~/seizure-env/bin/activate
ulimit -n 65536
```

## 1. 数据缓存

```bash
python repro_data.py --paper repnet --workers 24
python repro_data.py --paper pdnet  --workers 24
python repnet_patch.py
```

## 2. RepNet

### 审计

```bash
python repnet_full.py --audit
```

### smoke

```bash
CUDA_VISIBLE_DEVICES=2 python repnet_full.py \
  --smoke \
  --out ~/simulation/epilepsy_repro_full/repnet_smoke \
  --gpu 0
```

### patient-specific LOSO 全量

```bash
mkdir -p ~/simulation/epilepsy_repro_full/repnet_patient_runs

CUDA_VISIBLE_DEVICES=2 nohup python repnet_full.py \
  --protocol patient \
  --patients chb13,chb01,chb10,chb03,chb16,chb18,chb08 \
  --resume \
  --out ~/simulation/epilepsy_repro_full/repnet_patient_runs \
  > ~/repnet_patient_a.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 nohup python repnet_full.py \
  --protocol patient \
  --patients chb20,chb22,chb02,chb05,chb09,chb11,chb14,chb17,chb19,chb21,chb23 \
  --resume \
  --out ~/simulation/epilepsy_repro_full/repnet_patient_runs \
  > ~/repnet_patient_b.log 2>&1 &
```

### 宽度消融（窄 8/16/32，基线仍是 16/32/64）

```bash
mkdir -p ~/simulation/epilepsy_repro_full/repnet_patient_runs_w8

CUDA_VISIBLE_DEVICES=2 nohup python repnet_full.py \
  --protocol patient \
  --widths 8,16,32 \
  --patients chb13,chb01,chb10,chb03,chb16,chb18,chb08 \
  --resume \
  --out ~/simulation/epilepsy_repro_full/repnet_patient_runs_w8 \
  --workers 2 --gpu 0 \
  > ~/repnet_w8_a.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 nohup python repnet_full.py \
  --protocol patient \
  --widths 8,16,32 \
  --patients chb20,chb22,chb02,chb05,chb09,chb11,chb14,chb17,chb19,chb21,chb23 \
  --resume \
  --out ~/simulation/epilepsy_repro_full/repnet_patient_runs_w8 \
  --workers 2 --gpu 0 \
  > ~/repnet_w8_b.log 2>&1 &
```

汇总和固定阈值：

```bash
python repnet_full.py --protocol patient --aggregate \
  --out ~/simulation/epilepsy_repro_full/repnet_patient_runs_w8

python sweep_repnet.py \
  --root ~/simulation/epilepsy_repro_full/repnet_patient_runs_w8 \
  --threshold 0.1 --k 8 --n 10 --mode mmcd
```

### 宽度消融（宽 32/64/128）

```bash
mkdir -p ~/simulation/epilepsy_repro_full/repnet_patient_runs_w32

CUDA_VISIBLE_DEVICES=2 nohup python repnet_full.py \
  --protocol patient \
  --widths 32,64,128 \
  --patients chb13,chb01,chb10,chb03,chb16,chb18,chb08 \
  --resume \
  --out ~/simulation/epilepsy_repro_full/repnet_patient_runs_w32 \
  --workers 2 --gpu 0 \
  > ~/repnet_w32_a.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 nohup python repnet_full.py \
  --protocol patient \
  --widths 32,64,128 \
  --patients chb20,chb22,chb02,chb05,chb09,chb11,chb14,chb17,chb19,chb21,chb23 \
  --resume \
  --out ~/simulation/epilepsy_repro_full/repnet_patient_runs_w32 \
  --workers 2 --gpu 0 \
  > ~/repnet_w32_b.log 2>&1 &
```

汇总和固定阈值：

```bash
python repnet_full.py --protocol patient --aggregate \
  --out ~/simulation/epilepsy_repro_full/repnet_patient_runs_w32

python sweep_repnet.py \
  --root ~/simulation/epilepsy_repro_full/repnet_patient_runs_w32 \
  --threshold 0.1 --k 8 --n 10 --mode mmcd
```

### 汇总

```bash
python repnet_full.py --protocol patient --aggregate \
  --out ~/simulation/epilepsy_repro_full/repnet_patient_runs
```

### 最终 k=8/threshold=0.1 固化

```bash
python sweep_repnet.py \
  --root ~/simulation/epilepsy_repro_full/repnet_patient_runs \
  --threshold 0.1 --k 8 --n 10 --mode mmcd
```

也可以复现 k=7/6 或其它阈值的对照：

```bash
python sweep_repnet.py --threshold 0.2 --k 8 --n 10
python sweep_repnet.py --threshold 0.4 --k 7 --n 10
python sweep_repnet.py --threshold 0.2 --k 6 --n 10
```

## 3. PDNet

### 审计

```bash
python pdnet_full.py --audit
```

### smoke

```bash
CUDA_VISIBLE_DEVICES=2 python pdnet_full.py \
  --smoke \
  --patients chb01 \
  --out ~/simulation/epilepsy_repro_full/pdnet_smoke \
  --gpu 0
```

### 正式全量：alpha=0.9, 30 epoch, threshold=0.5

```bash
mkdir -p ~/simulation/epilepsy_repro_full/pdnet_runs

CUDA_VISIBLE_DEVICES=2 nohup python pdnet_full.py \
  --shard 0 --num-shards 2 --resume \
  --alpha 0.9 --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_runs \
  > ~/pdnet_shard0.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 nohup python pdnet_full.py \
  --shard 1 --num-shards 2 --resume \
  --alpha 0.9 --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_runs \
  > ~/pdnet_shard1.log 2>&1 &
```

汇总：

```bash
python pdnet_full.py --aggregate \
  --out ~/simulation/epilepsy_repro_full/pdnet_runs
```

### 论文 alpha + 6 epoch 全量

```bash
mkdir -p ~/simulation/epilepsy_repro_full/pdnet_runs_auto6

CUDA_VISIBLE_DEVICES=2 nohup python pdnet_full.py \
  --shard 0 --num-shards 2 --resume \
  --epochs 6 --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_runs_auto6 \
  > ~/pdnet_auto6_shard0.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 nohup python pdnet_full.py \
  --shard 1 --num-shards 2 --resume \
  --epochs 6 --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_runs_auto6 \
  > ~/pdnet_auto6_shard1.log 2>&1 &
```

### 论文 alpha + 10 epoch 全量

```bash
mkdir -p ~/simulation/epilepsy_repro_full/pdnet_runs_auto10

CUDA_VISIBLE_DEVICES=2 nohup python pdnet_full.py \
  --shard 0 --num-shards 2 --resume \
  --epochs 10 --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_runs_auto10 \
  > ~/pdnet_auto10_shard0.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 nohup python pdnet_full.py \
  --shard 1 --num-shards 2 --resume \
  --epochs 10 --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_runs_auto10 \
  > ~/pdnet_auto10_shard1.log 2>&1 &
```

汇总：

```bash
python pdnet_full.py --aggregate --out ~/simulation/epilepsy_repro_full/pdnet_runs_auto6
python pdnet_full.py --aggregate --out ~/simulation/epilepsy_repro_full/pdnet_runs_auto10
```

### 论文 alpha + 30 epoch 全量

```bash
mkdir -p ~/simulation/epilepsy_repro_full/pdnet_runs_auto30

CUDA_VISIBLE_DEVICES=2 nohup python pdnet_full.py \
  --shard 0 --num-shards 2 --resume \
  --epochs 30 --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_runs_auto30 \
  > ~/pdnet_auto30_shard0.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 nohup python pdnet_full.py \
  --shard 1 --num-shards 2 --resume \
  --epochs 30 --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_runs_auto30 \
  > ~/pdnet_auto30_shard1.log 2>&1 &
```

汇总与扫描：

```bash
python pdnet_full.py --aggregate --out ~/simulation/epilepsy_repro_full/pdnet_runs_auto30
python sweep_pdnet.py --root ~/simulation/epilepsy_repro_full/pdnet_runs_auto30 --target-far 0.01
```

### 修正后的 MSE + pred-only 全量

```bash
mkdir -p ~/simulation/epilepsy_repro_full/pdnet_runs_predonly_mseall_auto10

CUDA_VISIBLE_DEVICES=2 nohup python pdnet_full.py \
  --shard 0 --num-shards 2 --resume \
  --pred-only --epochs 10 --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_runs_predonly_mseall_auto10 \
  > ~/pdnet_predonly_mseall_auto10_shard0.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 nohup python pdnet_full.py \
  --shard 1 --num-shards 2 --resume \
  --pred-only --epochs 10 --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_runs_predonly_mseall_auto10 \
  > ~/pdnet_predonly_mseall_auto10_shard1.log 2>&1 &
```

汇总与扫描：

```bash
python pdnet_full.py --aggregate --out ~/simulation/epilepsy_repro_full/pdnet_runs_predonly_mseall_auto10
python sweep_pdnet.py --root ~/simulation/epilepsy_repro_full/pdnet_runs_predonly_mseall_auto10 --target-far 0.01
```

### 单 fold：论文 alpha，epoch 5/6/7/8/9/10/30/50

```bash
for e in 5 6 7 8 9 10 30 50; do
  CUDA_VISIBLE_DEVICES=2 python pdnet_full.py \
    --patients chb03 \
    --max-folds 1 \
    --pred-only \
    --epochs $e \
    --pred-threshold 0.5 \
    --out ~/simulation/epilepsy_repro_full/pdnet_chb03_autoalpha_e${e} \
    --workers 2 --gpu 0
done
```

### 单 fold：alpha=0.9，30 epoch

```bash
CUDA_VISIBLE_DEVICES=2 python pdnet_full.py \
  --patients chb03 --max-folds 1 --pred-only \
  --alpha 0.9 --epochs 30 --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_chb03_alpha09_e30 \
  --workers 2 --gpu 0
```
### 单 fold：关闭 MSE

```bash
CUDA_VISIBLE_DEVICES=2 python pdnet_full.py \
  --patients chb03 --max-folds 1 --pred-only \
  --alpha 0.9 --mse-weight 0 --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_chb03_predonly_nomse \
  --workers 2 --gpu 0
```

### 单 fold：alpha=0.5，关闭 MSE

```bash
CUDA_VISIBLE_DEVICES=2 python pdnet_full.py \
  --patients chb03 --max-folds 1 --pred-only \
  --alpha 0.5 --mse-weight 0 --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_chb03_predonly_a05 \
  --workers 2 --gpu 0
```

### 单 fold：每窗口 z-score

```bash
CUDA_VISIBLE_DEVICES=2 python pdnet_full.py \
  --patients chb03 --max-folds 1 --pred-only \
  --window-norm --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_chb03_predonly_norm \
  --workers 2 --gpu 0
```

### 阈值扫描

```bash
python sweep_pdnet.py \
  --root ~/simulation/epilepsy_repro_full/pdnet_runs \
  --target-far 0.01

python sweep_pdnet.py \
  --root ~/simulation/epilepsy_repro_full/pdnet_runs_auto6 \
  --target-far 0.01

python sweep_pdnet.py \
  --root ~/simulation/epilepsy_repro_full/pdnet_runs_auto10 \
  --target-far 0.01
```

## 6. PDNet MSE 修复、架构与泄漏补充实验

### MSE 修复后的单 fold

```bash
CUDA_VISIBLE_DEVICES=2 python pdnet_full.py --patients chb03 --max-folds 1 --pred-only --epochs 10 --pred-threshold 0.5 --out ~/simulation/epilepsy_repro_full/pdnet_chb03_mseall_e10 --workers 2 --gpu 0
CUDA_VISIBLE_DEVICES=3 python pdnet_full.py --patients chb03 --max-folds 1 --pred-only --epochs 30 --pred-threshold 0.5 --out ~/simulation/epilepsy_repro_full/pdnet_chb03_mseall_e30 --workers 2 --gpu 0
CUDA_VISIBLE_DEVICES=2 python pdnet_full.py --patients chb03 --max-folds 1 --epochs 10 --pred-threshold 0.5 --out ~/simulation/epilepsy_repro_full/pdnet_chb03_mseall_joint_e10 --workers 2 --gpu 0
CUDA_VISIBLE_DEVICES=3 python pdnet_full.py --patients chb03 --max-folds 1 --epochs 30 --pred-threshold 0.5 --out ~/simulation/epilepsy_repro_full/pdnet_chb03_mseall_joint_e30 --workers 2 --gpu 0
CUDA_VISIBLE_DEVICES=2 python pdnet_full.py --patients chb03 --max-folds 1 --epochs 10 --det-weight 0.1 --pred-threshold 0.5 --out ~/simulation/epilepsy_repro_full/pdnet_chb03_mseall_dw01 --workers 2 --gpu 0
```

### 论文 alpha + 30 epoch 全量

```bash
mkdir -p ~/simulation/epilepsy_repro_full/pdnet_runs_auto30
CUDA_VISIBLE_DEVICES=2 nohup python pdnet_full.py --shard 0 --num-shards 2 --resume --epochs 30 --pred-threshold 0.5 --out ~/simulation/epilepsy_repro_full/pdnet_runs_auto30 > ~/pdnet_auto30_shard0.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 nohup python pdnet_full.py --shard 1 --num-shards 2 --resume --epochs 30 --pred-threshold 0.5 --out ~/simulation/epilepsy_repro_full/pdnet_runs_auto30 > ~/pdnet_auto30_shard1.log 2>&1 &
```

### 修正后 MSE + pred-only 全量

```bash
mkdir -p ~/simulation/epilepsy_repro_full/pdnet_runs_predonly_mseall_auto10
CUDA_VISIBLE_DEVICES=2 nohup python pdnet_full.py --shard 0 --num-shards 2 --resume --pred-only --epochs 10 --pred-threshold 0.5 --out ~/simulation/epilepsy_repro_full/pdnet_runs_predonly_mseall_auto10 > ~/pdnet_predonly_mseall_auto10_shard0.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 nohup python pdnet_full.py --shard 1 --num-shards 2 --resume --pred-only --epochs 10 --pred-threshold 0.5 --out ~/simulation/epilepsy_repro_full/pdnet_runs_predonly_mseall_auto10 > ~/pdnet_predonly_mseall_auto10_shard1.log 2>&1 &
```

### 分组与 epoch 消融

```bash
for e in 5 7 10 15 20 30; do
  CUDA_VISIBLE_DEVICES=2 python pdnet_full.py --patients chb03 --max-folds 1 --pred-only --epochs $e --group-count 8 --pred-threshold 0.5 --out ~/simulation/epilepsy_repro_full/pdnet_chb03_group8_e${e} --workers 2 --gpu 0
done
CUDA_VISIBLE_DEVICES=2 python pdnet_full.py --patients chb03 --max-folds 1 --pred-only --epochs 10 --ungroup-conv1 --pred-threshold 0.5 --out ~/simulation/epilepsy_repro_full/pdnet_chb03_ungroupconv1 --workers 2 --gpu 0
CUDA_VISIBLE_DEVICES=3 python pdnet_full.py --patients chb03 --max-folds 1 --pred-only --epochs 10 --ungroup-late --pred-threshold 0.5 --out ~/simulation/epilepsy_repro_full/pdnet_chb03_ungrouplate --workers 2 --gpu 0
CUDA_VISIBLE_DEVICES=2 python pdnet_full.py --patients chb03 --max-folds 1 --pred-only --epochs 30 --ungroup-conv1 --pred-threshold 0.5 --out ~/simulation/epilepsy_repro_full/pdnet_chb03_ungroupconv1_e30 --workers 2 --gpu 0
CUDA_VISIBLE_DEVICES=3 python pdnet_full.py --patients chb03 --max-folds 1 --pred-only --epochs 30 --ungroup-late --pred-threshold 0.5 --out ~/simulation/epilepsy_repro_full/pdnet_chb03_ungrouplate_e30 --workers 2 --gpu 0
```

### 20 病人各一个泄漏 fold

```bash
mkdir -p ~/simulation/epilepsy_repro_full/pdnet_leak_firstfold
CUDA_VISIBLE_DEVICES=2 nohup python pdnet_full.py --shard 0 --num-shards 2 --resume --pred-only --epochs 10 --include-heldout --max-folds 1 --pred-threshold 0.5 --out ~/simulation/epilepsy_repro_full/pdnet_leak_firstfold > ~/pdnet_leak_firstfold_shard0.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 nohup python pdnet_full.py --shard 1 --num-shards 2 --resume --pred-only --epochs 10 --include-heldout --max-folds 1 --pred-threshold 0.5 --out ~/simulation/epilepsy_repro_full/pdnet_leak_firstfold > ~/pdnet_leak_firstfold_shard1.log 2>&1 &
```

### 汇总与扫描

```bash
python pdnet_full.py --aggregate --out ~/simulation/epilepsy_repro_full/pdnet_runs_auto30
python pdnet_full.py --aggregate --out ~/simulation/epilepsy_repro_full/pdnet_runs_predonly_mseall_auto10
python pdnet_full.py --aggregate --out ~/simulation/epilepsy_repro_full/pdnet_leak_firstfold
python sweep_pdnet.py --root ~/simulation/epilepsy_repro_full/pdnet_runs_auto30 --target-far 0.01
python sweep_pdnet.py --root ~/simulation/epilepsy_repro_full/pdnet_runs_predonly_mseall_auto10 --target-far 0.01
```


## 7. PDNet detection 预训练 + prediction 微调 pilot

### 快速 smoke（1 病人、1 fold、2+2 epoch）

```bash
CUDA_VISIBLE_DEVICES=2 python pdnet_full.py \
  --patients chb01 \
  --max-folds 1 \
  --det-pretrain \
  --pretrain-epochs 2 \
  --epochs 2 \
  --freeze-shared-epochs 1 \
  --shared-lr 1e-4 \
  --det-aux-weight 0.1 \
  --alpha 0.9 \
  --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_detpretrain_smoke \
  --workers 2 --gpu 0
```

### 3 病人 pilot（全部 fold）

```bash
mkdir -p ~/simulation/epilepsy_repro_full/pdnet_detpretrain_pilot

CUDA_VISIBLE_DEVICES=2 nohup python pdnet_full.py \
  --shard 0 --num-shards 2 --resume \
  --patients chb01,chb03,chb10 \
  --det-pretrain \
  --pretrain-epochs 10 \
  --epochs 30 \
  --freeze-shared-epochs 5 \
  --shared-lr 1e-4 \
  --det-aux-weight 0.1 \
  --alpha 0.9 \
  --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_detpretrain_pilot \
  --workers 2 --gpu 0 \
  > ~/pdnet_detpretrain_pilot_shard0.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 nohup python pdnet_full.py \
  --shard 1 --num-shards 2 --resume \
  --patients chb01,chb03,chb10 \
  --det-pretrain \
  --pretrain-epochs 10 \
  --epochs 30 \
  --freeze-shared-epochs 5 \
  --shared-lr 1e-4 \
  --det-aux-weight 0.1 \
  --alpha 0.9 \
  --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_detpretrain_pilot \
  --workers 2 --gpu 0 \
  > ~/pdnet_detpretrain_pilot_shard1.log 2>&1 &
```

### 汇总与阈值扫描

```bash
python pdnet_full.py --aggregate \
  --out ~/simulation/epilepsy_repro_full/pdnet_detpretrain_pilot

python sweep_pdnet.py \
  --root ~/simulation/epilepsy_repro_full/pdnet_detpretrain_pilot \
  --target-far 0.01
```

## 8. chb10 校准与新增 3 病人 det-pretrain 验证

### chb10 温度校准（诊断，不重新训练）

```bash
cd ~/code/epilepsy
source ~/seizure-env/bin/activate

python calibrate_pdnet.py \
  --root ~/simulation/epilepsy_repro_full/pdnet_detpretrain_pilot \
  --patients chb10 \
  --fit-scope patient \
  --target-far 0.01 --k 9 --n 15

python calibrate_pdnet.py \
  --root ~/simulation/epilepsy_repro_full/pdnet_detpretrain_pilot \
  --patients chb10 \
  --fit-scope fold \
  --target-far 0.01 --k 9 --n 15
```

### 新增 chb05、chb14、chb16

```bash
mkdir -p ~/simulation/epilepsy_repro_full/pdnet_detpretrain_pilot2

CUDA_VISIBLE_DEVICES=2 nohup python pdnet_full.py \
  --shard 0 --num-shards 2 --resume \
  --patients chb05,chb14,chb16 \
  --det-pretrain \
  --pretrain-epochs 10 \
  --epochs 30 \
  --freeze-shared-epochs 5 \
  --shared-lr 1e-4 \
  --det-aux-weight 0.1 \
  --alpha 0.9 \
  --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_detpretrain_pilot2 \
  --workers 2 --gpu 0 \
  > ~/pdnet_detpretrain_pilot2_shard0.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 nohup python pdnet_full.py \
  --shard 1 --num-shards 2 --resume \
  --patients chb05,chb14,chb16 \
  --det-pretrain \
  --pretrain-epochs 10 \
  --epochs 30 \
  --freeze-shared-epochs 5 \
  --shared-lr 1e-4 \
  --det-aux-weight 0.1 \
  --alpha 0.9 \
  --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_detpretrain_pilot2 \
  --workers 2 --gpu 0 \
  > ~/pdnet_detpretrain_pilot2_shard1.log 2>&1 &
```

### 汇总与扫描

```bash
python pdnet_full.py --aggregate \
  --out ~/simulation/epilepsy_repro_full/pdnet_detpretrain_pilot2

python sweep_pdnet.py \
  --root ~/simulation/epilepsy_repro_full/pdnet_detpretrain_pilot2 \
  --target-far 0.01
```

## 9. PDNet 长 preictal prediction pilot

### 3 病人、30 分钟 preictal、joint 训练

```bash
mkdir -p ~/simulation/epilepsy_repro_full/pdnet_longpre30_pilot

CUDA_VISIBLE_DEVICES=2 nohup python pdnet_full.py \
  --shard 0 --num-shards 2 --resume \
  --patients chb01,chb03,chb10 \
  --pred-label-min 30 \
  --alpha 0.9 \
  --epochs 30 \
  --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_longpre30_pilot \
  --workers 2 --gpu 0 \
  > ~/pdnet_longpre30_shard0.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 nohup python pdnet_full.py \
  --shard 1 --num-shards 2 --resume \
  --patients chb01,chb03,chb10 \
  --pred-label-min 30 \
  --alpha 0.9 \
  --epochs 30 \
  --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_longpre30_pilot \
  --workers 2 --gpu 0 \
  > ~/pdnet_longpre30_shard1.log 2>&1 &
```

### 如果 30 分钟有效，再试论文 alpha 自动值

```bash
mkdir -p ~/simulation/epilepsy_repro_full/pdnet_longpre30_autoalpha_pilot

CUDA_VISIBLE_DEVICES=2 nohup python pdnet_full.py \
  --shard 0 --num-shards 2 --resume \
  --patients chb01,chb03,chb10 \
  --pred-label-min 30 \
  --alpha -1 \
  --epochs 30 \
  --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_longpre30_autoalpha_pilot \
  --workers 2 --gpu 0 \
  > ~/pdnet_longpre30_autoalpha_shard0.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 nohup python pdnet_full.py \
  --shard 1 --num-shards 2 --resume \
  --patients chb01,chb03,chb10 \
  --pred-label-min 30 \
  --alpha -1 \
  --epochs 30 \
  --pred-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_longpre30_autoalpha_pilot \
  --workers 2 --gpu 0 \
  > ~/pdnet_longpre30_autoalpha_shard1.log 2>&1 &
```

### 汇总与扫描

```bash
python pdnet_full.py --aggregate --out ~/simulation/epilepsy_repro_full/pdnet_longpre30_pilot
python sweep_pdnet.py --root ~/simulation/epilepsy_repro_full/pdnet_longpre30_pilot --target-far 0.01

python pdnet_full.py --aggregate --out ~/simulation/epilepsy_repro_full/pdnet_longpre30_autoalpha_pilot
python sweep_pdnet.py --root ~/simulation/epilepsy_repro_full/pdnet_longpre30_autoalpha_pilot --target-far 0.01
```

## 10. RepNet prediction + PDNet detection two-stage 评估

```bash
cd ~/code/epilepsy
source ~/seizure-env/bin/activate

python two_stage_eval.py \
  --repnet-root ~/simulation/epilepsy_repro_full/repnet_patient_runs \
  --pdnet-root ~/simulation/epilepsy_repro_full/pdnet_runs \
  --pred-threshold 0.1 \
  --mode mmcd \
  --k 8 --n 10 \
  --gate-sec 3900 \
  --out ~/simulation/epilepsy_repro_full/two_stage_results.json
```

## 11. 置信度门控 vs 固定门控消融

### 固定门控（基线）

```bash
cd ~/code/epilepsy
source ~/seizure-env/bin/activate

python two_stage_adaptive.py \
  --repnet-root ~/simulation/epilepsy_repro_full/repnet_patient_runs \
  --pdnet-root ~/simulation/epilepsy_repro_full/pdnet_runs \
  --pred-threshold 0.1 --mode mmcd --k 8 --n 10 \
  --gating fixed --gate-sec 3900 \
  --out ~/simulation/epilepsy_repro_full/two_stage_fixed.json
```

### 置信度门控（单阈值）

```bash
python two_stage_adaptive.py \
  --repnet-root ~/simulation/epilepsy_repro_full/repnet_patient_runs \
  --pdnet-root ~/simulation/epilepsy_repro_full/pdnet_runs \
  --pred-threshold 0.1 --mode mmcd --k 8 --n 10 \
  --gating confidence \
  --confidence-threshold 0.3 \
  --unc-weight 2.0 \
  --gate-min 600 --gate-max 3900 \
  --out ~/simulation/epilepsy_repro_full/two_stage_confidence_c03.json
```

### 置信度阈值扫描（只读概率，不训练）

```bash
for c in 0.2 0.3 0.4 0.5 0.6; do
  python two_stage_adaptive.py \
    --repnet-root ~/simulation/epilepsy_repro_full/repnet_patient_runs \
    --pdnet-root ~/simulation/epilepsy_repro_full/pdnet_runs \
    --pred-threshold 0.1 --mode mmcd --k 8 --n 10 \
    --gating confidence \
    --confidence-threshold $c \
    --unc-weight 2.0 \
    --gate-min 600 --gate-max 3900 \
    --out ~/simulation/epilepsy_repro_full/two_stage_confidence_c${c}.json
done
```

## 12. 联合训练的二阶段确认层

### preictal 标签（保留真 preictal 报警）

```bash
cd ~/code/epilepsy
source ~/seizure-env/bin/activate

python train_gate.py \
  --repnet-root ~/simulation/epilepsy_repro_full/repnet_patient_runs \
  --pdnet-root ~/simulation/epilepsy_repro_full/pdnet_runs \
  --pred-threshold 0.1 --mode mmcd --k 8 --n 10 \
  --gate-sec 3900 \
  --label-mode preictal \
  --threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_gate_preictal.json
```

### final-success 标签（直接优化两阶段成功）

```bash
python train_gate.py \
  --repnet-root ~/simulation/epilepsy_repro_full/repnet_patient_runs \
  --pdnet-root ~/simulation/epilepsy_repro_full/pdnet_runs \
  --pred-threshold 0.1 --mode mmcd --k 8 --n 10 \
  --gate-sec 3900 \
  --label-mode success \
  --threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_gate_success.json
```

### OOF 阈值选择（推荐）

```bash
python train_gate.py \
  --repnet-root ~/simulation/epilepsy_repro_full/repnet_patient_runs \
  --pdnet-root ~/simulation/epilepsy_repro_full/pdnet_runs \
  --pred-threshold 0.1 --mode mmcd --k 8 --n 10 \
  --gate-sec 3900 \
  --label-mode preictal \
  --threshold-mode oof \
  --threshold-grid 0.2,0.3,0.4,0.5,0.6,0.7 \
  --lambda-fa 5.0 \
  --out ~/simulation/epilepsy_repro_full/pdnet_gate_preictal_oof.json
```

### 固定阈值 0.5 对照

```bash
python train_gate.py \
  --repnet-root ~/simulation/epilepsy_repro_full/repnet_patient_runs \
  --pdnet-root ~/simulation/epilepsy_repro_full/pdnet_runs \
  --pred-threshold 0.1 --mode mmcd --k 8 --n 10 \
  --gate-sec 3900 \
  --label-mode preictal \
  --threshold-mode fixed --threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_gate_preictal_fixed05.json
```

### 混合门控：高置信度直通 + OOF 学习门控

```bash
python train_gate.py \
  --repnet-root ~/simulation/epilepsy_repro_full/repnet_patient_runs \
  --pdnet-root ~/simulation/epilepsy_repro_full/pdnet_runs \
  --pred-threshold 0.1 --mode mmcd --k 8 --n 10 \
  --gate-sec 3900 \
  --label-mode preictal \
  --threshold-mode oof \
  --threshold-grid 0.05,0.1,0.15,0.2,0.3,0.4,0.5 \
  --lambda-fa 2.0 \
  --bypass-mode fixed \
  --bypass-feature p_mmcd \
  --bypass-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/pdnet_gate_hybrid_fixed05.json
```

### 混合门控：直通阈值也做 OOF 选择

```bash
python train_gate.py \
  --repnet-root ~/simulation/epilepsy_repro_full/repnet_patient_runs \
  --pdnet-root ~/simulation/epilepsy_repro_full/pdnet_runs \
  --pred-threshold 0.1 --mode mmcd --k 8 --n 10 \
  --gate-sec 3900 \
  --label-mode preictal \
  --threshold-mode oof \
  --threshold-grid 0.05,0.1,0.15,0.2,0.3,0.4,0.5 \
  --lambda-fa 2.0 \
  --bypass-mode oof \
  --bypass-feature p_mmcd \
  --bypass-grid 0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8 \
  --out ~/simulation/epilepsy_repro_full/pdnet_gate_hybrid_oof.json
```

## 13. PDNet detection 共享层 + RepNet 上下文 detection 头微调

### smoke（1 病人、1 fold、2+2 epoch）

```bash
cd ~/code/epilepsy
source ~/seizure-env/bin/activate

python pdnet_context_head.py \
  --patients chb01 \
  --max-folds 1 \
  --pretrain-epochs 2 \
  --finetune-epochs 2 \
  --batch-size 64 \
  --out ~/simulation/epilepsy_repro_full/pdnet_context_smoke \
  --workers 2 --gpu 0
```

### 3 病人 pilot

```bash
python pdnet_context_head.py \
  --patients chb01,chb03,chb10 \
  --pretrain-epochs 20 \
  --finetune-epochs 10 \
  --batch-size 256 \
  --out ~/simulation/epilepsy_repro_full/pdnet_context_pilot \
  --workers 2 --gpu 0
```

结果文件：`~/simulation/epilepsy_repro_full/pdnet_context_pilot/pdnet_context_results.json`。

### 上下文消融：zero / random

```bash
python pdnet_context_head.py \
  --patients chb01,chb03,chb10 \
  --pretrain-epochs 20 --finetune-epochs 10 \
  --batch-size 256 \
  --context-mode zero \
  --out ~/simulation/epilepsy_repro_full/pdnet_context_zero \
  --workers 2 --gpu 0

python pdnet_context_head.py \
  --patients chb01,chb03,chb10 \
  --pretrain-epochs 20 --finetune-epochs 10 \
  --batch-size 256 \
  --context-mode random \
  --out ~/simulation/epilepsy_repro_full/pdnet_context_random \
  --workers 2 --gpu 0
```

## 14. RepNet EWC + 元认知 pilot

### smoke（1 病人、1 fold、1 epoch/task）

```bash
cd ~/code/epilepsy
source ~/seizure-env/bin/activate
ulimit -n 65536

python repnet_ewc_meta.py \
  --patients chb01 \
  --max-folds 1 \
  --epochs-per-task 1 \
  --ewc-lambda 1000 \
  --forget-frac 0.05 \
  --out ~/simulation/epilepsy_repro_full/repnet_ewc_meta_smoke \
  --workers 2 --gpu 0
```

### 3 病人 pilot

```bash
python repnet_ewc_meta.py \
  --patients chb01,chb03,chb10 \
  --epochs-per-task 5 \
  --ewc-lambda 1000 \
  --forget-frac 0.05 \
  --out ~/simulation/epilepsy_repro_full/repnet_ewc_meta_pilot \
  --workers 2 --gpu 0
```

## 15. RepNet 元认知层（无 EWC）

### smoke

```bash
cd ~/code/epilepsy
source ~/seizure-env/bin/activate
ulimit -n 65536

python repnet_meta.py \
  --patients chb01 \
  --max-folds 1 \
  --epochs 2 \
  --out ~/simulation/epilepsy_repro_full/repnet_meta_smoke \
  --workers 2 --gpu 0
```

### 3 病人 pilot

```bash
python repnet_meta.py \
  --patients chb01,chb03,chb10 \
  --epochs 10 \
  --out ~/simulation/epilepsy_repro_full/repnet_meta_pilot \
  --workers 2 --gpu 0
```

## 16. RepNet 事件级元认知层（无 EWC）

### smoke

```bash
cd ~/code/epilepsy
source ~/seizure-env/bin/activate
ulimit -n 65536

python repnet_meta_event.py \
  --patients chb03 \
  --max-folds 1 \
  --epochs 2 \
  --pred-threshold 0.1 \
  --meta-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/repnet_meta_event_smoke \
  --workers 2 --gpu 0
```

### chb03 全 fold

```bash
python repnet_meta_event.py \
  --patients chb03 \
  --epochs 10 \
  --pred-threshold 0.1 \
  --meta-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/repnet_meta_event_chb03 \
  --workers 2 --gpu 0
```

### 事件级元认知：2 段 meta-validation + 低报警阈值

```bash
python repnet_meta_event.py \
  --patients chb03 \
  --epochs 10 \
  --pred-threshold 0.1 \
  --meta-alarm-threshold 0.02 \
  --meta-val-count 2 \
  --meta-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/repnet_meta_event_chb03_v2 \
  --workers 2 --gpu 0
```

### 事件级元认知：放宽 meta 事件采集

```bash
python repnet_meta_event.py \
  --patients chb03 \
  --epochs 10 \
  --pred-threshold 0.1 \
  --meta-alarm-threshold 0.001 \
  --meta-k 1 --meta-n 1 --meta-refractory 0 \
  --meta-val-count 2 \
  --meta-threshold 0.5 \
  --out ~/simulation/epilepsy_repro_full/repnet_meta_event_chb03_v3 \
  --workers 2 --gpu 0
```

## 17. PDNet prediction 元认知确认层

```bash
cd ~/code/epilepsy
source ~/seizure-env/bin/activate

python pdnet_meta.py \
  --root ~/simulation/epilepsy_repro_full/pdnet_runs \
  --patients chb03,chb10 \
  --pred-threshold 0.5 \
  --meta-threshold 0.5 \
  --meta-alarm-threshold 0.05 \
  --meta-k 1 --meta-n 1 \
  --out ~/simulation/epilepsy_repro_full/pdnet_meta_chb03_chb10.json
```

### PDNet 元认知：验证集阈值 + 事件平衡

```bash
python pdnet_meta.py \
  --root ~/simulation/epilepsy_repro_full/pdnet_runs \
  --patients chb03,chb10 \
  --pred-threshold 0.5 \
  --target-far 0.01 \
  --threshold-grid 0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9 \
  --meta-alarm-threshold 0.05 \
  --meta-k 1 --meta-n 1 \
  --event-balance undersample --neg-ratio 1.0 \
  --out ~/simulation/epilepsy_repro_full/pdnet_meta_chb03_chb10_v2.json
```

## 18. PDNet prediction 长时序上下文

### smoke（chb03、1 fold、2 epoch）

```bash
cd ~/code/epilepsy
source ~/seizure-env/bin/activate
ulimit -n 65536

python pdnet_temporal.py \
  --patients chb03 \
  --max-folds 1 \
  --context-windows 15 \
  --temporal gru \
  --epochs 2 \
  --batch-size 16 \
  --out ~/simulation/epilepsy_repro_full/pdnet_temporal_smoke \
  --workers 2 --gpu 0
```

### chb03 + chb10，15 窗上下文

```bash
python pdnet_temporal.py \
  --patients chb03,chb10 \
  --context-windows 15 \
  --temporal gru \
  --epochs 20 \
  --batch-size 16 \
  --eval-batch 32 \
  --out ~/simulation/epilepsy_repro_full/pdnet_temporal_c15 \
  --workers 2 --gpu 0
```

### 30 窗上下文对照

```bash
python pdnet_temporal.py \
  --patients chb03,chb10 \
  --context-windows 30 \
  --temporal gru \
  --epochs 20 \
  --batch-size 8 \
  --eval-batch 16 \
  --out ~/simulation/epilepsy_repro_full/pdnet_temporal_c30 \
  --workers 2 --gpu 0
```

### 长时序上下文：文件分组验证（防止重叠泄漏）

```bash
python pdnet_temporal.py \
  --patients chb03 \
  --max-folds 1 \
  --context-windows 15 \
  --temporal gru \
  --epochs 20 \
  --batch-size 16 \
  --eval-batch 32 \
  --val-frac 0.2 \
  --out ~/simulation/epilepsy_repro_full/pdnet_temporal_c15_grouped \
  --workers 2 --gpu 0
```

### 长时序上下文：保存概率并按 FAR 扫阈值

```bash
python pdnet_temporal.py \
  --patients chb03 \
  --max-folds 1 \
  --context-windows 15 \
  --temporal gru \
  --epochs 20 \
  --batch-size 16 \
  --eval-batch 32 \
  --val-frac 0.2 \
  --out ~/simulation/epilepsy_repro_full/pdnet_temporal_c15_grouped \
  --workers 2 --gpu 0

python sweep_pdnet.py \
  --root ~/simulation/epilepsy_repro_full/pdnet_temporal_c15_grouped \
  --target-far 0.01
```

## 19. PDNet prediction：5 窗 Transformer 时序上下文

### smoke（chb03、1 fold、2 epoch）

```bash
cd ~/code/epilepsy
source ~/seizure-env/bin/activate
ulimit -n 65536

python pdnet_temporal.py \
  --patients chb03 \
  --max-folds 1 \
  --context-windows 5 \
  --temporal transformer \
  --transformer-layers 1 \
  --nhead 8 \
  --dim-feedforward 512 \
  --dropout 0.1 \
  --epochs 2 \
  --batch-size 16 \
  --eval-batch 32 \
  --val-frac 0.2 \
  --out ~/simulation/epilepsy_repro_full/pdnet_transformer_c5_smoke \
  --workers 2 --gpu 0
```

### chb03 + chb10，5 窗 Transformer

```bash
python pdnet_temporal.py \
  --patients chb03,chb10 \
  --context-windows 5 \
  --temporal transformer \
  --transformer-layers 1 \
  --nhead 8 \
  --dim-feedforward 512 \
  --dropout 0.1 \
  --epochs 20 \
  --batch-size 16 \
  --eval-batch 32 \
  --val-frac 0.2 \
  --out ~/simulation/epilepsy_repro_full/pdnet_transformer_c5 \
  --workers 2 --gpu 0
```

## 20. PDNet prediction：只训练正常 EEG 的异常检测

### smoke

```bash
cd ~/code/epilepsy
source ~/seizure-env/bin/activate
ulimit -n 65536

python pdnet_anomaly.py \
  --patients chb03 \
  --max-folds 1 \
  --epochs 2 \
  --batch-size 32 \
  --out ~/simulation/epilepsy_repro_full/pdnet_anomaly_smoke \
  --workers 2 --gpu 0
```

### chb03 + chb10 pilot

```bash
python pdnet_anomaly.py \
  --patients chb03,chb10 \
  --epochs 20 \
  --batch-size 64 \
  --normal-quantile 0.999 \
  --out ~/simulation/epilepsy_repro_full/pdnet_anomaly_pilot \
  --workers 2 --gpu 0
```

## 21. RepNet 最终模型保存与单 EDF 推理

### 训练并保存最终模型（chb01 全部数据）

```bash
cd ~/code/epilepsy
source ~/seizure-env/bin/activate
ulimit -n 65536

python repnet_deploy.py \
  --train-patient chb01 \
  --checkpoint ~/simulation/epilepsy_repro_full/repnet_chb01.pt \
  --epochs 40 \
  --workers 2 --gpu 0
```

### 对单个 EDF 推理

```bash
python repnet_deploy.py \
  --checkpoint ~/simulation/epilepsy_repro_full/repnet_chb01.pt \
  --edf ~/chb-mit/chb01/chb01_01.edf \
  --out-json ~/simulation/epilepsy_repro_full/chb01_01_pred.json \
  --gpu 0
```

## 21. RepNet 最终模型训练与单 EDF 推理

### 训练 chb03 最终 checkpoint（使用该病人全部发作）

```bash
cd ~/code/epilepsy
source ~/seizure-env/bin/activate
ulimit -n 65536

python repnet_train_final.py \
  --patient chb03 \
  --root ~/simulation/epilepsy_repro_full/repnet \
  --out ~/simulation/epilepsy_repro_full/repnet_final \
  --epochs 40 \
  --gpu 0
```

### 对单个 EDF 做 prediction

```bash
python repnet_infer.py \
  --checkpoint ~/simulation/epilepsy_repro_full/repnet_final/repnet_chb03_final.pt \
  --edf ~/chb-mit/chb03/chb03_01.edf \
  --out ~/simulation/epilepsy_repro_full/chb03_01_infer.json \
  --gpu 0
```

## 19. Detection 事件级 FAR 汇总

```bash
cd ~/code/epilepsy
source ~/seizure-env/bin/activate

python summarize_det_far.py \
  --root ~/simulation/epilepsy_repro_full/pdnet_runs \
  --out ~/simulation/epilepsy_repro_full/pdnet_detection_far.json \
  --event-gap 2 --refractory 30
```

## 20. PDNet prediction Transformer 上下文

```bash
python pdnet_temporal.py \
  --patients chb03 \
  --max-folds 1 \
  --context-windows 15 \
  --temporal transformer \
  --transformer-layers 1 \
  --nhead 8 \
  --dim-feedforward 512 \
  --dropout 0.1 \
  --epochs 20 \
  --batch-size 8 \
  --eval-batch 16 \
  --val-frac 0.2 \
  --out ~/simulation/epilepsy_repro_full/pdnet_temporal_tf_c15 \
  --workers 2 --gpu 0
```

## 20. Two-stage ictal fallback

```bash
cd ~/code/epilepsy
source ~/seizure-env/bin/activate

python two_stage_fallback.py \
  --repnet-root ~/simulation/epilepsy_repro_full/repnet_patient_runs \
  --pdnet-root ~/simulation/epilepsy_repro_full/pdnet_runs \
  --pred-threshold 0.1 --k 8 --n 10 \
  --gate-sec 3900 \
  --fallback both \
  --out ~/simulation/epilepsy_repro_full/two_stage_fallback.json
```

### Two-stage detection fallback 门控

```bash
python two_stage_fallback.py \
  --repnet-root ~/simulation/epilepsy_repro_full/repnet_patient_runs \
  --pdnet-root ~/simulation/epilepsy_repro_full/pdnet_runs \
  --pred-threshold 0.1 --k 8 --n 10 \
  --gate-sec 3900 \
  --fallback both \
  --det-prob-threshold 0.80 \
  --det-min-windows 2 \
  --gate-pred-threshold 0.00 \
  --out ~/simulation/epilepsy_repro_full/two_stage_fallback_gated.json
```

## 21. PDNet 原生两阶段离线 replay

只读取现有 PDNet `pred` 和 `det` 概率，不重新训练。Stage 1 是 PDNet prediction，Stage 2 是同一个 fold 的 PDNet detection；early 与 ictal fallback 分开统计。

### 纯 early 两阶段（无 fallback）

```bash
cd ~/code/epilepsy
source ~/seizure-env/bin/activate

python pdnet_native_two_stage.py \
  --root ~/simulation/epilepsy_repro_full/pdnet_runs \
  --pred-threshold 0.5 --k 9 --n 15 \
  --gate-sec 3900 \
  --fallback none \
  --out ~/simulation/epilepsy_repro_full/pdnet_native_two_stage_none.json
```

### PDNet 原生 ictal fallback（prediction + detection）

```bash
python pdnet_native_two_stage.py \
  --root ~/simulation/epilepsy_repro_full/pdnet_runs \
  --pred-threshold 0.5 --k 9 --n 15 \
  --gate-sec 3900 \
  --fallback both \
  --out ~/simulation/epilepsy_repro_full/pdnet_native_two_stage_both.json
```

### PDNet 原生 detection fallback 门控

```bash
python pdnet_native_two_stage.py \
  --root ~/simulation/epilepsy_repro_full/pdnet_runs \
  --pred-threshold 0.5 --k 9 --n 15 \
  --gate-sec 3900 \
  --fallback both \
  --det-prob-threshold 0.70 \
  --det-min-windows 1 \
  --out ~/simulation/epilepsy_repro_full/pdnet_native_two_stage_gated.json
```

## 22. End-to-end PDNet confirmation gate（pilot）

在 PDNet 共享主干上增加可微 confirmation gate，与 prediction/detection 联合训练；先跑 chb03、chb10 各 1 折，对比同一模型的 raw 与 gated early/fallback。固定 gate 阈值 0.5，不在 held-out 上调阈值。

```bash
cd ~/code/epilepsy
source ~/seizure-env/bin/activate

CUDA_VISIBLE_DEVICES=2 nohup python pdnet_gate_e2e.py \
  --patients chb03,chb10 \
  --max-folds 1 \
  --epochs 10 \
  --alpha 0.9 \
  --gate-weight 0.5 \
  --gate-start-epoch 3 \
  --gate-threshold 0.5 \
  --batch-size 256 \
  --workers 2 \
  --gpu 0 \
  --out ~/simulation/epilepsy_repro_full/pdnet_gate_e2e_pilot \
  > ~/pdnet_gate_e2e_pilot.log 2>&1 &
```

查看日志：

```bash
tail -f ~/pdnet_gate_e2e_pilot.log
```

pilot 通过后再扩到更多 fold；全量 101 折不要在这个脚本里直接启动，先看 chb03/chb10 的 base vs gate 是否真的降低 false alarm。

### 冻结主干 + gate 只作用于 rescue（推荐改写版）

先按原 PDNet 训练 30 epoch，冻结 PDNet，只训练 gate 5 epoch；early 路径保持 raw detection，只有 rescue 使用 gate。

```bash
CUDA_VISIBLE_DEVICES=2 nohup python pdnet_gate_e2e.py \
  --patients chb10,chb16 \
  --max-folds 0 \
  --epochs 30 \
  --base-epochs 30 \
  --gate-epochs 5 \
  --gate-mode frozen \
  --gate-scope rescue \
  --alpha 0.9 \
  --gate-threshold 0.5 \
  --batch-size 256 \
  --workers 2 \
  --gpu 0 \
  --out ~/simulation/epilepsy_repro_full/pdnet_gate_e2e_frozen_rescue \
  > ~/pdnet_gate_e2e_frozen_rescue.log 2>&1 &
```

查看日志：

```bash
tail -f ~/pdnet_gate_e2e_frozen_rescue.log
```

两种单独消融：

- 只改作用范围（joint、early raw）：`--gate-mode joint --gate-scope rescue`
- 只改训练方式（frozen、early+rescue 都 gate）：`--gate-mode frozen --gate-scope both`
