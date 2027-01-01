RepNet 宽度消融 + 4 种第一级发射器对打说明 v2（只读概率与正式汇总；训练由锁定 fix_repnet_loso_v4_20261230.py 执行）。
- 单变量硬断言：baseline 与 main_v4 train_config 完全相同；narrow/wide 与 main_v4 仅 widths 不同；100 折 fold JSON 的 train_config 与 model_profile 逐折全等；三个宽度参数量互不相同。
- 三个宽度 100 折测试窗 times 与 (onset,end) 逐折完全相同，cache_root 一致。
- 基线 16,32,64 只读复用正式 main_v4，并与 rescore_conventions_summary.json 做了 C0/C1/C2/S2B 观测及随机检验（原种子）硬对账；三个宽度的 C0@0.5 段首结果也均与各自 summary.json 硬对账一致。
- 4 发射器对打直接调用 v2 已验证 core_compare：C0（[-30m,-5m]）、C1（[-35m,-5m]）、S2B（非豁免全域）点口径 + C2 包络覆盖口径；命中三分解①/②/③定义同 v2 README。
- 统计纪律：th=0.5 为预注册固定阈值主结果；th=0.1 为阈值扫描对照点。不同宽度在同一阈值/发射器下的对比为同测试目标单变量对照；从扫描点挑最优工作点仍属事后比较，须连同随机 p、FA 与亮灯占比阅读。
