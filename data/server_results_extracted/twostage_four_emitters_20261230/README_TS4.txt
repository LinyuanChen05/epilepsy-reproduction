PDNet 原生 two-stage 与异构 two-stage 的 4 种第一级发射器对照（纯 CPU、只读已保存概率、不重训）。
- 4 种发射器函数直接 hash-pin 导入自 fix_repnet_old_vs_new_postproc_v2_20261230.py，与 RepNet 单模型对照完全同一实现。
- PDNet 侧：PD 第一级 k=9/n=15；发射器 1/2/3 发射间隔 R_emit=30 s，发射器 4 为 refractory=0 无抑制段首（等于正式 PD fixed 0.5 alert_ts，故对表 4-1 硬对账）。
- 异构侧：发射器 1/2/3 发射间隔 R_emit=1800 s，发射器 4 为 refractory=0 原始段首（等于上一轮异构门控触发源，故对 HP/HC 硬对账）。默认门控时长 G 同时含新主 30 min(1800s) 与旧 two_stage_eval 默认 65 min(3900s)，第一级阈值含 0.5 与 0.1。
- PD 随机 p 检验的是固定全域非发作误报域（far_fixed_domain_per_h 列）上的用户确认点平移；门内FAR/h（far_formal_per_h）为正式表 4-1 门内误报口径（分母同为全流非发作小时）。异构点与 C2 随机 p 与表 7-4/7-6 完全同一机制（公共误报域上用户通知时间戳平移）。
