异构“预测+检测”第一级门控阈值扫描说明（纯 CPU、只读已保存概率、不重训、严格零泄漏 75 对）。
- 第一级门控触发阈值 thr_r 作用于 RepNet k-of-n（k=8, n=10）概率阈值；门控仍由原始 k-of-n 段首时刻在公共域 M 内开启 [t, t+G]。
- 第二级 PD 检测参数完全不变：argmax_ictal（prob_threshold 参数在该模式下不参与）、event_gap=2s、refractory=30s。
- 默认扫描两种严格因果第一级概率模式 mmcd_causal_mc（因果 MMCD）与 base_eval（未聚合单次前向）；mmcd_paper_mc（非因果块 MMCD）仅在显式 --include-paper-mc 时加入且标注非因果。
- th=0.5 锚点与上一轮 hetero_clean_summary.json 及 hetero_c2_summary.json 做硬对账：点口径观测与随机期望/p 完全一致；C2 观测一致且快速向量化 MC 的随机命中期望与 p 和锁定版本完全一致。
- 统计纪律：0.1–0.5 中低于 0.5 的阈值点属于阈值扫描探索点，不能替代预注册固定 0.5 主结果；引用任何最高 Sn_pre 时必须同时看随机 p、FAR/误报亮灯占比与门控占空比。
