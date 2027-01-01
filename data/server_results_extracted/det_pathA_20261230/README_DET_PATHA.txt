PDNet Detector-alone 途径 A 离线重评分说明（纯 CPU，只读已保存 det 概率，未重训任何模型）

1. 数据来源与正式基线硬对账
   - 读取正式 PDNet main_classbal_eq9 的各 fold 保存概率 npz（患者内 LOSO，20 人 98 fold）。
   - 正式基线参数：decision=argmax_ictal（11 类 argmax 落在 4-6），event_gap=2.0 s，refractory=30.0 s，max_latency=None。
   - 正式基线先在 summary.json（8 项）与 per_patient_summary.csv（20 人 sn/far/aux 延迟）全部硬对账通过（容差 1e-9/1e-12），才开始任何新扫描。
   - 命中规则（与正式 eval_detection_events 完全一致）：报警事件首时间戳 t_alert 须满足 in_dom 且 onset <= t_alert <= end（t_alert < onset 不算命中；若 t_alert 落在非发作域则计为误报事件点）。
   - FA 计数规则：落在 false_domain = dom - 全部发作区间 内的事件起点时间戳个数（点计数，不是段包络时长）；FAR = FA / false_hours（pooled），同时给病人宏 FAR。
   - 注意：把 refractory 调小会拆开合并事件，使事件起点集合变多（超集），命中只会增或不变，FA 点数也只会增或不变。

2. 文件说明
   - table_fixed_grid.csv：45 个固定配置全量 98 fold 结果。refractory=30 且 θ=0.5（含 argmax_ictal）属固定参照行；其余 θ/refr 网格点若在全部 98 fold 上挑最大值，属于事后扫描点（is_posthoc_best=1 标记），不能当无偏主结果。每行含 B=5000 圆环平移随机检验（若 do_random=True）的随机期望命中与 fold/patient 两尺度上侧 p。
   - table_oof.csv：18 行无偏 OOF 选工作点结果。每折选择只使用同病人其他 fold（k2 != k）的 OOF 测试流记录（物理字典隔离，目标 fold 记录不在选择函数输入中），测试折自身标签完全不参与选择。target_met_on_other_folds 也只由其他 fold 决定，因此“仅 target_met 子集”指标同样无泄漏。
     - fallback=formal_max_sn：与正式 PDNet 预测支 OOF 回退一致（无候选达到 target_far 时退回全体候选选 Sn 最高者，可能推高误报）。
     - fallback=conservative_min_far：无候选达到 target_far 时退回其他折 FAR 最低者（稳健回退对照）。
   - baseline_miss_taxonomy_per_fold.csv：98 折逐折基线结果与漏检分类（互斥且穷尽，HIT + C1 + C2 + C3 = 98）：
     - C1：目标 (onset, end] 内本就有基线 argmax_ictal 阳性窗（窗末端时刻在区间内），但事件首时间戳落在 onset 前导致 miss；子类 C1a 为把 refractory 改 0 后立即命中的折（30 s 跨段合并吞并），C1b 为去合并仍 miss（同一连续阳性 run 从 onset 前直接延续进发作）。硬断言 n(C1a) == hits(argmax,refr=0) - hits(argmax,refr=30)。
     - C2：目标内基线 argmax_ictal 阳性窗为 0，但 sum_ictal_prob = p4+p5+p6 >= 0.5 在目标内有阳性窗（邻类分票/判据差异可解释）。
     - C3：连 sum_ictal_prob >= 0.5 也无阳性窗（概率本身不足），按目标内 max_ictal_prob 峰值区间再细分 C3a [0.3,0.5) / C3b [0.2,0.3) / C3c [0.1,0.2) / C3d <0.1。
     - 另附各折目标窗 11 类 argmax 计数 argmax_c0..c10，可看漏检窗主要被判成哪一类（如类 3 preictal 或类 7 postictal）。
   - oof_chosen_per_fold.csv：每折在 18 个 OOF 方案下各自选中的配置索引与标签（可逐折核查选择只来自其他 fold 的训练期 OOF 表现）。
   - 圆环随机检验说明：全部 job（45 固定 + 18 OOF）的所有 fold 圆环模型在第一次 Monte Carlo 抽样之前，已逐折在 d=0 和 8 个位移下与官方 eval_detection_events 暴力比对通过，且 d=0 时圆环评分与实测命中/FA 完全一致。
