RepNet R1 新旧后处理决定性对照（同一批 main_v4 已保存概率、同一锁定评分函数、不重训）。
- 所有发射器均输出时间点序列 ts，分别用锁定 _score_point_conv 的 C0/C1/S2B 与 _score_C2 评分（C1/C0 同时内部断言与官方 eval_prediction_events 完全一致）。
- 发射器定义：
  1) OLD_REEMIT：逐字复刻 repnet_strict_causal.postprocess（deque(maxlen=n)，不检查时间间隔/不分段；len(q)==n and sum(q)>=k and t-last>=refr 时发 t 并重置 last=t）。
  2) SEG_ISO_REEMIT：每个连续段（contiguous_segment_ids）独立清空投票队列 q，但 last_emit 全局共享（隔离跨文件拼接对投票的影响）。
  3) SEG_START_REFR：kofn_alert_events(refractory=refr) 段首时间戳（新版官方段首规则，锚定 C0/C1）。
  4) SEG_START_NOREFR：kofn_alert_events(refractory=0) 段首时间戳（锚定 S2B 的 issue_ts）。
- 命中三分解①/②/③（互斥穷尽，三者相加=命中折数）：① hit_segstart_in_folds（至少一个命中点所属段段首也在目标窗内）；② hit_only_reemit_folds（①为0，但至少一个命中点落在某规范报警段包络内、其段首在窗外，即周期重发/段尾补点）；③ hit_cross_seg_only_folds（①②均为0，所有命中点都不在任何规范段包络内，纯跨段队列拼接投票产生，只能出现在 OLD_REEMIT）。另有逐时间戳计数列 target_hit_ts_segstart_in / reemit_tail / cross_seg。
- state_time_pct：底层 k-of-n cond 物理包络在该评分误报域内的覆盖时间占比（只取决于概率、阈值与 k/n，与点发射器无关；S2B 行对应非豁免全域 cond 亮灯占比）。
- 统计口径：随机检验全部使用锁定圆环与官方评分逐折预检后 B=5000（fold 与 patient 两尺度）。比较只反映后处理/评分规则差异，因为概率完全同源；但模型本身训练流程仍是新 main_v4 的防泄漏 LOSO 模型，不等于旧 strict_v2 模型权重。
