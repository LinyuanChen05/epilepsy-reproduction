# P0-7 全局发作合并与时间轴审计

- `raw_annotations`：原始 summary 标注区间条数（未合并）。
- `within_file_30m`：只在单个 EDF 内部按 <30 min 合并（旧代码行为，跨 EDF 永不合并）。
- `global_15m` / `global_30m`：在真实 EDF 起始时钟上跨文件全局按间隔合并。
- `old_*_raw/merged_in_meta`：旧缓存 meta.json 中实际保留的合并前条数 / 合并后事件数（旧 fold 来源）。

- RepNet 目标18人合计：{'n_files': 521, 'raw_annotations': 105, 'within_file_30m': 93, 'global_15m': 100, 'global_30m': 89, 'old_rep_raw_in_meta': 105, 'old_rep_merged_in_meta': 93, 'paper_rep': 87, 'old_pd_raw_in_meta': 105, 'old_pd_merged_in_meta': 93, 'paper_pd': 81}
- PDNet 目标20人合计：{'n_files': 567, 'raw_annotations': 110, 'within_file_30m': 101, 'global_15m': 108, 'global_30m': 98, 'old_rep_raw_in_meta': 110, 'old_rep_merged_in_meta': 101, 'paper_rep': 82, 'old_pd_raw_in_meta': 110, 'old_pd_merged_in_meta': 101, 'paper_pd': 98}

| 病人 | 原始标注 | 同文件30m | 全局15m | 全局30m | 旧Rep缓存raw/merged | 论文Rep | 旧PD缓存raw/merged | 论文PD |
|---|---:|---:|---:|---:|---|---:|---|---:|
| chb01 | 7 | 7 | 7 | 7 | 7/7 | 7 | 7/7 | 7 |
| chb02 | 3 | 3 | 3 | 3 | 3/3 | 3 | 3/3 | 3 |
| chb03 | 7 | 7 | 7 | 7 | 7/7 | 6 | 7/7 | 7 |
| chb04 | 4 | 4 | 4 | 4 | 4/4 | None | 4/4 | 4 |
| chb05 | 5 | 5 | 5 | 5 | 5/5 | 5 | 5/5 | 5 |
| chb06 | 10 | 10 | 10 | 10 | 10/10 | None | 10/10 | 10 |
| chb07 | 3 | 3 | 3 | 3 | 3/3 | None | 3/3 | 3 |
| chb08 | 5 | 5 | 5 | 5 | 5/5 | 5 | 5/5 | 5 |
| chb09 | 4 | 4 | 4 | 4 | 4/4 | 4 | 4/4 | 4 |
| chb10 | 7 | 7 | 7 | 7 | 7/7 | 7 | 7/7 | 7 |
| chb11 | 3 | 3 | 3 | 3 | 3/3 | 2 | 3/3 | 3 |
| chb13 | 12 | 9 | 9 | 8 | 12/9 | 5 | 12/9 | None |
| chb14 | 8 | 7 | 8 | 6 | 8/7 | 7 | 8/7 | 6 |
| chb16 | 10 | 6 | 9 | 5 | 10/6 | 6 | 10/6 | 5 |
| chb17 | 3 | 3 | 3 | 3 | 3/3 | 3 | 3/3 | 3 |
| chb18 | 6 | 6 | 5 | 5 | 6/6 | 6 | 6/6 | 5 |
| chb19 | 3 | 3 | 3 | 3 | 3/3 | 3 | 3/3 | 3 |
| chb20 | 8 | 6 | 8 | 6 | 8/6 | 6 | 8/6 | 6 |
| chb21 | 4 | 4 | 4 | 4 | 4/4 | 4 | 4/4 | 4 |
| chb22 | 3 | 3 | 3 | 3 | 3/3 | 3 | 3/3 | 3 |
| chb23 | 7 | 5 | 7 | 5 | 7/5 | 5 | 7/5 | 5 |
