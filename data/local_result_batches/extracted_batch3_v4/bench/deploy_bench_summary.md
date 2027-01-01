# 正式检查点部署推理时延与重参数化基准

RepNet 参数量 175570 -> 174226，MACs 44105728 -> 42016864
- RepNet GPU batch1: 未融合 1.031 ms -> 融合 0.737 ms/批，加速比 1.398x，概率最大差 3.083e-07
- RepNet GPU batch64: 未融合 3.730 ms -> 融合 2.993 ms/批，加速比 1.246x，概率最大差 4.839e-06
- RepNet CPU batch1: 未融合 3.567 ms -> 融合 2.741 ms/批，加速比 1.302x，概率最大差 2.619e-10
- RepNet CPU batch64: 未融合 30.898 ms -> 融合 12.997 ms/批，加速比 2.377x，概率最大差 6.519e-09
- PDNet GPU pred_branch: batch1 0.637 ms/窗，batch64 0.939 ms/批（68145 窗/s）
- PDNet GPU det_branch: batch1 1.162 ms/窗，batch64 1.465 ms/批（43679 窗/s）
- PDNet CPU pred_branch: batch1 1.923 ms/窗，batch64 15.762 ms/批（4060 窗/s）
- PDNet CPU det_branch: batch1 2.704 ms/窗，batch64 20.059 ms/批（3191 窗/s）
