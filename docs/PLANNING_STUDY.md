# 无外部访问记忆的全图规划实验

本实验检验全图输入与可学习代价规划器能否在关闭访问记忆时完成迷宫导航。全图和局部对照使用相同的训练预算，固定全图架构内另设 Brier 与风险约束对照。

## 新增模型

`encoding="planner"` 使用完整可见地图，但仍保留 MiniMind2-Small 的 38-token 局部决策输入。完整地图由模型内部的可训练网格规划模块处理，访问次数和动作尝试历史在输入编码时固定为 0，外部访问惩罚也为 0。

规划模块先学习格子碰撞概率 `p`，再将其转换为正通行代价 `0.1 + 128 × p⁴`。已知的目标位置作为价值传播起点，四邻接 max-plus 迭代在模型内部传播价值，产生候选动作分数；Actor 添加一个有界的学习残差。通行概率由监督训练学习，真实墙体不会直接用作行为动作 mask。BFS 仍可用于训练标签、环境奖励与评估，但模型前向和动作选择不调用 BFS。

这是**加入了明确规划归纳偏置的神经模型**，属于可微价值迭代一类的架构设计。价值传播算法本身由结构给定，训练学习的是通行代价、Actor 残差及其他决策头，不是让模型从零发明搜索算法。因此，不能将结果解释为“原始 MiniMind Transformer 自动学会搜索”，也不能声称在只给局部观察的条件下消除了信息不足。完整地图可见性是本轮任务设置的一部分。

## 对照设计

- **无记忆局部控制组**：原局部观察架构，采集训练数据与评估时都清零访问历史，不使用访问惩罚。
- **无记忆全图规划组**：官方预训练骨干，加上可训练通行代价和模型内价值迭代，独立训练 SFT、PPO、Brier、risk、full。
- **迭代次数消融**：保持 full 权重不变，将 128 次规划迭代改为 1 次或 8 次，检查远处地图信息传播的贡献。这是推理消融，不是重新训练后的最优低迭代模型。
- **远处开口反事实**：构造局部 5×5 输入完全相同、但远处开口在上/下方的两张地图；检查学到的规划模块是否改变首步方向。

三种子固定为 17、29、43。每个 SFT 运行 200 次更新，公开 dev loss 选择模型；每个 PPO 组 24 次更新，每次 `8 × 16` 步，共 **3072 个交互步**，各组预算一致。此轮预算与旧实验不同，不跨实验拼接成功率作因果比较。

生成的 ID/OOD 各 192 张固定地图，尺寸为 8×8、16×16，并混合随机墙体地图与带死胡同、绕行的走廊地图。所有评估地图在训练前冻结、从训练采样中排除。协议明确区分：

1. **信息与架构收益**：全图规划 full 相比无记忆局部 PPO/full。输入信息与模型结构同时变化，不能将这部分收益归因于 Brier 或风险约束。
2. **固定架构上的组合收益**：全图规划 full 相比同架构 PPO。该对比才用于判断校准加风险的额外收益。

先导试验在开发地图上进行。正式对比按登记的更新预算使用最终 PPO 检查点，并在固定测试地图上评估。

## 复现

```bash
python -m maze_rl --config configs/planning_26m.json --data-dir data/planning prepare
python scripts/register_experiment.py --config configs/planning_26m.json \
  --data-dir data/planning --output runs/my_planning

# 三个种子的规划模型及四组 PPO
python scripts/run_planning_study.py --output runs/my_planning \
  --seeds 17,29,43 --device cuda

# 相同数据、种子、训练与评估预算的无记忆局部控制
python scripts/run_planning_study.py --output runs/my_planning \
  --seeds 17,29,43 --device cuda --local-control

python -m maze_rl.planning_analysis runs/my_planning
python scripts/check_planning_counterfactual.py runs/my_planning
python scripts/check_planning_components.py runs/my_planning --device cuda
python scripts/report_planning_study.py runs/my_planning
python scripts/export_results.py runs/my_planning results/planning_26m
bash report/build.sh
python -m pytest -q
```

新实验输出目录必须先登记；脚本只跳过已完整结束的阶段。两个命令可按不重叠的种子拆分到不同设备。结果导出请选择空目录，避免覆盖已有记录。实际运行结果、配对区间、地图审计与迭代消融保存在 `results/planning_26m/`，主要结论见 [PLANNING_RESULTS.md](./PLANNING_RESULTS.md)。
