# 作业要求与证据对应

本项目完成 B2 的 Maze 任务。报告依次介绍 MiniMind 源码阅读、监督预训练与 PPO、算法和决策机制改进。

| 评分项 | 报告位置 | 可核对的证据 |
| --- | --- | --- |
| 复现结果的完整性（40%） | 第 2–4、6–7 节及 [README 复现实验](../README.md#复现实验) | 固定的 MiniMind 版本和 NanoJev 数据、三个种子的训练日志、地图审计及逐回合轨迹。[运行命令](EXTENDED.md) · [主实验记录](../results/extended_26m/) |
| 报告写作与完成度（40%） | 英文报告全文 | 老师提供的 Overleaf 模板、英文 LaTeX 源码、方法公式、结果表和实验分析。[英文 PDF](../report/main.pdf) · [源码](../report/main.tex) · [模板说明](../report/TEMPLATE.md) |
| 拓展和分析（20%） | 第 5–9 节 | Brier 和风险约束四组 PPO 对照、配对区间、同权重消融、失败轨迹及无访问记忆的全图规划实验。[主实验分析](EXTENDED_RESULTS.md) · [规划实验记录](../results/planning_26m/) |

| B2 步骤 | 实现与结果 |
| --- | --- |
| 阅读 MiniMind 并注释关键环节 | 报告第 2 节解释从逐 token 策略到候选动作策略的适配。[模型注释](../third_party/minimind/model_minimind.py) · [数据处理注释](../third_party/minimind/lm_dataset.py) · [Actor 与剪裁损失](../third_party/minimind/trainer_ppo.py#L192-L211) · [Critic](../third_party/minimind/trainer_ppo.py#L29-L43) · [GAE](../third_party/minimind/trainer_ppo.py#L131-L146) |
| 构建模型、专家预训练并用 PPO 提升表现 | 迁移官方 26M MiniMind2-Small，输出 Choice、Noul 和 Score。使用 NanoJev 数据预训练，在独立环境中交互训练。生成 ID 地图上的三种子平均成功率由 83.85% 升至 94.79%。报告第 2 节展示演示回合的第 2 步。[决策模型](../maze_rl/model.py) · [迷宫环境](../maze_rl/env.py) · [PPO 实现](../maze_rl/ppo.py) · [演示回放](../results/extended_26m/demo_16.json) · [实验统计](../results/extended_26m/analysis/summary.json) |
| 改进并评估决策机制 | Brier 辅助目标将 ID Noul Brier 降至 0.0423。组合组在生成 ID 和 OOD 地图上未观测到碰撞。全图规划实验通过传播深度与组件消融检查寻路收益的来源。[规划实现](../maze_rl/planner.py) · [结果与消融](PLANNING_RESULTS.md) |

姓名、学号及 GitHub 提交地址统一记录在 [student.tex](../report/student.tex)。
