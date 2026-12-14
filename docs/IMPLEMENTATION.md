# 实现与算法说明

## MiniMind 阅读与复用

上游代码固定到 `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98`，Apache-2.0 许可。`third_party/minimind/UPSTREAM.json` 记录原始文件校验值，三个 Python 参考文件加入了中文学习注释，其余实现保持上游逻辑。

1. `model_minimind.py`：配置、RMSNorm、RoPE、Grouped Query Attention、SwiGLU、Transformer Block、基础模型与语言模型头。本项目直接复用 `MiniMindConfig` 和 `MiniMindModel`，使用最终 readout 隐藏向量输出结构化决策，不进行文字答案解码。
2. `lm_dataset.py`：文本预训练、对话 SFT、偏好训练和 RL 提示词的数据处理。对话 SFT 用 -100 屏蔽非 assistant 部分；本任务改用无损网格 token 和独立 Choice/Noul/Score 标签，避免把监督目标拼进观察。
3. `trainer_ppo.py`：Actor 是生成 token 分布的语言模型，Critic 增加逐 token value head；采样阶段保存旧 log probability 和价值，GAE 反向累积优势，PPO 更新 actor/critic。已为 Actor、Critic、GAE 和 PPO Clip Loss 添加中文注释。本项目使用独立交互式 PPO，没有直接运行上游依赖奖励模型的文本训练器。

| 配置 | hidden | layers | Q heads | KV heads | FFN intermediate | 骨干参数 | 含决策头总参数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 26m | 512 | 8 | 8 | 2 | 1408 | 25,830,912 | 26,622,469 |
| 64m | 768 | 8 | 8 | 4 | 2432 | 63,912,192 | 65,689,349 |
| tiny | 64 | 2 | 4 | 2 | 192 | 508,288 | 521,221 |

26m 使用历史 MiniMind-small 的维度配置，保留当前上游实现中的 Q/K RMSNorm。模型从随机初始化开始，使用公开 Maze 专家数据做任务监督预训练；**未声称加载 MiniMind 语言模型预训练权重**。保留 6400 项词嵌入表，但网格使用新定义的结构化 token，不能将其解释为原始自然语言分词器。

## 观察和监督

输入依次为地图尺寸、按行展开的全部格子、剩余时间分箱和末尾 readout token。格子区分墙、空地、agent、goal、agent at goal。批次右侧 PAD 用注意力 mask 屏蔽，在最后一个有效 readout 位置取隐藏向量。状态不含 BFS 距离、最优动作、合法动作列表或标签。动态候选用共享动作嵌入打分，支持顺序变化及子集。

Choice 用公开专家的完整分布做软交叉熵，多个最优动作不会被强迫选成单一硬标签。Noul 用公开可达性标签做二元交叉熵，Score 用独立计算的三级标签做交叉熵。总 SFT 损失为 `L_choice + 0.5 L_noul + 0.5 L_score + 0.01 mean(V²)`。已在终点或无合法动作的状态不计算 Choice 损失。

## 独立轻量环境

每次动作是一次向北/东/南/西尝试，撞墙或越界原地停留。普通一步奖励 -0.02，碰撞额外 -0.2，到达终点奖励 +1，最后一步成功优先判定为终止。超过预算则标记 truncated；达到终点则标记 terminated。

可选潜势塑形为 `coef × [gamma × Phi(next) - Phi(current)]`，其中 `Phi(s)=-BFS_distance(s,goal)/size`，真实终止的下一状态潜势为零。BFS 是程序化奖励/监督工具；策略推理只查看观察和自身预测。所有实验组使用同样的奖励及塑形系数，设 `shaping_coef=0` 可关闭。

PPO 环境一半从公开训练集的可达起点采样，一半随机生成可达地图。先固定生成的 dev/test/ood 迷宫队列，它们相互不重叠且排除全部公开地图；训练生成过程再排除所有公开及生成的评估地图组。训练种子不改变评估队列，不能仅靠不同种子假设地图不会重合。`map_audit.json` 保存实际训练地图组、生成评估地图组和交集检查。

## Actor、Critic、GAE 与 PPO Clip

Actor 输出候选动作分类分布。Critic 用单独的 value head 估计折扣回报，Noul 是另一个头，两者不会混用。采样用 `no_grad` 保存旧分布、旧价值和环境边界；优化阶段多轮随机 minibatch 更新同一批 on-policy 数据。

```text
delta_t = r_t + gamma × (1 - terminated_t) × V(final_next_state_t) - V(s_t)
A_t = delta_t + gamma × lambda × (1 - terminated_t) × (1 - truncated_t) × A_(t+1)
return_t = A_t + V_old(s_t)
ratio_t = exp(log pi_new(a_t|s_t) - log pi_old(a_t|s_t))
L_actor = -mean(min(ratio_t × A_t, clip(ratio_t, 1-eps, 1+eps) × A_t))
```

GAE 在真正终止时不 bootstrap；时间截断时使用**重置前**最终观察的价值 bootstrap，但不把下一回合的优势传播回来。有限回合的 Noul 标签仍将超时视为失败。优势使用总体标准差归一化。Critic 使用 clipped value loss，并加入策略熵奖励、梯度范数剪裁和近似 KL 早停。

## 改进一：概率校准辅助损失

PPO 的 Noul 目标为同一状态所在回合最终是否成功，Brier 损失是 `(p_success-y)²`。Rollout 右端未完成的回合属于右删失数据，不被当成失败。Score 的辅助 Brier 为每个动作的预测分布与独立反事实风险标签的平方差之和。

`L_full = L_actor + vf_coef × L_critic - entropy_coef × H + calibration_coef × (Brier_noul + Brier_score)`。

SFT 的 Noul 学习可达性，PPO 校准学习策略实际成功率，因此单独报告公开专家上的 reachability 指标和闭环任务上的 noul 指标。不能把“可达”直接宣称为“当前策略一定能成功”，也不能只凭一个种子断言概率已经校准。

## 改进二：基于预测风险的动作约束

Score 预测每个动作 0/1/2 三级风险分布。以 `p(level=2) >= threshold` 判断预测碰撞动作并屏蔽，对剩余动作的 Choice logit 减去 `risk_coef × expected_risk`。如果全部动作被预测为高风险，恢复期望风险最低的一个动作，保持分布合法。不使用几何真值作为行为 mask。

PPO 采样时记录整个风险调整向量，在同一 rollout 的所有 minibatch 更新中冻结该向量；新旧策略比值均基于同一支持集合，防止风险头变化使动作突然从有概率变成无概率。下一次 rollout 才重新计算预测约束。贪心评估使用当前模型的风险预测。

## 评估含义与边界

闭环指标包括成功率、Wilson 95% 区间、回报、步数、碰撞次数/总尝试次数，以及 `SPL = success × optimal_distance / max(optimal_distance, actual_steps)`。成功概率的 Brier/ECE 使用每个完整评估回合初始预测与最终成功结果。公开测试另算专家动作准确率、风险准确率、可达性 Brier/ECE，并在可达起点上运行闭环测试。

默认 PPO 在 4×4 上训练；公开 SFT/测试还包括 8×8，不能将混合指标直接解释成对大迷宫的可靠规划能力。全部结果由实际运行输出；Smoke 仅验证执行路径，短预算、单种子结果不能证明普遍改进。三种子完整实验配置及逐回合输出可用于进一步分析，但未执行的配置不会被记为已完成实验。
