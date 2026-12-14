# 扩展项目运行与复查

扩展版使用官方 MiniMind2-Small 预训练骨干，覆盖 4×4、8×8、16×16，执行三个训练种子的监督预训练、四组 PPO 对照与消融。根目录 README.md 的“大作业要求”章节保留作业原文；旧版结果保留在 `results/final_26m/`，扩展版结果单独归档，不能混合比较成同一实验。

## 实现变化

- 官方预训练权重固定为 `jingyaogong/MiniMind2-Small` 的 `8c0c0de640cd532fee03d329b95a58c56591b5bc`，SHA256 为 `83bfe6f127c98120a3410aab65eee3b66b8301ac352c20b7efd5e2eb688f6d85`。严格加载全部骨干参数；为兼容原 MiniMind2，关闭较新模型中的 Q/K Norm。结构化词表所用的 234 行嵌入重新初始化，其他预训练参数保留。原始模型配置保存于 `third_party/minimind/PRETRAINED_CONFIG.json`；本包装器沿用当前主干的 RMSNorm epsilon `1e-6`，原始配置为 `1e-5`。主实验各组采用相同的数值设置。
- 输入改为固定 38 个 token：尺寸、相对目标、以 agent 为中心的 5×5 观察、邻格访问次数、动作尝试次数、剩余预算和 readout。远处墙体、BFS 距离及专家动作不进入策略输入。
- 候选动作共享评分函数，并直接使用**已观察的**目标格子嵌入预测动作偏好和风险；几何特征的映射由训练学习，没有使用几何真值屏蔽动作。
- 独立环境记录访问历史。主实验所有组共享访问惩罚；另对同一组已训练权重移除记忆、风险或二者，明确区分决策系统与裸模型。
- 128 步是任务失败时限，GAE 不在时限后 bootstrap；32 步 rollout 边界则保留未结束任务的下一状态价值。有限任务末态的塑形潜势也归零。

## 数据与实验预算

原始公开训练数据保留 2496 条，并仅在公开训练迷宫上派生 3345 条 BFS 专家状态，总计 5841 条。原始专家标签和派生标签明确区分。监督采样与 PPO 训练尺寸均衡，避免训练被 4×4 数据主导。

训练种子为 17、29、43。每个种子 SFT 最多更新 800 次，以公开 dev loss 选择检查点。四组 PPO 从同种子同一 SFT 检查点出发，每组 60 次更新、30720 个交互步；主对比共执行 12 次 PPO 训练。test 和 OOD 各 192 个固定地图，每个尺寸 64 个；所有训练种子使用同一评估队列。

`protocol.json` 在正式运行前记录配置、主对比和核心源码哈希。测试结果不参与调参和模型选择。生成地图提前冻结并从训练采样中排除，原始公开地图也做旋转/镜像分组隔离。派生训练状态不会来自任何评估地图。

## 从头复现

```bash
source .venv/bin/activate
python -m pip install -e '.[dev,plots]'
python -m maze_rl --config configs/extended_26m.json --data-dir data/extended prepare
python scripts/register_experiment.py --config configs/extended_26m.json \
  --data-dir data/extended --output runs/my_extended
python -m maze_rl --config configs/extended_26m.json --data-dir data/extended \
  --device cuda experiments --output runs/my_extended --resume
```

如分配到两个可用 GPU，可分别运行不同种子。输出根目录须先用同一份完整配置初始化；代码会拒绝配置不一致的续跑。`--resume` 仅跳过完整结束的阶段，不代表能从任意中断的优化器步恢复训练。

```bash
python -m maze_rl --config configs/extended_26m.json --data-dir data/extended \
  --device cuda experiments --output runs/my_extended --seeds 17,43 --resume
python -m maze_rl --config configs/extended_26m.json --data-dir data/extended \
  --device cuda experiments --output runs/my_extended --seeds 29 --resume
```

每条命令的 GPU 可由 `CUDA_VISIBLE_DEVICES` 指定。不同进程必须使用不相交的训练种子，不能同时写同一训练阶段。固定随机种子不保证跨硬件和驱动的逐位一致。

## 分析与诊断

```bash
python -m maze_rl summarize --output runs/my_extended
python -m maze_rl.analysis runs/my_extended
python scripts/plot_extended.py runs/my_extended
python scripts/run_diagnostics.py runs/my_extended --seeds 17,29,43 \
  --data-dir data/extended --device cuda --initialization
```

分析程序要求三个种子全部完成，并核对各方法使用相同顺序、无重复的冻结地图。结果按尺寸、ID/OOD 分开统计，报告跨种子的均值和样本标准差；主对比使用训练种子与地图的配对分层 bootstrap 区间，不将所有 seed×maze 样本视为独立训练实验。失败分类是描述性诊断，不是因果归因。

移除记忆会同时清零访问输入并取消访问惩罚；移除风险仅关闭预测风险调整。它们是同权重的推理机制消融，不能解释成重新训练后的最优无记忆策略。随机初始化对照仅为 seed 17 的同架构、同数据、同 SFT 预算诊断，不能声称为三种子 PPO 预训练收益。

## 已训练模型与报告

本次扩展实验的本地权重在 `runs/extended_26m/seed_17/`、`seed_29/`、`seed_43/`；每个目录包含 `sft/best.pt` 以及 `ppo/calibration/risk/full` 的 `last.pt`。

```bash
.venv/bin/python -m maze_rl --config configs/extended_26m.json --device cpu demo \
  --checkpoint runs/extended_26m/seed_17/full/last.pt --size 16 --seed 47

python scripts/generate_report.py runs/extended_26m
bash report/build.sh
python scripts/export_results.py runs/extended_26m results/extended_26m
```

英文 LaTeX 技术报告位于 `report/main.tex`，编译结果为 `report/main.pdf`。报告已使用老师提供的 Overleaf 模板，当前为 15 页，模板来源和版式设置见 [TEMPLATE.md](../report/TEMPLATE.md)。其表格由实测文件生成，不手工填写实验数字。`report/student.tex` 已填写姓名林宏宇、学号23320093，以及 GitHub 提交地址。
