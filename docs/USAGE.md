# 项目运行说明

本项目选择 NanoJev 的 Maze/网格导航场景，实现公开专家监督预训练、独立交互环境、PPO 强化学习，以及概率校准和风险约束的 2×2 消融实验。作业原文保留在根目录 README.md 的“大作业要求”章节。

本地已完成 26M 模型的实际训练及四组对照，已有模型路径和实测指标见 [RESULTS.md](./RESULTS.md)。

官方预训练迁移、多尺寸、三种子扩展版的命令与实验协议见 [EXTENDED.md](./EXTENDED.md)；下文保留最初版本的运行说明。

## 安装

推荐 Python 3.11。先安装适合本机 CUDA 或 CPU 的 PyTorch，再安装项目：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,plots]'
```

首次准备数据需要联网；之后的训练、测试和演示可离线运行。经过验证的依赖版本在 `requirements-tested.txt`。当前工作区已建立 `.venv`，使用本机预装的 PyTorch/CUDA 依赖。

## 数据准备

在项目根目录执行：

```bash
python -m maze_rl prepare
```

下载固定版本 `C-Tianyu/NanoJev-Data` 的 `stage2` 和 `games_v4/data/scaled_games_v4b/policy`，筛选 Maze 状态。保留官方 train/dev/calibration/test/ood 划分，按迷宫墙体及终点进行旋转/镜像归一化，防止同一迷宫跨集合泄漏；同集合重复物理状态也会去重。

- 默认保留 4×4 导航和 8×8 Maze，16×16/32×32 因轻量环境的尺寸上限被明确排除，不截断地图。
- Choice 直接使用公开的 `gold_probs.action` 或 `optimal_actions.action`，并与独立 BFS 核对；不使用项目自造专家数据冒充公开数据。
- Noul 的监督目标是公开 `gold.solvable`；Score 为本项目自定义的逐动作风险标签。
- 原始数据在 `data/raw/`，转换数据和完整审计信息在 `data/processed/`。
- 文件下载逐个校验固定 SHA256，校验表保存于 `third_party/nanojev/DATA_FILES.json`；这些哈希已对照固定 Hugging Face Git blob 验证。

## 快速检查

```bash
python -m pytest -q
python -m maze_rl --config configs/smoke.json --device cpu experiments --output runs/my_smoke
```

Smoke 使用约 0.52M 参数的小模型、8 次 SFT 更新和每组 2 次 PPO 更新，仅检查全流程能运行，不代表 26M 模型训练效果。

## 分阶段训练

```bash
# 约 26M 参数模型：监督预训练，用 dev loss 选择 best.pt
python -m maze_rl --device cuda sft --output runs/my_sft

# 标准 PPO
python -m maze_rl --device cuda ppo \
  --checkpoint runs/my_sft/best.pt --variant ppo --output runs/my_ppo

# PPO + 概率校准 + 风险约束
python -m maze_rl --device cuda ppo \
  --checkpoint runs/my_sft/best.pt --variant full --output runs/my_full

# 固定测试集与生成迷宫上的评估
python -m maze_rl --device cuda evaluate \
  --checkpoint runs/my_full/last.pt --split test --output runs/my_test

# 更高墙密度的 OOD 评估
python -m maze_rl --device cuda evaluate \
  --checkpoint runs/my_full/last.pt --split ood --output runs/my_ood
```

所有全局选项（`--config`、`--device`、`--data-dir`）放在子命令前。GPU 编号可用 `CUDA_VISIBLE_DEVICES=6` 等环境变量自行指定，代码没有固定 GPU 编号。

训练输出目录必须为空，避免覆盖已有实验。保存权重、优化器状态、训练日志、配置、依赖版本和数据来源信息。当前训练命令从头启动相应阶段，未提供中断续训入口。

## 对照和消融实验

```bash
# 默认 3 个训练种子，每个种子独立 SFT，随后从同一个 best.pt 分叉
bash scripts/run_experiments.sh configs/default.json runs/my_experiments

# 较短的 26M 实际验证配置：单训练种子
bash scripts/run_experiments.sh configs/verify_26m.json runs/my_verify

# 从评估文件重新汇总、绘图并导出适合 GitHub 的结果证据
python -m maze_rl summarize --output runs/my_experiments
python scripts/plot_results.py runs/my_experiments
python scripts/export_results.py runs/my_experiments results/my_experiments
```

| 实验名 | PPO | Brier 校准辅助损失 | 预测风险约束 |
| --- | --- | --- | --- |
| sft | 否 | 否 | 否 |
| ppo | 是 | 否 | 否 |
| calibration | 是 | 是 | 否 |
| risk | 是 | 否 | 是 |
| full | 是 | 是 | 是 |

PPO 各组使用相同 SFT 初始化、训练种子、环境采样协议、学习率、更新次数与交互预算。策略不同会导致后续交互轨迹不同，不要求实际轨迹一致。评估迷宫、初始状态、测试种子和贪心选动作规则保持一致。先固定生成的 dev/test/ood 队列，并从训练采样中排除全部评估地图组，各组 `map_audit.json` 记录实际训练地图和交集检查。SFT 仅按 dev loss 选模型，PPO 统一使用固定预算的最后检查点，测试结果不参与模型选择。

重新评估 PPO 检查点时，需使用训练时相同的配置，特别是 `eval_seed`、`eval_episodes`、`training_sizes`、`wall_fraction`；改变这些字段会改变事先隔离的评估地图集合，因此程序会拒绝这种混用。

默认 PPO 每组 80 次更新，每次 `16×32=512` 个交互步，共 40960 步。`verify_26m.json` 为每组 20480 步。输出包含成功率及 Wilson 95% 区间、平均回报、步数、碰撞率、SPL、Noul Brier/ECE、公开专家动作及风险准确率，以及逐回合轨迹。多种子汇总记录均值和样本标准差；单种子的标准差为 null，不伪装为多次实验。

随机策略和 BFS 上界可单独验证环境及评估逻辑：

```bash
python -m maze_rl evaluate --baseline random --output runs/random_test
python -m maze_rl evaluate --baseline oracle --output runs/oracle_test
```

BFS 仅用于专家标签、奖励塑形、指标及显式命名的 oracle 基线，不参与学习策略的动作选择。

## 决策输出与演示

```bash
python -m maze_rl --device cpu demo \
  --checkpoint runs/my_full/last.pt --seed 47 --output runs/demo.json
```

终端逐步显示迷宫和 JSON 决策信息：

- `Choice`：候选动作的归一化概率；默认 north/east/south/west，也支持候选子集及重排。
- `Noul`：单个 [0,1] 概率。SFT 阶段学习可达性；启用 PPO 校准后，用已完成回合的实际成功/失败监督，逐渐适应当前策略的成功概率。
- `Score`：每个动作的三级风险分布与期望风险等级。0=沿最短路接近目标，1=合法但不接近或目标不可达，2=撞墙/越界。
- `BehaviorChoice`：应用预测风险约束后的实际行为概率，帮助区分模型原始 Choice 与最终采样/贪心策略。

决策模型通过 `DecisionModel.predict(observations, candidates=...)` 也可直接供 Python 调用；候选参数为每个 batch 样本的动作编号列表，0/1/2/3 对应 north/east/south/west。同一批次的候选数量需一致，候选不允许重复。

## 配置与文件

`configs/default.json` 包含全部默认值，其他 JSON 文件仅覆盖指定字段。切换 `"model": "64m"` 可使用 64M 骨干；这不是已经执行过的 64M 训练结果。`training_sizes` 决定 PPO 的迷宫尺寸，默认 `[4]`；8×8 数据参与 SFT 及公开测试，但默认不做 8×8 PPO，因此应分别检查其泛化效果。

| 路径 | 内容 |
| --- | --- |
| `maze_rl/env.py` | 独立 Maze 环境、BFS 教师、地图划分键 |
| `maze_rl/model.py` | MiniMind 骨干、结构化状态编码与四个决策头 |
| `maze_rl/data.py` | 固定版本下载、数据转换及泄漏检查 |
| `maze_rl/sft.py` | 公开专家监督预训练 |
| `maze_rl/ppo.py` | Actor/Critic、GAE、Clip Loss、校准和风险约束 |
| `maze_rl/evaluate.py` | 固定队列评估、指标和轨迹 |
| `maze_rl/experiments.py` | 四组 PPO 消融与多种子汇总 |
| `third_party/minimind/` | 固定版本上游模型、数据/PPO 阅读参考与代码注释 |
| `docs/IMPLEMENTATION.md` | 算法公式、实现约定及上游阅读说明 |

`.gitignore` 已排除虚拟环境、数据和训练权重。GitHub 上传代码时保留 `third_party` 的许可证和来源说明；需要分享训练结果时，使用导出的 `results/`，本地权重仍保留在 `runs/`。
