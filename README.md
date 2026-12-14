# MiniMind Maze PPO

**基于 MiniMind 的迷宫导航决策实验**

强化学习与博弈论 · B2 迷宫导航 · 林宏宇 · 23320093

[**英文报告 PDF**](report/main.pdf) · [作业要求](#大作业要求) · [实验结果](#实验结果) · [快速开始](#快速开始) · [复现实验](#复现实验)

[![16×16 迷宫演示：智能体沿最短路径走 15 步到达目标](docs/assets/maze-rollout.png)](results/extended_26m/demo_16.json)

| PPO 成功率 | Brier 辅助目标 | 风险约束 |
| :---: | :---: | :---: |
| **83.85% → 94.79%** | **0.0702 → 0.0423** | **0.00%** |
| 生成 ID 地图，SFT 到 PPO | ID Noul Brier 分数，越低越好 | 风险组在生成 ID 和 OOD 地图上的碰撞率 |

上图来自一个已记录的 16×16 [演示回合](results/extended_26m/demo_16.json)。表中数据是三种子主实验的均值。

## 大作业要求

[作业要求与证据对应](docs/REQUIREMENTS_COVERAGE.md)列出了源码注释、训练结果与报告章节的对应关系。

<details>
<summary><strong>展开作业原文</strong> · B2 任务步骤、评分标准与提交信息</summary>

以下保留原作业说明，日期及提交方式均按原文记录。

### 强化学习与博弈论课程期末大作业选题：实现给定的复杂的系统任务

> **总体要求：** 独立完成，latex撰写，英文报告，严禁抄袭，杜绝AI生成

| 作业信息 | 内容 |
| :--- | :--- |
| **大作业提交最后期限** | 2026年1月10日24:00，<rlhomework2022@163.com> |
| **提交邮件标题格式** | 学号+姓名+期末大作业 |
| **Latex模板** | <https://www.overleaf.com/read/jngkwhzxrfkb> |

#### （B）实现给定的复杂的系统任务

**选项2， B2任务描述：**

- **第一步：** 阅读 MiniMind 官方项目 <https://github.com/jingyaogong/minimind>, 重点阅读 MiniMind 的模型定义、数据处理和 PPO 训练代码，并为 Actor、Critic、GAE、PPO Clip Loss 等关键步骤编写代码注释

- **第二步：** 基于 MiniMind 26M/64M 模型，实现一个类似 Jev 的小型决策模型。选取 NanoJev公开数据集中 Maze、Snake、 ViZDoom 的一个任务场景，使用公开专家数据进行监督预训练，并独立构建轻量交互环境，通过PPO 强化学习提升其性能。模型应能够根据环境状态和候选动作，输出 Choice（动作概率）、Noul（任务成功概率）和 Score（动作风险等级）等决策信息（可按需自定义）

- **第三步：** 尝试改进上一步中的 PPO 算法或决策机制。比如，引入概率校准辅助损失、风险约束动作选择、置信度驱动的观测/等待机制等方法，并通过对照和消融实验验证其有效性。

#### 实现给定的复杂的系统任务

**要求：** 撰写实现报告，至少8页，并将代码上传GitHub之后随报告以链接形式提交（必须），阶梯式赋分，完成第二步即可获得及格以上的分数，完成度越高，得分越高。

| 给分基准 | 占比 |
| :--- | ---: |
| 复现结果的完整性 | **40%** |
| 报告写作与完成度 | **40%** |
| 拓展和分析 | **20%** |

#### 大作业报告

| 提交信息 | 内容 |
| :--- | :--- |
| **提交期限** | 2026年1月10日24:00 |
| **邮件+文件命名** | 学号+姓名+期末大作业 |
| **提交邮箱** | <rlhomework2022@163.com> |

> 杜绝完全使用AI进行大作业项目。如检测为AI生成的或抄袭现有项目工作，期末大作业分数判定为零分！！

</details>

## 项目介绍

智能体在给定步数内导航到目标。主实验将官方 **MiniMind2-Small** 预训练骨干适配为一个约 **26M** 参数的决策模型，读取固定 38-token 局部观察，并在一次前向计算中对候选移动评分。

| 输出 | 含义 |
| --- | --- |
| **Choice** | 每个候选动作的概率，支持候选子集和顺序变化 |
| **Noul** | 任务成功概率。SFT 使用可达性标签，PPO 使用完成回合的成功或失败标签 |
| **Score** | 每个动作的三级风险分布及期望等级。0 为接近目标，1 为合法但不接近目标或目标不可达，2 为撞墙或越界 |
| **Value** | PPO Critic 对折扣回报的估计 |

### 方法流程

```mermaid
flowchart LR
    A["NanoJev 专家数据"] --> B["监督预训练"]
    M["MiniMind2-Small"] --> B
    B --> C["迷宫 PPO 训练"]
    R["Brier 与风险约束"] --> C
    C --> D["固定地图评估"]
```

监督数据包括 2,496 条公开专家状态和 3,345 条从公开训练地图派生的状态。独立迷宫环境支持 4×4、8×8 和 16×16。四组 PPO 共用访问记忆，分别比较 Brier 辅助目标和预测风险约束的效果。公开地图按旋转和镜像归组，生成的评估地图在训练前固定并从训练采样中排除。

## 实验结果

### 局部观察主实验

表中为种子 17、29、43 的均值。每组 PPO 每个种子训练 30,720 个交互步。生成 ID 和 OOD 各有 192 张固定地图，OOD 通过调整墙体密度构造。

| 方法 | ID 成功率 ↑ | ID 碰撞率 ↓ | ID Noul Brier ↓ | OOD 成功率 ↑ |
| :--- | ---: | ---: | ---: | ---: |
| SFT | 83.85% | 9.89% | 0.1834 | 82.81% |
| PPO | 94.79% | 2.15% | 0.0702 | 92.88% |
| PPO + Brier | **95.83%** | 1.75% | **0.0423** | **94.27%** |
| PPO + risk | 93.58% | **0.00%** | 0.0839 | 92.71% |
| PPO + Brier + risk | 94.97% | **0.00%** | 0.0515 | 93.23% |

![三个训练种子在生成 ID 和 OOD 地图上的成功率、碰撞率与 Brier 对照](results/extended_26m/analysis/figures/main_results.png)

- **PPO** 在生成 ID 地图上的成功率提高 **10.94 个百分点**，配对 95% 区间为 [5.90, 16.15]。公开 16×16 迷宫的 16 个起点上，SFT 和 PPO 的平均成功率分别为 50.00% 和 45.83%。
- **Brier 辅助目标**使 ID Noul Brier 配对下降 **0.0279**，95% 区间为 [−0.0519, −0.0048]。
- **风险约束**的推理消融中，固定组合组权重并移除风险调整，ID 平均碰撞率由 **0.00% 升至 14.14%**。组合组相对标准 PPO 的 ID 成功率差为 +0.17 个百分点，95% 区间 [−2.43, 2.78] 跨零。

[实测结果与分析](docs/EXTENDED_RESULTS.md) · [原始统计](results/extended_26m/analysis/summary.json) · [失败轨迹](results/extended_26m/analysis/figures/trajectories.png)

### 固定策略下的 Noul 起点校准

使用完整的贪心回合为起点回填成功或失败，在 768 张独立地图上只重训 Noul 头。各预测器在另外 768 张留出地图上共享同一批轨迹和结果。

| 预测器 | Brier ↓ | 失败 PR-AUC ↑ |
| --- | ---: | ---: |
| 原版 Noul | 0.06159 | 0.04376 |
| 全局校准成功频率 | 0.05660 | 0.05990 |
| 按尺寸校准成功频率 | **0.05343** | 0.12850 |
| 重训 Noul | 0.05375 | **0.17262** |

[校准协议与复现命令](docs/NOUL_CALIBRATION.md) · [实测统计](results/noul_calibration_26m/summary.json)

### 无访问记忆的全图规划

在单独的全图实验中，关闭访问记忆后，规划器和无记忆局部 PPO 的 ID 成功率分别为 **100%** 和 **12.33%**。这是全图输入和规划架构的联合收益。同一全图架构的 SFT 已达到 100%。固定组合组检查点后，规划传播由 **1 次增至 128 次**，成功率从 **12.85% 升至 100%**。

[规划实验与消融结果](docs/PLANNING_RESULTS.md) · [复现实验步骤](docs/PLANNING_STUDY.md)

## 快速开始

### 安装环境

推荐使用 **Python 3.11**。根据 CPU 或 CUDA 环境选择合适的 PyTorch；已验证的依赖版本见 [requirements-tested.txt](requirements-tested.txt)。以下命令均在项目根目录执行。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,plots]'
```

### CPU 快速自检

```bash
# 下载并校验公开数据
python -m maze_rl prepare

# 检查环境、模型、PPO、数据与统计边界
python -m pytest -q

# 用小模型跑通 SFT、四组 PPO 与评估
python -m maze_rl --config configs/smoke.json --device cpu \
  experiments --output runs/readme_smoke
```

Smoke 配置使用约 0.52M 参数的小模型，仅验证执行流程。正式 26M 结果来自下述扩展实验；首次准备数据及官方权重需要联网。

## 复现实验

局部观察和全图规划实验均提供固定评估地图、配置、逐回合轨迹、训练日志、地图交集审计和绘图数据。复评时沿用各自登记的地图和任务设置。

- **实验记录** · [局部观察实验](results/extended_26m/) · [全图规划实验](results/planning_26m/) · [全图规划复现步骤](docs/PLANNING_STUDY.md#复现)
- **版本与许可** · [预训练权重版本与校验值](third_party/minimind/PRETRAINED.json) · [数据来源](results/extended_26m/data_provenance.json) · [MiniMind 与 NanoJev 参考代码及许可证](NOTICE)
- **验证** · 49 项自动测试覆盖候选一致性、回合边界、PPO 动作支持集合、地图隔离、规划行为及起点校准。[验证记录](results/noul_calibration_26m/verification.json)

### 三种子正式训练

```bash
# 准备扩展数据与官方 MiniMind2-Small 权重
python -m maze_rl --config configs/extended_26m.json \
  --data-dir data/extended prepare

# 在训练前登记配置、源码哈希和固定评估地图
python scripts/register_experiment.py --config configs/extended_26m.json \
  --data-dir data/extended --output runs/reproduce_extended

# 按固定预算运行 SFT 与四组 PPO
python -m maze_rl --config configs/extended_26m.json \
  --data-dir data/extended --device cuda \
  experiments --output runs/reproduce_extended --resume

# 汇总配对统计并绘制图表
python -m maze_rl.analysis runs/reproduce_extended
python scripts/plot_extended.py runs/reproduce_extended
```

登记实验时请选择空目录。`--resume` 会跳过已完整结束且配置匹配的阶段，不是任意优化器步的中断恢复。多 GPU 分配、推理消融及初始化对照见 [扩展版复现说明](docs/EXTENDED.md)。

### 评估与演示

```bash
# 在固定测试队列上评估训练后的组合模型
python -m maze_rl --config configs/extended_26m.json \
  --data-dir data/extended --device cuda evaluate \
  --checkpoint runs/reproduce_extended/seed_17/full/last.pt \
  --split test --output runs/reproduce_extended/recheck_full

# 终端展示 16×16 迷宫与逐步 Choice / Noul / Score
python -m maze_rl --config configs/extended_26m.json --device cpu demo \
  --checkpoint runs/reproduce_extended/seed_17/full/last.pt \
  --size 16 --seed 47
```

当前工作区的已训练权重位于 `runs/extended_26m/`，可替换上述检查点路径直接演示。数据、权重和虚拟环境已由 `.gitignore` 排除；从 GitHub 获取项目后，需要准备数据并训练模型。已保存的 [16×16 演示回放](results/extended_26m/demo_16.json) 为 15 步成功，等于该例最短路径。

## 项目结构

| 目录 | 内容 |
| --- | --- |
| [maze_rl](maze_rl/) · [configs](configs/) | 迷宫环境、决策模型、训练与评估配置 |
| [scripts](scripts/) · [tests](tests/) | 实验登记、分析和绘图脚本，以及自动测试 |
| [results](results/) | 固定评估地图、逐回合轨迹、统计结果和图表 |
| [report](report/) · [docs](docs/) | 英文报告、LaTeX 源码及项目说明 |
| [third_party](third_party/) | 固定版本的上游实现、注释和许可证 |

## 报告与文档

| 文档 | 内容 |
| --- | --- |
| [英文报告 PDF](report/main.pdf) · [LaTeX 源码](report/main.tex) | 老师提供的 Overleaf 模板，15 页 |
| [作业要求与证据对应](docs/REQUIREMENTS_COVERAGE.md) · [算法与上游阅读说明](docs/IMPLEMENTATION.md) | B2 各步骤的实现、实验和源码注释 |
| [扩展版运行说明](docs/EXTENDED.md) · [扩展版实测结果](docs/EXTENDED_RESULTS.md) | 官方权重迁移、多尺寸训练、三种子结果与消融 |
| [起点成功概率校准](docs/NOUL_CALIBRATION.md) | 完整回合监督、常数基线、Brier 与失败 PR-AUC |
| [规划实验设计](docs/PLANNING_STUDY.md) · [规划实验结果](docs/PLANNING_RESULTS.md) | 完整地图、无访问记忆对照和传播深度分析 |
| [报告模板说明](report/TEMPLATE.md) · [来源与许可证](NOTICE) | 模板来源、本地编译和上游授权 |
| [初始版本运行说明](docs/USAGE.md) · [初始版本结果](docs/RESULTS.md) | 早期实现与单种子实验记录 |

在项目根目录运行 `bash report/build.sh` 可编译英文报告。
