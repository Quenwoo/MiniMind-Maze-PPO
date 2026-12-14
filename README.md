# MiniMind Maze PPO

**面向迷宫导航的结构化决策模型与强化学习实验**

基于官方 **MiniMind2-Small** 预训练骨干与 **NanoJev** 公开数据，实现从监督预训练、交互式 PPO 到概率校准、风险约束和多种子评估的完整流程。

**课程：强化学习与博弈论** · **姓名：林宏宇** · **学号：23320093**

[项目介绍](#项目介绍) · [方法流程](#方法流程) · [实验结果](#实验结果) · [快速开始](#快速开始) · [复现实验](#复现实验) · [项目结构](#项目结构) · [报告与文档](#报告与文档) · [大作业要求](#大作业要求)

三个训练种子的同分布测试中，**PPO 将成功率从 83.85% 提升至 94.79%**。Brier 辅助目标将成功概率的 Brier 分数降至 0.0423，加入风险约束的组合组在生成测试地图上未观测到碰撞。补充实验使用全图信息和可学习通行代价，在关闭访问记忆时达到 100% 的 ID 成功率。详见[英文报告](report/main.pdf)和[作业要求与证据对应](docs/REQUIREMENTS_COVERAGE.md)。

## 项目介绍

本项目选择 **Maze 迷宫导航**，参考 Jev 式结构化决策接口，让模型根据环境观察与候选动作直接输出概率分布，无需自回归生成文字答案。

| 输出 | 含义 |
| --- | --- |
| **Choice** | 候选动作的概率分布，支持候选子集和顺序变化 |
| **Noul** | 任务成功概率预测；SFT 阶段以可达性监督，PPO 阶段以完成回合的成功/失败监督 |
| **Score** | 每个动作的三级风险分布与期望等级：0 为接近目标，1 为合法但不接近或目标不可达，2 为撞墙/越界 |
| **Value** | PPO Critic 的折扣回报估计，与成功概率分别建模 |

项目的主要实现包括：

- **官方预训练参数迁移**：固定权重版本并校验 SHA256，适配网格输入与决策头；含头共 26,621,957 个参数。
- **多尺寸独立环境**：支持 4×4、8×8、16×16，采用固定 38-token 局部观察、候选动作几何特征与访问记忆。
- **公开专家监督预训练**：保留 2496 条原始公开状态，并仅在公开训练地图上派生 3345 条专家状态，按尺寸均衡采样。
- **交互式 PPO**：实现 Actor、Critic、GAE、Clip Loss、有限时限处理与训练日志。
- **对照与分析**：Brier 辅助损失、预测风险约束、四组 PPO 消融、记忆机制诊断和三种子统计。

预训练参数及输入适配的具体差异见 [扩展实现说明](docs/EXTENDED.md)，上游代码来源与许可见 [NOTICE](NOTICE)。

## 方法流程

```mermaid
flowchart LR
    A["NanoJev 公开数据"] --> B["数据校验与监督预训练"]
    B --> C["MiniMind 决策模型"]
    C --> D["PPO 交互训练"]
    E["独立 Maze 环境"] --> D
    F["Brier 校准与风险约束"] --> D
    D --> G["三种子 ID / OOD 评估"]
```

访问记忆在主实验各组中统一启用，并另做同权重的推理消融。BFS 只用于专家标签、奖励塑形、评估指标和明确命名的 oracle 基线，不参与学习策略的动作选择。

为控制数据泄漏，公开地图按旋转、镜像等价关系分组；生成的评估地图在训练前固定，并从训练采样中排除。配置、源码哈希、地图审计及逐回合轨迹均有记录。

## 实验结果

扩展实验使用 **3 个训练种子：17、29、43**，共完成 **12 次 PPO 训练**。每个 PPO 组、每个种子有 30,720 个交互步；ID 与 OOD 各使用 192 个固定地图，其中每种尺寸各 64 个。

下表为三个训练种子的均值。ID 是同分布生成测试，OOD 是墙体密度变化后的生成测试；Brier 越低越好。

| 方法 | ID 成功率 ↑ | ID 碰撞率 ↓ | Noul Brier ↓ | OOD 成功率 ↑ |
| --- | ---: | ---: | ---: | ---: |
| SFT | 83.85% | 9.89% | 0.1834 | 82.81% |
| PPO | 94.79% | 2.15% | 0.0702 | 92.88% |
| PPO + Brier | **95.83%** | 1.75% | **0.0423** | **94.27%** |
| PPO + risk | 93.58% | **0.00%** | 0.0839 | 92.71% |
| PPO + Brier + risk | 94.97% | **0.00%** | 0.0515 | 93.23% |

![三种子对照与消融实验：成功率、碰撞率和 Noul Brier](results/extended_26m/analysis/figures/main_results.png)

标准 PPO 相比 SFT 的 ID 成功率提升 **10.94 个百分点**，配对分层 bootstrap 95% 区间为 **[5.90, 16.15]**。组合组相比 PPO 的提升为 **0.17 个百分点**，区间为 **[-2.43, 2.78]**，尚不能证明其成功率稳定更高。表中的零碰撞表示本次评估未观测到碰撞，不代表对任意地图保证零风险。

完整的跨种子标准差、逐尺寸结果、公开迷宫测试和失败分析见 [实测结果](docs/EXTENDED_RESULTS.md) 与 [原始分析数据](results/extended_26m/analysis/summary.json)。该轮实验验证时 **37 项自动测试通过**，12 份训练地图审计的评估交集均为 0；新增规划功能后的完整测试集为 **45 项**。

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
- **验证** · 45 项自动测试覆盖候选一致性、回合边界、PPO 动作支持集合、地图隔离和规划行为。[验证记录](results/planning_26m/verification.json)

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

```text
.
├── README.md                   # 项目介绍与大作业原始要求
├── maze_rl/                    # 环境、模型、数据、SFT、PPO、评估与统计
├── configs/                    # 扩展实验、初始实验与 smoke 配置
├── scripts/                    # 实验登记、诊断、绘图、结果导出与报告生成
├── tests/                      # 算法数值、环境边界和数据完整性测试
├── results/
│   ├── extended_26m/            # 三种子扩展实验的指标、轨迹、图表与校验清单
│   ├── planning_26m/            # 无访问记忆的全图规划实验与消融
│   └── final_26m/               # 早期单种子实验记录
├── report/                     # 英文 LaTeX 报告、PDF 与学生信息
├── docs/                       # 实现、复现、实测结果与要求对应说明
└── third_party/                # 固定版本上游代码、来源与许可证
```

本地训练生成的 `data/` 与 `runs/` 不纳入 Git 提交；`results/` 保存可供复查的轻量实验记录。两个版本的实验协议不同，应分别阅读和统计。

## 报告与文档

| 文档 | 内容 |
| --- | --- |
| [英文报告 PDF](report/main.pdf) · [LaTeX 源码](report/main.tex) | 按老师 Overleaf 模板排版的 14 页英文报告，包含方法、PPO 对照、机制消融和规划实验 |
| [报告模板说明](report/TEMPLATE.md) | 模板原始源码、来源校验、版式设置与本地编译方式 |
| [扩展版运行说明](docs/EXTENDED.md) | 官方权重迁移、多尺寸训练、三种子实验与诊断命令 |
| [扩展版实测结果](docs/EXTENDED_RESULTS.md) | 主要结论、逐尺寸表现与结果边界 |
| [无记忆规划实验](docs/PLANNING_STUDY.md) | 完整地图输入、模型内可训练规划与无访问记忆对照 |
| [规划补充实验结果](docs/PLANNING_RESULTS.md) | 三种子配对比较、传播深度与成分消融，以及成功率天花板 |
| [算法与上游阅读说明](docs/IMPLEMENTATION.md) | 初始实现的 Actor、Critic、GAE、PPO Clip 与决策机制说明 |
| [作业要求与证据对应](docs/REQUIREMENTS_COVERAGE.md) | 作业各项要求对应的代码、报告与验证证据 |
| [初始版本运行说明](docs/USAGE.md) · [初始版本结果](docs/RESULTS.md) | 保留早期实现与单种子实验的复查入口 |

编译英文报告可运行 `bash report/build.sh`（pdfLaTeX + BibTeX）。字体和模板依赖见 [报告模板说明](report/TEMPLATE.md)，姓名、学号与提交仓库地址见 [report/student.tex](report/student.tex)。

## 大作业要求

以下保留原作业说明，日期及提交方式均按原文记录。

### 强化学习与博弈论课程期末大作业选题：实现给定的复杂的系统任务

总体要求：独立完成，latex撰写，英文报告，严禁抄袭，杜绝AI生成

大作业提交最后期限：2026年1月10日24:00，rlhomework2022@163.com

提交邮件标题格式：学号+姓名+期末大作业

Latex模板： https://www.overleaf.com/read/jngkwhzxrfkb

#### （B）实现给定的复杂的系统任务

选项2， B2任务描述：

第一步：阅读 MiniMind 官方项目https://github.com/jingyaogong/minimind, 重点阅读 MiniMind 的模型定义、数据处理和 PPO 训练代码，并为 Actor、Critic、GAE、PPO Clip Loss 等关键步骤编写代码注释

第二步：基于 MiniMind 26M/64M 模型，实现一个类似 Jev 的小型决策模型。选取 NanoJev公开数据集中 Maze、Snake、 ViZDoom 的一个任务场景，使用公开专家数据进行监督预训练，并独立构建轻量交互环境，通过PPO 强化学习提升其性能。模型应能够根据环境状态和候选动作，输出 Choice（动作概率）、Noul（任务成功概率）和 Score（动作风险等级）等决策信息（可按需自定义）

第三步：尝试改进上一步中的 PPO 算法或决策机制。比如，引入概率校准辅助损失、风险约束动作选择、置信度驱动的观测/等待机制等方法，并通过对照和消融实验验证其有效性。

#### 实现给定的复杂的系统任务

要求：撰写实现报告，至少8页，并将代码上传GitHub之后随报告以链接形式提交（必须），阶梯式赋分，完成第二步即可获得及格以上的分数，完成度越高，得分越高。

给分基准：复现结果的完整性（40%），报告写作与完成度（40%），拓展和分析（20%）。

#### 大作业报告

提交期限： 2026年1月10日24:00

邮件+文件命名：学号+姓名+期末大作业

提交邮箱：rlhomework2022@163.com

杜绝完全使用AI进行大作业项目。如检测为AI生成的或抄袭现有项目工作，期末大作业分数判定为零分！！
