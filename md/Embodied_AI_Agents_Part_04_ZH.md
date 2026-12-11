---
subtitle: "从通用 Agent 到可训练的 Robot-Use Agent"
date: "2026-12-11"
---

# 具身智能 Agent（四）：具身 Agent：后训练

**从通用 Agent 到可训练的 Robot-Use Agent**

**2026-12-11 · 第五版拆分修订**

[课程仓库](https://github.com/zengxiong111/Foundation_of_Embodied_AI) · [English](Embodied_AI_Agents_Part_04_EN.md) · [PDF](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_Part_04_ZH.pdf) · [原版讲义](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_ZH.pdf)

原作：Xiong Zeng and contributors · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。基于 2026-12-10 第五版拆分，保留原章节编号并补充知识衔接。

[具身智能体课程目录](https://github.com/zengxiong111/Foundation_of_Embodied_AI/blob/main/syllabus/COURSE_MAP_ZH.md#embodied-agents) · [上一讲 22](Embodied_AI_Agents_Part_03_ZH.md) · [下一讲 24](Embodied_AI_Agents_Part_05_ZH.md)

## 目录

- [Part IV. 具身 Agent：后训练](#agents-part-iv)
  - [32. 具身 Agent 的完整训练 Pipeline](#agents-chapter-32)
  - [33. Expert Agent Trajectory Collection](#agents-chapter-33)
  - [34. Robot-use SFT Dataset](#agents-chapter-34)
  - [35. Concise Reasoning 与 Non-thinking SFT](#agents-chapter-35)
  - [36. VQA Co-training 与能力保持](#agents-chapter-36)
  - [37. Online Robot Agent RL Environment](#agents-chapter-37)
  - [38. Episode Reward 与 Token-level Optimization](#agents-chapter-38)
  - [39. Group Filtering 与 Adaptive Sampling](#agents-chapter-39)
  - [40. Distributed Rollout 与 GRPO Training](#agents-chapter-40)
  - [41. Harness、SFT 与 RL 的性能贡献](#agents-chapter-41)
- [参考源码与资料](#agents-references)
  - [具身系统：HexaShell](#agents-references-hexashell)
  - [具身训练与部署：Fast-RUA](#agents-references-fast-rua)

| 项目 | 说明 |
|---|---|
| 主题 | 具身 Agent：后训练 |
| 课程编号 | 23 |
| 讲义章节 | 第 32–41 章 |
| 修订日期 | 2026-12-11 |
| 许可 | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · Xiong Zeng and contributors |

<a id="agents-part-iv"></a>
## Part IV. 具身 Agent：后训练

<a id="agents-chapter-32"></a>
### 32. 具身 Agent 的完整训练 Pipeline

Part III 已建立可执行、可观察、可评估的机器人 Harness。本部分以该闭环为数据和奖励来源，先模仿专家轨迹，再通过当前模型的仿真交互进行在线 RL。

#### Fast-RUA 为什么需要模型后训练？
一个强大的通用 VLM 已经能够通过 HexaShell 类 Harness 控制机器人，但小型开源 VLM 可能不熟悉工具，生成的代码不正确，或者每轮产生过长的推理。Fast-RUA 的核心不是另做一套低层机器人控制策略，而是利用可用的 3D Harness 训练更擅长机器人任务的 VLM，同时减少推理延迟。

| 阶段 | 输入 | 输出 | 更新 VLM？ |
|---|---|---|---|
| Harness 验证 | 原模型、工具、仿真器 | 基准成功率 | 否 |
| 专家数据收集 | 强 Teacher、仿真任务 | 成功的 Agent Trace | 否 |
| SFT | 专家决策与 VQA 数据 | SFT 模型 | 是 |
| Online RL | 当前模型、仿真环境 | GRPO 后训练模型 | 是 |
| 部署 | 训练模型、真实机器人适配 | 真机任务行为 | 通常否 |

Fast-RUA 的三维感知和控制 Harness 借鉴 HexaShell，分布式 RL 与 Rollout 系统则建立在 PEAR 基础上（官方 README [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md)）。这是从通用具身 Harness 进一步走向可训练 Agent 的路线。

#### 固定什么、训练什么？
Fast-RUA 的主干是 Qwen3.8-27B；具身 Harness 将通用感知和控制工具提供给模型。训练目标是提高 VLM 选择工具、编写简洁代码与根据反馈调整决策的能力，而非从零学习 IK、相机几何或关节控制器。主要流程为：先验证 Harness，收集专家轨迹，进行具身 Action SFT 与 VQA 联合训练，再在仿真中运行当前模型并用任务奖励执行在线 RL。

```mermaid
flowchart TD
A[Verified harness and tasks] --> B[Expert episodes]
B --> C[Action SFT dataset]
C --> D[SFT trainer]
E[VQA dataset] --> D
D --> F[SFT checkpoint]
F --> G[Online simulation rollouts]
G --> H[GRPO updates]
H --> G
H --> I[Evaluation and deployment]
```

#### HexaShell 与 Fast-RUA 的关系
HexaShell 重点在通用 Harness；Fast-RUA 明确借鉴其 3D Harness，并引入以速度为目标的训练与推理系统。两者都可以训练模型：HexaShell 新版报告 HexaModel 的 SFT 与 GRPO 实验，因此不能简单归类为「无训练」对「有训练」。两者共享第 12 章的优化框架 $J(\theta,\phi)$。参考：[H12](https://github.com/HexaFuture/HexaShell) [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F16](https://arxiv.org/html/2612.06021v1)。

<a id="agents-chapter-33"></a>
### 33. Expert Agent Trajectory Collection

#### Teacher 真正运行环境，而不是直接生成一段标准答案
每个任务首先 reset，Teacher 根据初始图像产生一段代码；工具实际执行并返回新图像或数值；Teacher 再决定下一轮动作。直到任务结束，Checker 根据仿真目标条件给出成功或失败。成功轨迹可用于 SFT；Teacher 的正确性由真实执行验证，而不是仅靠人工检查代码是否看起来合理。

论文报告的数据来源如下（任务设置与决策步均按论文定义，见 [F16](https://arxiv.org/html/2612.06021v1)）。

| 仿真任务集 | 任务设置 | 成功轨迹 | 决策步 |
|---|---:|---:|---:|
| RoboDojo | 50 | 594 | 11,803 |
| LIBERO-PRO | 155 | 1,240 | 8,929 |
| RoboTwin 2.0 | 50 | 482 | 4,341 |
| RoboCasa | 51 | 477 | 8,859 |
| 合计 | 306 | 2,793 | 33,932 |

一条 12 轮的轨迹可能提供约 12 个决策级 SFT 样本；其底层机器人控制步数通常更多。这也是为什么 Agent 训练数据的规模不能直接和传统机器人控制帧数比较。

Teacher 在仿真中实际完成任务，Harness 记录每轮图像、代码、返回值和错误。Fast-RUA 使用 GPT-6 Astra，在 RoboDojo、LIBERO-PRO、RoboTwin 2.0 和 RoboCasa 收集专家轨迹；保留独立 Checker 确认成功的 Episode，剔除终局 Verdict 作为模型输入。论文 §4.1 的统计见上表；每条轨迹平均约 12.1 个决策步。[F16](https://arxiv.org/html/2612.06021v1)

```mermaid
flowchart TD
A[Simulation task and seed] --> B[Teacher VLM]
B --> C[Code through harness]
C --> D[Simulator]
D --> E[Observation]
E --> B
D --> F[Independent verdict]
F -->|success| G[Keep episode]
F -->|failure| H[Failure analysis]
G --> I[Remove privileged verdict]
```

数据质量不仅由最终成功决定：必须检查是否违反 benchmark 规则、是否使用了未来反馈、是否存在错误执行或特权信息泄漏。保留最终成功的轨迹中真实发生的错误及恢复，可能让 Student 学会应对失败。训练数据要覆盖不同初始布局、目标、视角和动作序列；多仿真器数据需要一致的可执行语义，而非仅拼接文件。参考：[F8](https://github.com/roboterax/Fast-RUA/blob/main/sft/README.md) [F9](https://github.com/roboterax/Fast-RUA/blob/main/sft/scripts/export_episodes_to_sft.py) [F16](https://arxiv.org/html/2612.06021v1)。

<a id="agents-chapter-34"></a>
### 34. Robot-use SFT Dataset

专家 Episode 是完整交互记录。构建监督样本时必须保留每轮可见历史，只监督相应的专家输出，避免将未来反馈或 Checker 的特权信息泄漏到输入。

#### 和通用 SFT 完全对应，只是输入变成多模态
回顾第 13–14 章：普通 Agent 的监督标签是读取文件或调用函数的文本；具身 Agent 的标签则是 VLM 生成的机器人代码。模型输入还包括图片。拆分时，样本的每一轮只能看到该轮之前的图像和工具结果，不能看到未来动作执行后的反馈。模型学会的是“在这个场景和历史下，下一步应该生成什么代码”，而不是预测仿真器的真实状态。

```mermaid
flowchart TD
A[Verified expert episode] --> B[Split by decision turn]
B --> C[Context 1 and action 1]
B --> D[Context 2 and action 2]
B --> E[Context N and action N]
C --> F[Masked multimodal SFT]
D --> F
E --> F
```

Fast-RUA 将一条成功 Episode 拆分成多个决策级样本 $(H_k,a_k)$。输入 $H_k$ 包含 task、历史图像、工具反馈与之前的代码；标签 $a_k$ 是该轮 Teacher 的输出。示意记录如下（实际文件结构和图像编码以项目导出器为准）。

```text
User:       Move to the target.
Assistant:  robot.look()
Tool:       image_001, target visible
Assistant:  robot.measure("target")
Tool:       xyz=[0.3, 0.0, 0.2], valid=true
Assistant:  robot.goto([0.3, 0.0, 0.2])
Tool:       reached=true
```

| 样本 | 输入历史截止于 | 监督标签 |
|---|---|---|
| 1 | User | `robot.look()` |
| 2 | 第一次 Tool 反馈 | `robot.measure(...)` |
| 3 | 第二次 Tool 反馈 | `robot.goto(...)` |

样本 3 不得提前看到 `reached=true`。按回合划分数据容易导致同一 Episode 在训练集、验证集间泄漏，因此先按 Episode 或任务分组，再展开样本。多模态样本还需检查图片引用、消息模板、assistant span、空标签、截断后有效长度和图像可读性。

#### 源码与实际入口
项目提供 `sft/scripts/export_episodes_to_sft.py` 及 `sft/README.md`。仓库发布 Action SFT 训练集 33,932 条、验证集 255 条（2026-12-07 更新）。SFT 入口支持数据与监督边界预检：`bash sft/scripts/run_sft_qwen27b.sh --check-data`。需事先配置模型、数据路径与依赖。参考：[F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F8](https://github.com/roboterax/Fast-RUA/blob/main/sft/README.md) [F9](https://github.com/roboterax/Fast-RUA/blob/main/sft/scripts/export_episodes_to_sft.py)。

<a id="agents-chapter-35"></a>
### 35. Concise Reasoning 与 Non-thinking SFT

#### 为什么不能简单地关闭 Thinking Mode？
直接限制原模型的推理长度，可能使模型来不及完成代码，或者降低复杂任务的成功率。Fast-RUA 先让 Teacher 提供简短决策说明和完整的可执行动作，再用这些示范训练 Student，使 non-thinking 模式更适合机器人交互。

| 方式 | 生成内容 | 潜在问题 |
|---|---|---|
| 长推理 | 长文本，再给工具调用 | 每轮 token 多，速度慢 |
| 直接截断 | 只允许生成有限 token | 可能截断决策或代码 |
| Concise SFT | 学习简短说明与完整代码 | 需要高质量训练数据 |

Non-thinking 并不等于不具备推理能力；它强调模型的输出形式不包含冗长的显式推理。真正要评价的是在相同任务协议下的成功率与决策延迟，而非只评价输出长度。

Reasoning Model 可能在每轮生成长推理，使工具调用延迟增加，也让在线 RL 的每条 Rollout 生成更多 token。Fast-RUA 的 Teacher 输出短决策说明与可执行代码；Student 在 non-thinking 格式下训练，监督从空 thinking block 之后开始。目标是保持决策质量，同时减少冗长的显式推理，而不是完全禁止模型进行推理。

例如同一目标的简洁决策可以是：

```python
# The measured target is valid. Approach from above.
# Conceptual API only, not a real motion command.
robot.goto(approach_pose)
```

假设一条任务 20 轮，每轮原来产生 2000 token，简洁版本 100 token，则生成量从 40,000 降到 2,000，约减少 95%（教学假设）。实际收益取决于 prefill、decode、工具耗时和回合数。单纯强行截断模型输出可能导致代码不完整；训练模型主动生成完整、简洁的调用是不同机制。

项目的 SFT 训练文档还说明视觉编码器冻结；决策模型接受监督，但没有重新训练独立分割工具和底层运动控制器。准确可训练参数范围需查配置。参考：[F8](https://github.com/roboterax/Fast-RUA/blob/main/sft/README.md) [F16](https://arxiv.org/html/2612.06021v1)。

<a id="agents-chapter-36"></a>
### 36. VQA Co-training 与能力保持

#### 一个模型为何要训练两类输出？
对于机器人任务，输入图像、任务、历史工具反馈，目标是简短决策说明和代码；对于 VQA，输入图像和问题，目标是较完整的视觉推理与答案。Fast-RUA 让同一模型学习两种行为，从而在降低机器人决策输出长度的同时，尽量保持原有的视觉能力。

```mermaid
flowchart TD
B[Robot task context] --> A[Shared Qwen VLM]
C[Visual question] --> A
A --> D[Non-thinking action output]
A --> E[Thinking-mode VQA output]
D --> F[Robot token loss]
E --> G[VQA token loss]
F --> H[Combined objective]
G --> H
```

两类数据不是两套独立模型。联合训练的关键是分别计算平均损失，再按预设权重组合，因此 VQA 的长序列不会仅因为 token 数较多就自动支配训练目标。

仅用机器人代码训练可能损害模型原有视觉理解。Fast-RUA 同时训练 Robot-use 与 VQA：动作样本采用 non-thinking 短回答；VQA 来自 FineVision 与 LLaVA-OneVision-1.5，目标由基础模型以 thinking mode 生成。两种样本分别做 token 平均，再等权相加（论文 Eq. 2）。记 $T_s$ 为来源 $s$ 的监督 token 集合：

$$\mathcal L_s=-\frac1{|T_s|}\sum_{j\in T_s}\log p_\theta(y_j\mid h_j),$$
$$\mathcal L=0.5\mathcal L_{\rm robot}+0.5\mathcal L_{\rm VQA}.$$

如果每批 robot token 为 100、VQA token 为 900，直接做全局 token 平均会使 VQA 占 90% 权重；分来源平均则各占 50%。同等样本数不等于同等损失权重。VQA 不是机器人动作奖励，而是保留通用能力的监督信号。

仓库 2026-12-09 发布 100,722 个 VQA teacher turns。应在具身任务以外评估多模态能力，不能仅凭联合训练推断遗忘已经完全消除。参考：[F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F8](https://github.com/roboterax/Fast-RUA/blob/main/sft/README.md) [F16](https://arxiv.org/html/2612.06021v1)。

<a id="agents-chapter-37"></a>
### 37. Online Robot Agent RL Environment

SFT 学习专家展示过的行为；在线 RL 让当前模型自行尝试。这里的在线指训练期间采集新的环境交互轨迹，不等于直接在真机训练。

#### 在线 RL 和专家数据生成有什么不同？
SFT 阶段由强 Teacher 执行任务，Student 学习已记录的动作。在线 RL 阶段则由当前 Student 自己执行。它可能选择不同的操作，看到新的图像，遇到失败，再根据反馈恢复；仿真 Checker 在任务终局给出成功或失败，不需要 Teacher 每轮提供参考代码。

| | SFT | Online Agent RL |
|---|---|---|
| 谁执行环境？ | 数据收集时的 Teacher | 当前 Qwen |
| 数据 | 预先收集的示范 | 不断生成的新轨迹 |
| 标签 / 奖励 | 每轮专家动作 | 终局任务结果 |
| 优化重点 | 学会工具与基本决策 | 提升自主任务成功率 |

因此在线 RL 训练必须运行真正的 Agent Loop，而不是仅对一张图片和一个动作做静态监督。

SFT 模型产生的行动可能偏离 Teacher，导致新的环境观测。在线 RL 让当前 Qwen 与仿真真实交互，用任务成功信号优化整条 Episode。Fast-RUA 主要 RL 实验使用 LIBERO 的 Spatial、Object、Goal、Long 四个 suite。每个初始状态需独立复现，Python Session、工具变量、环境状态和任务预算均重置。

```mermaid
flowchart TD
A[Reset task and layout] --> B[Current VLM]
B --> C[Python call]
C --> D[3D harness]
D --> E[LIBERO environment]
E --> F[Image and tool result]
F --> B
E --> G[Task checker]
G --> H[Episode reward]
```

| 组成 | 训练职责 |
|---|---|
| Policy | 生成简短代码与决策说明 |
| Harness | 执行代码、维护上下文、记录 token |
| Simulator | 物理状态、观察和动作转移 |
| Checker | 终局任务奖励，不泄露隐藏状态 |
| Trainer | GRPO 优化模型，而非机器人 SDK |

环境 Reset、step、任务判定应在接入模型前独立测试。一次模型回合可消耗多个控制步，因此不能把每个 token 当作独立物理动作。参考：[F7](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/benches) [F10](https://github.com/roboterax/Fast-RUA/blob/main/rl/README.md) [F11](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/agent_loop) [F12](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/sim)。

<a id="agents-chapter-38"></a>
### 38. Episode Reward 与 Token-level Optimization

#### 八次尝试怎样产生训练信号？
回顾第 18 章。Fast-RUA 从相同任务与初始状态独立运行 8 条 Episode，假设其中 4 条成功、4 条失败。所有成功轨迹获得正优势，失败轨迹获得负优势；但每条轨迹内部还交错包含模型生成代码、工具文本与图像。这些来源必须区分。

| 位置 | 数据来源 | 直接参与策略优化？ |
|---|---|---|
| 任务说明、API 文档 | Harness / User | 否 |
| 简短决策、Python 代码 | Qwen | 是 |
| 图像、测量结果、错误 | Environment / Tool | 否 |
| 最终成功判定 | Checker | 作为奖励，不作为动作 token |

例如，某条成功轨迹先调用错误工具再恢复，整条轨迹仍可获正优势。这并不意味着错误调用本身一定是好动作，而是终局奖励的信用分配局限。GRPO 的概率比率与裁剪仍按第 18 章的机制作用在有效模型 token 上。

Fast-RUA 的主要 RL reward 为任务完成的二值信号 $R_i\in\{0,1\}$。每组 $G=8$ 条相同任务及初始状态的独立 Rollout，利用组内平均与样本标准差估计每条轨迹的优势。根据论文 Eq. 3：

$$A_{i,t}=m_{i,t}\frac{R_i-\bar R_g}{\sigma_g+10^{-6}}.$$

$m_{i,t}=1$ 仅对模型生成 token，其他位置为 0。同条 Episode 的所有有效生成 token 共享终局 Advantage。假设 8 条 Rollout 的奖励为 [1,0,1,0,1,1,0,0]，平均 0.5，样本标准差 $\sqrt{2/7}\approx0.535$，成功/失败的优势分别约为 +0.935 和 -0.935。

**可运行 Python：** 区分轨迹优势和 Token Mask。

```python
from statistics import mean, stdev
R = [1,0,1,0,1,1,0,0]
A = [(r-mean(R))/(stdev(R)+1e-6) for r in R]
mask = [0,1,1,0,0,1]  # context, code, context, code
adv_tokens = [round(A[0]*m,3) for m in mask]
print(adv_tokens)  # [0.0,0.935,0.935,0.0,0.0,0.935]
```

策略损失沿用第 18 章 GRPO 原理，但实际 veRL 的裁剪、KL 和聚合配置以项目为准。环境 token 不直接优化；它们仍参与上下文。终局 reward 不自动识别单个动作的贡献，例如成功前的错误动作可能也获得正优势。参考：[F10](https://github.com/roboterax/Fast-RUA/blob/main/rl/README.md) [F16](https://arxiv.org/html/2612.06021v1)。

<a id="agents-chapter-39"></a>
### 39. Group Filtering 与 Adaptive Sampling

#### Group Filtering 不是只保留成功轨迹
对二值奖励而言，一个全成功组内没有好坏差异，一个全失败组也没有相对差异。混合组则正好能比较同一个初始状态下不同执行策略的表现。若只保留成功轨迹，GRPO 将失去失败作为相对参照。Fast-RUA 过滤的是没有组内相对信号的组，并对已掌握的初始状态降低未来采样频率。

这类似于把更多练习机会分配给尚未熟练掌握的任务，但它不能保证所有很困难的状态都能自动得到足够学习信号。报告时必须仍然区分采样成功率、保留组比例以及固定测试集的成功率。

```text
Task A:  [1,1,1,1,1,1,1,1]  -> skip; downweight state
Task B:  [0,0,0,0,0,0,0,0]  -> skip; no relative signal
Task C:  [1,0,1,1,0,0,1,0]  -> keep; compute advantages
```

这是数据采样效率机制，不是任务成功率的定义。训练报告应区分所有采样 Episode 的成功率、实际保留组的数量和用于更新的 token 数。全失败状态可能仍有学习价值，但需要更好的初始化、课程设计或其他奖励信号；不能无限丢弃困难任务后只报告容易任务。参考：[F10](https://github.com/roboterax/Fast-RUA/blob/main/rl/README.md) [F16](https://arxiv.org/html/2612.06021v1)。

<a id="agents-chapter-40"></a>
### 40. Distributed Rollout 与 GRPO Training

#### 训练集群中，每个模块到底传输什么？
设一次更新需要多组完整轨迹。Rollout Manager 先分配任务和初始状态；每条轨迹有独立仿真器及 Python Session。模型服务不需要为每个 Worker 都加载一份模型，而可以收集多个请求批量生成。Worker 执行代码、收集反馈，终止后返回轨迹与奖励。Trainer 将同组 Episode 放在一起计算优势，利用保存的旧 log probability 计算策略 loss，然后同步新权重。

| 发送方 → 接收方 | 传输信息 |
|---|---|
| Manager → Worker | Task、seed、group ID、策略版本 |
| Worker → Inference | 当前多模态 Context |
| Inference → Worker | 生成代码、token、采样概率记录 |
| Worker → Trainer | 轨迹、Mask、Reward、旧策略版本 |
| Trainer → Inference | 更新后的模型权重 |

这是前面 Harness-based Training 在具身环境中的具体实现模式。由于机器人环境每轮耗时不一，吞吐不仅取决于 GPU 数目，还取决于仿真、感知、批处理、同步与任务长度。

#### 从单个 Episode 到训练集群
具身 Rollout 包含图像渲染、感知、Python 执行、运动与多轮模型调用，耗时不同。分布式训练需要将仿真 Worker 与模型推理及梯度更新解耦，在保持策略版本、上下文、旧概率和独立环境的前提下并行运行。

```mermaid
flowchart TD
A[Task and initial-state sampler] --> B[Rollout manager]
B --> C[Simulator worker 1]
B --> D[Simulator worker N]
E[VLM inference workers] --> C
E --> D
C --> E
D --> E
C --> F[Trajectories]
D --> F
F --> G[Reward and group filter]
G --> H[Masked GRPO trainer]
H --> I[Updated weights]
I --> E
```

| 基础设施 | 角色 |
|---|---|
| Ray | 调度分布式任务和资源 |
| veRL | RL 算法与训练基础设施 |
| vLLM | 模型生成服务 |
| DeepSpeed | SFT 多 GPU 训练 |
| LMCache | 推理缓存相关支持 |
| Simulator / perception service | 环境执行和感知工具 |

**教学伪代码。** 强调先收集完整 Episode，再进行组比较和 token 优化，非官方训练源码。

```python
policy = load_sft_checkpoint()
for update in range(num_updates):
    version = snapshot_policy(policy)
    buffer = []
    for task, initial in sample_initial_states():
        group = parallel_rollout(
            version, task, initial, n=8, isolated=True)
        rewards = [ep.reward for ep in group]
        if all(r == 1 for r in rewards):
            downweight(task, initial)
        if min(rewards) == max(rewards):
            continue
        advantages = normalize_sample_std(rewards)
        for ep, adv in zip(group, advantages):
            buffer.append((ep, adv))
    if buffer:
        optimize_grpo(policy, buffer, mask_model_tokens=True)
        sync_inference_weights(policy)
```

数据必须包含 episode ID、task/seed、生成 token、图片/反馈、mask、old log probability、policy version 和 reward。异步的通用设计见第 20 章；不要由分布式执行直接推断 Fast-RUA 使用某一种异步算法。训练入口为 `rl/scripts/run_rl_libero.sh`，多节点配置看 RL 文档。启动前配置 SAM 3 服务、模型 checkpoint、仿真器、工作目录、GPU 与资源调度。参考：[F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F10](https://github.com/roboterax/Fast-RUA/blob/main/rl/README.md) [F11](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/agent_loop) [F12](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/sim)。

<a id="agents-chapter-41"></a>
### 41. Harness、SFT 与 RL 的性能贡献

#### 实验首先回答：改 Harness 还是训练 Model？
读下面的消融表时，不要只看最终成功率 50.8%。先比较原接口和 3D Harness，理解专用几何与控制工具本身带来的改善；再比较相同 Harness 上的基础模型和 SFT 模型，理解专家数据的贡献；最后比较 SFT 与 SFT+RL，理解在线交互训练的额外收益。

由此形成一种通用实验方法：固定模型测试 Harness，固定 Harness 测试模型，然后检查两者组合。训练曲线（模型正在优化的环境）和未见任务测试（泛化能力）必须分别报告。不同项目之间的绝对数字不是公平的排行榜。

#### 如何读消融实验？
Fast-RUA 论文在未用于主要 SFT/RL 的 RoboLab-120 上报告如下结果（同一任务集合的比较，具体协议见论文 §4）。

| Configuration | Success rate |
|---|---:|
| Base, original interface | 5.4% |
| Base + 3D harness | 20.0% |
| Harness + SFT | 42.1% |
| Harness + direct RL | 45.0% |
| Harness + SFT + RL | 50.8% |

仅增加 3D Harness 即改善基础模型；随后 SFT 提高 22.1 个百分点，SFT 后继续 RL 增加 8.7 个百分点。这是特定评估中的阶段差异，不能据此断言所有环境获得同样增益。LIBERO 训练曲线在 30 次更新后达 88.76%，约 10 小时、650 GPU-hours；这是该 RL 阶段报告值，不是全部研发成本或未见任务测试率。[F16](https://arxiv.org/html/2612.06021v1)

#### HexaShell 的互补证据
HexaShell 在 RoboDojo 配对感知消融中，完整系统 67.8%，仅图像 40.2%。其新版 HexaModel 使用 10,698 条成功轨迹；在不使用 Skills 的 RoboDojo、RoboCasa365 和 RoboTwin 2.0 测试中，报告的基础模型成功率分别为 13.1%、5.3%、43.2%，联合 SFT 后为 35.7%、20.4%、69.2%。[H12](https://github.com/HexaFuture/HexaShell)

这些结果强调两种改进路径的互补性：先建立工具与几何能力，再学习更好的决策。两项目的绝对成功率不可直接排名，因为模型、工具、任务与协议不同。应对固定任务及预算做配对评估，检查通用 VQA、错误恢复、延迟和安全，同时记录随机种子和不确定性。

**阶段验收。** 能说明 Fast-RUA 的专家数据、SFT 模板与 VQA 损失、RL 环境、组过滤、Token Mask 和训练集群之间的数据流；能区分训练曲线与未见任务结果。

<a id="agents-references"></a>
## 参考源码与资料

<a id="agents-references-hexashell"></a>

### 具身系统：HexaShell

- [H12](https://github.com/HexaFuture/HexaShell) HexaShell：项目与 HexaModel 更新.

<a id="agents-references-fast-rua"></a>

### 具身训练与部署：Fast-RUA

- [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) Fast-RUA：项目总览.
- [F7](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/benches) Fast-RUA：仿真适配.
- [F8](https://github.com/roboterax/Fast-RUA/blob/main/sft/README.md) Fast-RUA：SFT 文档.
- [F9](https://github.com/roboterax/Fast-RUA/blob/main/sft/scripts/export_episodes_to_sft.py) Fast-RUA：数据导出脚本.
- [F10](https://github.com/roboterax/Fast-RUA/blob/main/rl/README.md) Fast-RUA：RL 文档.
- [F11](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/agent_loop) Fast-RUA：Agent Loop.
- [F12](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/sim) Fast-RUA：仿真与通信.
- [F16](https://arxiv.org/html/2612.06021v1) Fast-RUA：论文.
- [F17](https://roboterax.github.io/Fast-RUA/) Fast-RUA：项目主页.
