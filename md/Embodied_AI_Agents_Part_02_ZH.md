---
subtitle: "从通用 Agent 到可训练的 Robot-Use Agent"
date: "2026-12-11"
---

# 具身智能 Agent（二）：通用 Agent：训练原理与系统

**从通用 Agent 到可训练的 Robot-Use Agent**

**2026-12-11 · 第五版拆分修订**

[课程仓库](https://github.com/zengxiong111/Foundation_of_Embodied_AI) · [English](Embodied_AI_Agents_Part_02_EN.md) · [PDF](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_Part_02_ZH.pdf) · [原版讲义](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_ZH.pdf)

原作：Xiong Zeng and contributors · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。基于 2026-12-10 第五版拆分，保留原章节编号并补充知识衔接。

[具身智能体课程目录](https://github.com/zengxiong111/Foundation_of_Embodied_AI/blob/main/syllabus/COURSE_MAP_ZH.md#embodied-agents) · [上一讲 20](Embodied_AI_Agents_Part_01_ZH.md) · [下一讲 22](Embodied_AI_Agents_Part_03_ZH.md)

## 目录

- [Part II. 通用 Agent：训练原理与系统](#agents-part-ii)
  - [12. Agent 的序列决策建模](#agents-chapter-12)
  - [13. Agent Trajectory 与训练数据构建](#agents-chapter-13)
  - [14. Supervised Fine-Tuning 与 Loss Mask](#agents-chapter-14)
  - [15. LoRA 与参数高效微调](#agents-chapter-15)
  - [16. Offline 与 On-policy Distillation](#agents-chapter-16)
  - [17. Reinforcement Learning 与 Policy Gradient](#agents-chapter-17)
  - [18. GRPO：从组内比较到策略更新](#agents-chapter-18)
  - [19. Multi-turn Agent Reinforcement Learning](#agents-chapter-19)
  - [20. Harness-based Training 与并行 Rollout](#agents-chapter-20)
- [参考源码与资料](#agents-references)
  - [通用 Agent 与训练](#agents-references-general)

| 项目 | 说明 |
|---|---|
| 主题 | 通用 Agent：训练原理与系统 |
| 课程编号 | 21 |
| 讲义章节 | 第 12–20 章 |
| 修订日期 | 2026-12-11 |
| 许可 | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · Xiong Zeng and contributors |

<a id="agents-part-ii"></a>
## Part II. 通用 Agent：训练原理与系统

<a id="agents-chapter-12"></a>
### 12. Agent 的序列决策建模

Part I 讨论如何运行 Agent；本部分讨论如何优化其中的模型。先用序列决策建立共同数学语言，再理解监督学习、蒸馏和强化学习的不同训练信号。

#### 从前面的 Agent Loop 到 Policy
先不要把强化学习中的 Action 理解为机器人的关节力矩。对于通用 Agent，Action 可以是 `read_stock("A")`，环境 State 是库存系统的真实状态，Observation 是工具实际返回的数字，Policy 是决定下一次生成内容的 LLM。比如当前只知道 A 仓有 3 件，是否继续查询 B 就是策略决策。

| 强化学习概念 | 对应 Agent 组件 |
|---|---|
| State | 外部环境真实状态（模型未必可见） |
| Observation | 工具返回的信息 |
| History | 任务、之前的决策与反馈 |
| Policy | 根据历史生成动作的 LLM |
| Action | 模型生成的代码或调用 |
| Reward | 独立验证器计算的任务结果 |

在环境层面，一次 Action 可能包含一段完整代码；在模型层面，它由多个 token 组成。这一层级关系解释了为什么后续 SFT 和 GRPO 优化 token 概率。

#### 任务、状态、观测、动作
把 Agent 建模为部分可观测的序列决策系统。任务 $\ell$ 描述目标，$s_k$ 是环境真实状态，$o_k$ 是可见观测，$h_k$ 是任务与历史的表示，$a_k$ 是模型生成的动作，$r_k$ 是环境奖励。模型是策略 $\pi_\theta$，Harness 决定哪些动作可以执行及哪些反馈可见。一般有：

$$a_k\sim\pi_\theta(\cdot\mid h_k,\ell),\quad s_{k+1}\sim P(\cdot\mid s_k,a_k),$$
$$o_{k+1}\sim O(\cdot\mid s_{k+1},a_k),\quad
h_{k+1}=\operatorname{Update}(h_k,a_k,o_{k+1}).$$

例如，Agent 只能看到查询接口返回的库存而非完整数据库状态。虽然 Checker 可以读取完整数据库计算奖励，但这不意味着模型可以读取它。定义决策回合中生成的动作 $a_k=(w_{k,1},\dots,w_{k,L_k})$，则：

$$\pi_\theta(a_k\mid h_k,\ell)=
\prod_{j=1}^{L_k}p_\theta(w_{k,j}\mid h_k,\ell,w_{k,<j}).$$

#### 改进 Agent 的两类变量
模型参数为 $\theta$，Harness 的设计为 $\phi$（工具、Prompt、观测、控制和评估契约）。完整系统的目标可抽象为：

$$J(\theta,\phi)=\mathbb E_{\tau\sim p_{\theta,\phi}}[R(\tau)].$$

固定模型改进 $\phi$ 是 Harness Engineering；固定主要执行契约优化 $\theta$ 是模型后训练。联合优化可以交替进行工程改进和梯度更新，并不要求 $\phi$ 可微。训练前必须有稳定的执行与评估基线。参考：[C5](https://huggingface.co/learn/training-agents-course/unit0/introduction) [C13](https://huggingface.co/docs/trl/grpo_trainer)。

<a id="agents-chapter-13"></a>
### 13. Agent Trajectory 与训练数据构建

#### 一条 Trace 怎样变成多条训练样本？
例如 Teacher 先查 A，再查 B，最后给出正确答案。以下三个样本可以来自同一 Episode，但输入必须严格按时间切分。

| 样本 | 模型输入 | 专家监督标签 |
|---|---|---|
| 1 | 用户任务 | 查询 A |
| 2 | 用户任务、查询 A、返回 3 | 查询 B |
| 3 | 上述历史、查询 B、返回 4 | 回答总数 7 |

SFT 可以采用逐轮样本，也可以在完整多轮序列上监督若干 Assistant 区间。两种做法都不能让当前动作提前看到它尚未产生的工具结果。一次任务轨迹和一个训练样本不是同一个概念。

#### Trace 与监督样本
一次完整轨迹可写为 $\tau=(\ell,o_0,a_0,o_1,a_1,\ldots,a_T)$。普通 SFT 样本可能只有问题与答案，而 Agent 数据记录真实执行结果。一个数据集由多条独立 Episode 构成。每轮动作的训练输入只包含该动作之前可见的历史；后续工具结果不能提前出现在输入中。

```json
{"episode_id":"e01", "messages":[
  {"role":"user","content":"Verify stock >= 5"},
  {"role":"assistant","content":"read_stock(A)"},
  {"role":"tool","content":"3"},
  {"role":"assistant","content":"read_stock(B)"},
  {"role":"tool","content":"4"},
  {"role":"assistant","content":"Sufficient: 7"}],
 "reward":1, "success":true}
```

#### 数据产生与筛选
人工示范、强模型执行记录、历史真实任务、成功与恢复轨迹均可用于训练。Teacher 生成动作，工具实际执行，Checker 验证任务；不能让 Teacher 随意编造观察。保存任务、环境配置、模型版本和失败原因；去除格式错误、权限违规和数据泄漏，按 Episode 或任务类别划分训练/验证/测试，避免相邻回合跨集合。

```mermaid
flowchart TD
A[Tasks] --> B[Teacher agent]
B --> C[Execute in environment]
C --> B
C --> D[Episode trace]
D --> E[Independent checker]
E --> F[Filter and split]
F --> G[Training data]
```

参考：[C5](https://huggingface.co/learn/training-agents-course/unit0/introduction) [C10](https://huggingface.co/docs/trl/sft_trainer)。

<a id="agents-chapter-14"></a>
### 14. Supervised Fine-Tuning 与 Loss Mask

第 13 章的专家轨迹记录了每个上下文中的行动。SFT 将这些上下文与动作转换成 token 级监督，不需要 Student 在每个训练步重新执行任务。

#### SFT 学会的是“看到什么时应该做什么”
假设训练数据中，Teacher 在 A 仓库存不足时选择查询 B。Student 不需要在每次训练迭代中真的访问数据库，而是读取已经记录的历史，学习产生 Teacher 的下一个动作。这与模仿学习的行为克隆思想相同。

```mermaid
flowchart LR
A[Expert task execution] --> B[Verified trace]
B --> C[Context and target action]
C --> D[SFT loss]
D --> E[Updated student]
```

交叉熵惩罚正确标签概率较低的情况：若正确动作的单个 token 概率从 0.2 提高到 0.8，其负对数概率从约 1.61 降至 0.22。真实训练对需要监督的多个 token 求平均，随后反向传播更新参数。Loss Mask 只决定哪些位置贡献损失，不会删除作为输入的工具反馈。

SFT 是模仿学习：给定专家曾经看到的上下文，最大化专家输出的概率。对一条序列 $w_1,\ldots,w_L$，令 $m_j=1$ 表示该 token 属于需要监督的 Assistant 输出，否则为 0。典型 masked cross-entropy 为：

$$\mathcal L_{\mathrm{SFT}}=-\frac{1}{\sum_j m_j}
\sum_{j=1}^{L}m_j\log p_\theta(w_j\mid w_{<j}).$$

| Token 来源 | 直接参与 Loss？ |
|---|---|
| System / User | 否 |
| Assistant 的目标代码与答案 | 是 |
| Tool 的结果与错误信息 | 否 |

工具反馈不直接计入 Loss，但仍作为条件输入影响下一步生成。不要训练模型伪造工具结果。实际模板应正确映射角色区间与自回归移位标签，Padding 和不需要学习的历史 Assistant span 也应按训练策略屏蔽。

**可运行 Python：** 人为设置 5 个位置的负对数概率，前 3 个为输入，后 2 个为标签。

```python
nll = [0.1, 0.2, 0.3, 1.0, 0.6]
mask = [0, 0, 0, 1, 1]
loss = sum(x*m for x, m in zip(nll, mask)) / sum(mask)
assert abs(loss - 0.8) < 1e-9
```

SFT 擅长学习调用格式、工具选择、标准流程和示范中的恢复行为，但 Student 一旦采取不同动作，就可能访问专家从未遇到的状态（distribution shift）。因此应评估完整 Episode，而不只是训练 loss。参考：[C5](https://huggingface.co/learn/training-agents-course/unit0/introduction) [C10](https://huggingface.co/docs/trl/sft_trainer)。

<a id="agents-chapter-15"></a>
### 15. LoRA 与参数高效微调

#### LoRA 解决的是如何更新参数，而不是用什么数据学习
SFT 定义监督目标；LoRA 定义哪些矩阵参数可以更新。这两个概念是正交的。相同 Agent SFT 数据既可以用于全参数微调，也可以用于 LoRA 微调。LoRA 将输入经低秩矩阵 A、B 的输出加到冻结的原始线性层输出上；训练更新 A、B，而非原始 W。

```mermaid
flowchart LR
A[Input] --> B[Frozen W0]
A --> C[Trainable A]
C --> D[Trainable B]
B --> E[Add outputs]
D --> E
E --> F[Output]
```

全参数微调更新模型大部分或全部参数。LoRA 冻结基础权重 $W_0\in\mathbb R^{d\times k}$，训练低秩增量：

$$W=W_0+\frac{\alpha}{r}BA,\qquad
B\in\mathbb R^{d\times r},\quad A\in\mathbb R^{r\times k}.$$

当 $d=k=4096,r=16$ 时，一个矩阵的全参数数目为 16,777,216，LoRA 两矩阵共 131,072，约为 0.78%。这是单个矩阵的计算，不等于整体显存降低比例；激活、优化器、量化和序列长度也影响开销。

#### SFT 训练入口（依赖 TRL、PEFT、Datasets）
以下是通用教学模板，假定数据为与模型兼容的 `messages` JSONL，Chat Template 支持 assistant mask，且模型存在可训练线性层。需验证具体库版本、mask 与数据，未作为完整 GPU 实验执行。

```python
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

ds = load_dataset("json", data_files="traces.jsonl",
                  split="train")
args = SFTConfig(output_dir="agent-sft",
                 assistant_only_loss=True,
                 max_length=4096,
                 learning_rate=1e-4,
                 num_train_epochs=2,
                 per_device_train_batch_size=2,
                 gradient_accumulation_steps=8)
trainer = SFTTrainer(
    model="Qwen/Qwen3-1.7B", args=args, train_dataset=ds,
    peft_config=LoraConfig(r=16, lora_alpha=32,
                          target_modules="all-linear",
                          task_type="CAUSAL_LM"))
trainer.train()
trainer.save_model()
```

先在小模型验证模板、标签和评估流程，再扩大模型规模。LoRA 只是参数化方法，并非 Agent 专属训练算法；不应将此示例当作 Fast-RUA 的实际训练配置。参考：[C10](https://huggingface.co/docs/trl/sft_trainer) [C11](https://huggingface.co/docs/peft/conceptual_guides/lora)。

<a id="agents-chapter-16"></a>
### 16. Offline 与 On-policy Distillation

#### 为什么蒸馏有 Offline 和 On-policy 两种？
Teacher 正常执行任务时，可能总是正确查询 A。Student 在测试时却可能误查一个不存在的仓库 C。离线示范中没有这种上下文，Student 就未必知道如何恢复。On-policy Distillation 让 Student 自己先尝试，Teacher 再在 Student 真正遇到的错误上下文中提供监督，例如建议检查合法仓库。这比单纯模仿 Teacher 的成功轨迹更直接地覆盖 Student 自己的状态分布。

| 方法 | 谁产生上下文？ | 学习信号 |
|---|---|---|
| SFT / 离线硬标签蒸馏 | 专家或 Teacher | 专家输出 |
| Soft-label 蒸馏 | 离线或在线采样 | Teacher 概率分布 |
| On-policy 蒸馏 | 当前 Student | Teacher 在这些上下文上的监督 |
| Online RL | 当前 Student | 环境奖励 |

这些分类可以重叠：离线蒸馏可以用硬标签或软标签，On-policy 蒸馏也不限定某一种 KL 方向。

#### 离线蒸馏
Teacher 预先产生轨迹，Student 模仿其输出。若只使用生成的 token 作为硬标签，则 Sequence-level Distillation 可通过 SFT 完成。若 Teacher 提供完整输出概率分布、且词表与条件上下文对齐，则可以使用 soft-label 蒸馏，例如：

$$\mathcal L_{\mathrm{KD}}=D_{\mathrm{KL}}(p_T\Vert p_\theta).$$

Teacher 对 Search、Read、Finish 的概率为 (0.8,0.15,0.05)，Student 为 (0.3,0.4,0.3)。硬标签仅告诉 Student 选择 Search；软标签还提供其他选项的相对置信度。实际 LLM 通常在 token 分布层面计算距离，而不是在工具类别上直接计算。

#### On-policy Distillation
让 Student 自己执行，Teacher 在 Student 实际访问的上下文提供监督，减少离线训练分布与部署分布的差异。简化目标为：

$$\mathcal L_{\mathrm{OPD}}=\mathbb E_{h\sim d_{\pi_\theta}}
[D_{\mathrm{KL}}(p_T(\cdot\mid h)\Vert p_\theta(\cdot\mid h))].$$
```mermaid
flowchart TD
A[Task] --> B[Student rollout]
B --> C[Visited contexts]
C --> D[Teacher supervision]
D --> E[Distillation loss]
E --> F[Update student]
F --> B
```

这里 $d_{\pi_\theta}$ 是 Student 策略诱导的上下文分布；实际算法可能用反向 KL、混合目标或其他处理，并通常将采样过程与梯度计算分开。蒸馏依赖 Teacher 信号，不等于环境奖励驱动的 RL。参考：[C5](https://huggingface.co/learn/training-agents-course/unit0/introduction) [C12](https://huggingface.co/docs/trl/main/distillation_trainer)（课程扩展）。

<a id="agents-chapter-17"></a>
### 17. Reinforcement Learning 与 Policy Gradient

与监督学习不同，强化学习不要求每一步都有专家标签，而是利用实际执行结果及奖励来更新策略。

#### 为什么不提供正确动作也能学习？
假设要训练 Coding Agent 解决编程题。SFT 需要参考代码；RL 可以让模型生成不同程序，再运行测试。通过所有测试的程序得 1，只通过一半得 0.5，全部失败得 0。模型不必知道标准解的每一行代码，也有优化方向。

```mermaid
flowchart LR
A[Programming task] --> B[Current policy]
B --> C[Generated code]
C --> D[Execute tests]
D --> E[Reward]
E --> F[Policy update]
F --> B
```

Policy Gradient 的直觉是：对于产生高奖励的轨迹，增加其动作的生成概率；对于低于基线的轨迹，降低相应概率。具体使用梯度而不是手动调整某个工具的概率。训练信号来自独立测试，模型自称“通过”不能作为奖励依据。

SFT 需要示范，而 RL 可只依靠执行结果。对于可自动验证的编程任务，运行测试用例，以通过比例作为 reward；不必标注每行代码。RL with Verifiable Rewards（RLVR）以可验证结果作为学习信号。目标为：

$$J(\theta)=\mathbb E_{\tau\sim\pi_\theta}
\left[\sum_{k=0}^{T}\gamma^k r_k\right].$$

对于只有终局奖励的任务，可令 $J(\theta)=\mathbb E[R(\tau)]$。若环境转移与模型参数无直接依赖，利用 log-derivative trick：

$$\nabla_\theta J(\theta)=\mathbb E\left[
R(\tau)\sum_{k=0}^{T}\nabla_\theta\log\pi_\theta(a_k\mid h_k,\ell)\right].$$

可以减去与当前动作无关的 baseline 以降低方差，或者使用按回合估计的 Advantage $A_k$。对于语言模型，动作 log probability 是生成 token 的 log probability 之和。环境输出不是模型采样的动作，所以不应对其求策略梯度。

**直观例子。** 一项任务有两种策略：直接回答成功概率 0.2，先调用工具再回答成功概率 0.8。RL 的任务奖励倾向于增加后者的概率，即使没有逐步人工标签。若 reward 设计错误（如奖励调用次数而非正确结果），模型可能优化错误目标。参考：[C13](https://huggingface.co/docs/trl/grpo_trainer)。

<a id="agents-chapter-18"></a>
### 18. GRPO：从组内比较到策略更新

第 17 章的策略梯度需要相对好坏的信号；GRPO 用同组多次尝试估计优势，再结合新旧策略概率比率完成更新。优势和概率比率的职责不同。

#### 用四条轨迹理解整个 GRPO 过程
给定同一个任务，让当前模型独立尝试四次，得到两个成功和两个失败。GRPO 不需要事先提供专家动作；它利用同组其他回答作为相对比较的依据。

| Rollout | 终局奖励 | 组平均值 | 标准化优势（总体标准差） |
|---:|---:|---:|---:|
| 1 | 1 | 0.5 | +1 |
| 2 | 0 | 0.5 | -1 |
| 3 | 1 | 0.5 | +1 |
| 4 | 0 | 0.5 | -1 |

这里存在三个不同模型概率概念：采样时的旧策略负责产生训练轨迹；当前策略是正在优化的模型；参考策略（若使用）提供 KL 约束。先计算优势，再利用当前与旧策略对同一 token 的概率比率决定更新；不要把优势计算本身当作完整 GRPO。

以成功轨迹中一个 token 为例，旧概率 0.4，新概率 0.44，则比率为 1.1。如果新概率变成 0.52，比率为 1.3。当裁剪范围为 0.2 时，对正优势而言，目标不再因比率超过 1.2 而继续获得额外收益。对负优势的情况则相反：过度降低概率也不会增加裁剪目标。这解释了为何需要同时有 Advantage 和 Ratio，而不只是按 reward 对输出进行分类。

#### 组内优势
Group Relative Policy Optimization 为同一任务采样 $G$ 条响应或完整轨迹，比较各自的 reward。设第 $i$ 条 reward 为 $R_i$，定义常见的标准化优势：

$$A_i=\frac{R_i-\bar R}{\sigma_R+\varepsilon},\qquad
\bar R=\frac1G\sum_iR_i.$$

**可运行 Python。** 使用总体标准差作教学演示，实际实现可能用样本标准差或其他归一化方式。

```python
from statistics import mean, pstdev
R = [1, 0, 1, 0]
mu, sigma = mean(R), pstdev(R)
A = [(r-mu)/(sigma+1e-8) for r in R]
print([round(a, 2) for a in A])  # [1.0,-1.0,1.0,-1.0]
```

若组内 reward 完全相同（例如二值奖励下全部成功或全部失败），标准化组内优势为零。与使用独立 Critic 的典型 PPO 相比，GRPO 用组内比较估计相对优势，无需单独训练价值网络。

#### 概率比率、裁剪与 KL
采样策略记为 $\pi_{\theta_{\rm old}}$，当前更新策略记为 $\pi_\theta$。对第 $i$ 条轨迹的第 $j$ 个生成 token，$c_{i,j}$ 包含该位置之前的历史及当前已生成 token：

$$\rho_{i,j}=\frac{p_\theta(w_{i,j}\mid c_{i,j})}
{p_{\theta_{\rm old}}(w_{i,j}\mid c_{i,j})}.$$

记 $M_i$ 为模型生成且参与优化的 token 集合。一种典型的 token-level clipped GRPO 损失是（教学形式，非所有实现完全相同）：

$$\begin{aligned}
\mathcal L=-\frac1G\sum_{i=1}^G\frac1{|M_i|}\sum_{j\in M_i}
\big[&\min(\rho_{i,j} A_i,\,\operatorname{clip}(\rho_{i,j},1-\epsilon,1+\epsilon)A_i)\\
&-\beta D_{\rm KL}(p_\theta\Vert p_{\rm ref})_{i,j}\big].
\end{aligned}$$

旧策略提供采样概率基准；比率衡量当前概率的变化；裁剪抑制过大的有利更新；可选 KL 正则约束偏离参考模型。注意旧策略与固定参考策略不是同一概念。若 $A=1$、$\rho=1.3$、$\epsilon=0.2$，裁剪目标为 $\min(1.3,1.2)=1.2$；若 $A=-1$、$\rho=0.7$，目标为 $\min(-0.7,-0.8)=-0.8$。这种裁剪不是对参数变化的严格全局保证。

#### 更新流程
冻结采样策略版本 → 同任务生成多条轨迹 → 计算 reward 与组优势 → 保存旧 log probabilities → 对模型 token 计算损失并反向传播 → 将新参数用于下一批 Rollout。不同实现的长度归一化、KL 估计、重要性采样和 group filtering 应明确区分。参考：[C13](https://huggingface.co/docs/trl/grpo_trainer)。

```mermaid
flowchart TD
A[One task and policy version] --> B[Rollout 1]
A --> C[Rollout 2]
A --> D[Rollout G]
B --> E[Group rewards and advantages]
C --> E
D --> E
E --> F[Masked clipped loss]
F --> G[Update policy]
G --> A
```

<a id="agents-chapter-19"></a>
### 19. Multi-turn Agent Reinforcement Learning

#### 一次 Rollout 不等于一次模型调用
考虑一个数据分析 Agent：先查看文件目录，再读取 CSV，生成 Python，遇到列名错误后检查列名，重新执行，最后提交答案。以上可能包含六轮模型生成，但只有一条完整的 Episode。若独立验证器确认最终答案正确，终局 Reward 为 1。

| Turn | 模型 Action | 环境反馈 |
|---:|---|---|
| 1 | `list_files()` | `income.csv` |
| 2 | `read_csv(...)` | 列名和数据 |
| 3 | `run_python(...)` | `KeyError` |
| 4 | `inspect_columns()` | 正确列名 |
| 5 | `run_python(...)` | 平均收入 8500 |
| 6 | `submit_answer(8500)` | 通过验证 |

在普通单轮 RL 中，奖励通常对应一段 Completion；在多轮 Agent RL 中，奖励可能对应多段模型输出和中间的环境反馈。工具结果来自环境，不能像模型生成的动作一样计入策略梯度。错误恢复也可能是成功轨迹的一部分。

#### 单轮生成与多轮环境交互
单轮 RL 一次模型生成后评价结果；多轮 Agent RL 必须让模型、Harness、环境交替运行。每条 Episode 可包含多次生成和多个工具结果。环境应具有可重置的状态、独立 Checker、有限预算以及可复现的任务配置。

```mermaid
flowchart TD
A[Task and reset] --> B[Policy]
B --> C[Tool call]
C --> D[Environment]
D --> E[Observation]
E --> B
D --> F[Terminal reward]
F --> G[Policy update]
G --> B
```

**可运行 Python：** 最小训练环境（不调用语言模型），用于理解 reset、step 和 reward。

```python
class CounterEnv:
    def reset(self, target=5):
        self.x, self.target = 0, target
        return {"x": self.x, "target": target}

    def step(self, amount):
        if amount not in (1, 2):
            return {"x": self.x, "error": "invalid"}
        self.x += amount
        return {"x": self.x}

    def reward(self):
        return float(self.x == self.target)

env = CounterEnv()
env.reset()
for action in (2, 2, 1):
    env.step(action)
assert env.reward() == 1.0
```

#### 终局奖励与信用分配
若一条轨迹先调用错误工具，随后恢复并成功，终局奖励可能为 1。对整条轨迹赋同一 Advantage 不自动识别哪一个动作造成错误。这是 Credit Assignment Problem。可根据实际任务设计成功奖励、非法调用惩罚和时间成本，例如 $R=R_{\rm success}-\lambda_1 n_{\rm tool}-\lambda_2 n_{\rm invalid}$；过强惩罚可能诱导过早结束。安全约束应由执行端强制，不依赖奖励。

TRL 的环境接口（含 `environment_factory` 或 OpenEnv 集成）可组织工具和环境；具体签名随版本变化。参考：[C13](https://huggingface.co/docs/trl/grpo_trainer) [C14](https://huggingface.co/docs/trl/openenv)（课程扩展）。

<a id="agents-chapter-20"></a>
### 20. Harness-based Training 与并行 Rollout

#### 如何把一个能运行的 Agent 变成一个能训练的 Agent？
假设单个 Agent 已经可以分析 CSV。要做在线 RL，需要同时运行多份互不影响的任务环境，记录每次模型生成的 token 和它们在采样时的 log probability，等独立 Checker 返回奖励后再构造训练批次。只保留用户可见的最后答案，无法重建多轮 GRPO 的训练信息。

| 系统 | 主要工作 |
|---|---|
| Agent Harness | 运行一个任务 |
| Rollout Manager | 组织多条独立任务轨迹 |
| Inference Server | 批量生成模型输出 |
| RL Trainer | 根据轨迹及奖励更新参数 |

例如两条轨迹不能同时修改同一个 CSV 副本，否则其中一个 Agent 的动作会改变另一个 Agent 的环境，导致奖励难以解释。独立 Sandbox 与 reset 是训练正确性的必要工程条件之一。

#### 从可部署 Harness 到可训练 Harness
部署与训练使用不同 Prompt、工具、反馈和状态管理时，模型可能无法适应真实运行分布。Harness-based Training 尽量保持主要接口契约一致，还必须提供可复现 reset、独立奖励、可训练的 token 记录及并行隔离。一个能完成任务的 Harness 不一定能训练模型。

```mermaid
flowchart TD
A[Task sampler] --> B[Rollout manager]
B --> C[Isolated agent workers]
D[Inference server] --> C
C --> D
C --> E[Trajectory buffer]
E --> F[Reward and advantage]
F --> G[Trainer]
G --> H[Weight synchronization]
H --> D
```

| Rollout 字段 | 用途 |
|---|---|
| Task / seed / episode ID | 重现任务及组别 |
| Context and generated token IDs | 重建训练输入与动作 |
| Observation / images | 条件上下文 |
| Model-token mask | 排除环境 token |
| Old log probabilities | 新旧策略比率 |
| Reward / termination | 优势、评估与过滤 |
| Policy version | 处理模型同步与策略滞后 |

Rollout Manager 分配任务与 Worker；Inference Server 批量生成；每个 Worker 持有独立的环境和 Python Session；Trainer 读取轨迹、计算 loss、更新权重。同步训练等待一批 Rollout 完成再更新；异步训练可将推理和训练重叠，但存在旧模型样本、policy lag 与权重同步问题，需要版本标记、过滤或适当的修正。不要将异步训练误解为无需保证采样概率一致性。

#### 何时需要训练？
若冻结模型已满足成功率、延迟和成本要求，可以不训练。否则先改善明显的接口问题，建立 baseline；SFT 解决调用格式与基本决策，蒸馏迁移 Teacher 能力，RL 优化可验证任务奖励。三者不必按固定顺序全部使用。

**阶段验收。** 能从 Trace 构造带 Mask 的监督样本，解释 SFT/蒸馏/RL 的区别，推导 GRPO 比率与组优势，并画出多轮 Rollout 与 Trainer 的数据流。参考：[C5](https://huggingface.co/learn/training-agents-course/unit0/introduction) [C13](https://huggingface.co/docs/trl/grpo_trainer) [C15](https://huggingface.co/docs/trl/async_grpo_trainer)（并行、异步部分为扩展）。

<a id="agents-references"></a>
## 参考源码与资料

<a id="agents-references-general"></a>

### 通用 Agent 与训练

- [C5](https://huggingface.co/learn/training-agents-course/unit0/introduction) HF Training Agents Course.
- [C10](https://huggingface.co/docs/trl/sft_trainer) TRL：SFTTrainer.
- [C11](https://huggingface.co/docs/peft/conceptual_guides/lora) PEFT：LoRA.
- [C12](https://huggingface.co/docs/trl/main/distillation_trainer) TRL：Distillation.
- [C13](https://huggingface.co/docs/trl/grpo_trainer) TRL：GRPO.
- [C14](https://huggingface.co/docs/trl/openenv) TRL：OpenEnv.
- [C15](https://huggingface.co/docs/trl/async_grpo_trainer) TRL：Async GRPO.
