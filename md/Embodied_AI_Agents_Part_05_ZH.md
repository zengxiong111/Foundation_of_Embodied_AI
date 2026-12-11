---
subtitle: "从通用 Agent 到可训练的 Robot-Use Agent"
date: "2026-12-11"
---

# 具身智能 Agent（五）：推理与部署

**从通用 Agent 到可训练的 Robot-Use Agent**

**2026-12-11 · 第五版拆分修订**

[课程仓库](https://github.com/zengxiong111/Foundation_of_Embodied_AI) · [English](Embodied_AI_Agents_Part_05_EN.md) · [PDF](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_Part_05_ZH.pdf) · [原版讲义](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_ZH.pdf)

原作：Xiong Zeng and contributors · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。基于 2026-12-10 第五版拆分，保留原章节编号并补充知识衔接。

[具身智能体课程目录](https://github.com/zengxiong111/Foundation_of_Embodied_AI/blob/main/syllabus/COURSE_MAP_ZH.md#embodied-agents) · [上一讲 23](Embodied_AI_Agents_Part_04_ZH.md)

## 目录

- [Part V. 推理与部署](#agents-part-v)
  - [42. Agent Inference Latency](#agents-chapter-42)
  - [43. KV Cache 与 Speculative Decoding](#agents-chapter-43)
  - [44. Local VLM Serving](#agents-chapter-44)
  - [45. Real2Sim 与 Sim2Real](#agents-chapter-45)
  - [46. 真机集成、安全验证与结课总结](#agents-chapter-46)
- [参考源码与资料](#agents-references)
  - [具身系统：HexaShell](#agents-references-hexashell)
  - [具身训练与部署：Fast-RUA](#agents-references-fast-rua)

| 项目 | 说明 |
|---|---|
| 主题 | 推理与部署 |
| 课程编号 | 24 |
| 讲义章节 | 第 42–46 章 |
| 修订日期 | 2026-12-11 |
| 许可 | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · Xiong Zeng and contributors |

<a id="agents-part-v"></a>
## Part V. 推理与部署

<a id="agents-chapter-42"></a>
### 42. Agent Inference Latency

前四部分得到具备任务决策能力的机器人 Agent。部署还要求满足延迟、接口及物理安全约束；本部分先优化推理，再验证仿真与真机的一致性。

#### Fast-RUA 的“Fast”来自哪里？
高层 Agent 决策变快，可以通过四种不同方法：把几何计算交给专用工具，降低模型需要自行完成的计算；用 Concise SFT 减少输出长度；用 non-thinking 输出模式避免长显式推理；用推理引擎、缓存和推测解码减少生成时间。它们分别优化问题结构、模型行为与推理系统。

| 方法 | 主要减少什么？ |
|---|---|
| 3D Harness | 模型需要承担的空间计算 |
| Concise SFT | 需要生成的 token 数 |
| KV Cache | 重复处理历史前缀的开销 |
| Speculative Decoding | 生成 token 的串行计算开销 |

即使模型决策小于一秒，抓取、移动或等待环境稳定仍需物理时间。因此必须测量模型决策时间和任务端到端时间，不能将两者混用。

模型决策延迟不是机器人控制频率。串行的一轮可近似分为模型、感知、RPC、运动和反馈时间：

$$T_{\rm turn}\approx T_{\rm model}+T_{\rm perception}+T_{\rm RPC}+T_{\rm motion}+T_{\rm feedback}.$$
$$T_{\rm model}\approx T_{\rm prefill}+\frac{N_{\rm gen}}{v_{\rm decode}}.$$

若模型 1.0 s，感知 0.3 s，RPC 0.1 s，运动 2.0 s，反馈 0.1 s，总耗时 3.5 s。模型加速 5 倍后，总耗时仍为 2.7 s，端到端加速 1.30 倍。并发执行时应测量关键路径而非简单累加。Fast-RUA 报告的亚秒级指标是提交当前观测到完整工具调用生成的决策延迟，不包括全部机器人动作时间，也不是所有硬件上的保证。

实际部署应报告 TTFT（首 token 时间）、TPOT（后续 token 平均时间）、完整工具调用延迟、P50/P95、每个模块的耗时和任务总耗时。训练效率也与每条 Rollout 的生成量、仿真时长及 GPU 利用率有关。参考：[F13](https://github.com/roboterax/Fast-RUA/blob/main/serving/README.md) [F16](https://arxiv.org/html/2612.06021v1)。

<a id="agents-chapter-43"></a>
### 43. KV Cache 与 Speculative Decoding

单次模型调用包含处理输入和生成输出的时间。KV Cache 减少重复计算，推测解码提高解码效率，它们与减少输出 token 数是不同手段。

#### 为什么多轮 Agent 特别适合缓存？
第 1 轮输入为系统规则、工具说明、任务和初始图像。第 2 轮通常保留这些内容，再追加第一轮代码与新观测；第 3 轮继续追加。若每轮都重新计算全部历史，就会浪费大量计算。兼容的 Prefix Cache 可重用先前计算的 Key/Value；新增的 token 仍需处理。

推测解码解决另一个问题：普通自回归生成必须逐 token 解码；Draft Mechanism 可先提出多个候选 token，再让目标模型并行验证一段候选序列。只有被目标模型接受的部分才继续使用，其加速收益取决于接受率、模型、硬件和执行开销。这与 Concise SFT 减少需要生成的 token 数不同。

#### KV Cache 与多轮上下文
Transformer 自回归生成时可缓存前缀 token 对应的 Key/Value，减少重复计算。Agent 的下一轮通常在之前上下文后加入新反馈，因此可在兼容前缀时复用缓存。单次请求内部 KV cache 与跨请求 prefix cache 不完全等同；跨请求复用还需推理引擎支持、模板与 token 前缀匹配。图片更换、历史压缩、模型版本变化均可能使部分缓存失效。

```mermaid
flowchart LR
A[Stable context prefix] --> B[Cached keys and values]
C[New observation] --> D[New prefill]
B --> E[Decode next action]
D --> E
```

#### Speculative Decoding
较轻量的 Draft Mechanism 提出若干候选 token，目标模型并行验证接受的部分。标准无损方案需满足正确接受/拒绝规则；实际加速与候选接受率、并行计算开销和序列长度有关。Fast-RUA 仓库 2026-12-09 的更新将 DFlash2 与 non-thinking 用于新版 3D Harness 的默认评估配置。[F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F13](https://github.com/roboterax/Fast-RUA/blob/main/serving/README.md)

```mermaid
flowchart LR
A[Context] --> B[Draft candidates]
B --> C[Target verification]
C --> D[Accepted output]
D --> A
```

减少 token 数（Concise SFT）与提高每秒生成量（Serving）是两个独立优化方向。推测解码不能加速机械臂本身，也不能替代感知与安全检查。

<a id="agents-chapter-44"></a>
### 44. Local VLM Serving

#### 真正部署的不是一个孤立模型文件
训练后的 Qwen Checkpoint 由本地推理服务加载；Agent Harness 发送任务、图像与历史，服务生成代码；Harness 执行 Robot API、获取新观察并继续发起请求。机器人控制器仍运行自己的反馈回路。只有模型、模板、工具协议、感知服务、控制器与 Adapter 都对齐，模型输出才能成为物理行为。

```mermaid
flowchart LR
A[Trained checkpoint] --> B[Local inference service]
B --> C[Robot harness]
C --> B
C --> D[Robot adapter]
D --> E[Robot and sensors]
E --> D
D --> C
```

本地部署将模型推理服务与机器人 Harness 分离。Harness 通过兼容协议发送 Messages、图像、Tools 和采样配置；Inference Server 返回代码或工具调用；可信执行器将其变成运动请求。服务与机器人控制进程可部署在不同主机，但网络超时、权限、模型版本、连接中断和状态同步需要独立处理。

| 服务检查 | 原因 |
|---|---|
| Model / tokenizer / processor | 确保训练与推理模板相同 |
| Thinking mode / tool parser | 正确解析完整动作 |
| Context budget / image handling | 防止超长或观测缺失 |
| Cache / batching / speculative decode | 优化延迟与吞吐 |
| Timeouts / cancellation / logging | 可诊断故障并安全停止 |

Fast-RUA 源码入口包括 `harness/`、`sft/`、`rl/`、`src/fast_rua/`、`serving/` 和 `examples/eval/`。先确认 Harness 的单任务评估，再运行 `examples/eval/eval_libero.sh` 或对应多节点脚本。版本、环境与 checkpoint 按官方 README 配置，避免混用旧评估脚本和新版 serving 默认值。参考：[F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F13](https://github.com/roboterax/Fast-RUA/blob/main/serving/README.md)。

<a id="agents-chapter-45"></a>
### 45. Real2Sim 与 Sim2Real

推理服务正常运行不代表机器人已经可以安全执行任务。需要进一步验证感知坐标、运动接口、执行反馈和物理限制。

#### Zero-shot 真机部署不等于什么都不用做
高层 Agent 生成统一工具代码，因而可以复用相当一部分已训练决策能力。仿真中的 `goto` 与真机中的 `goto` 必须表达一致的坐标、运动与错误语义。但即使不用真机数据微调 VLM，也需要完成相机标定、TCP 对齐、工作空间与碰撞检查、SDK 集成和真实任务验证。

| 概念 | 含义 |
|---|---|
| 不使用真机训练数据 | 模型没有通过真实机器人轨迹进行微调 |
| 不使用目标本体相关仿真 | 仿真训练也未针对该机器人配置 |
| 不需要工程适配 | 原接口已能可靠连接设备 |

这三者不是同一个条件。目标本体相关的仿真数据可以帮助迁移，但不能替代真机安全验证。Fast-RUA 的 FR3 相关 Checkpoint 是阅读该区别的实际参考。[F14](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot.md) [F16](https://arxiv.org/html/2612.06021v1)

统一 Robot API 降低模型对具体本体的依赖，却不能消除物理差异。Real2Sim 是将真实系统的关键几何、传感与控制语义复现到仿真；Sim2Real 是将在仿真验证或训练的系统迁移到真实设备。迁移高层决策模型通常比直接迁移动力学敏感的低层策略更容易复用接口，但仍依赖准确感知与可靠控制。

```mermaid
flowchart TD
A[Real robot and measured setup] --> B[Real2Sim alignment]
B --> C[Matched simulation backend]
C --> D[Evaluate or train agent]
D --> E[Sim2Real adapter]
E --> F[Read-only and bounded tests]
F --> G[Real task evaluation]
G --> B
```

| 差异来源 | 必须验证 |
|---|---|
| Camera | 内外参、畸变、深度单位、遮挡和时延 |
| Geometry | Base、World、TCP、物体位置和尺寸 |
| Motion | 工作空间、关节限位、速度、轨迹、控制反馈 |
| Dynamics / contact | 摩擦、质量、柔顺、抓取与接触误差 |
| Tool semantics | 状态、异常、预算、任务终止 |

同一 `goto` 目标在仿真与真机都为 x=0.30 m，如果 TCP 或相机外参有 0.02 m 偏差，实际目标仍可能产生厘米级误差。应通过标定、契约测试及低风险受控测试缩小差距，而不是只验证代码是否运行。必要时使用域随机化或面向实际配置的仿真任务，这是通用工程方法，不代表两个项目均使用了相同训练策略。参考：[H9](https://github.com/HexaFuture/HexaShell/blob/main/docs/adding_benchmarks_and_robots_zh.md) [H11](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/real) [F14](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot.md) [F15](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/real/franka)。

<a id="agents-chapter-46"></a>
### 46. 真机集成、安全验证与结课总结

#### 回到课程最开始的四个问题
通用 Agent 解释模型如何通过 Tool 与 Environment 交互；通用 Agent Training 解释如何利用专家轨迹或环境奖励更新模型；HexaShell 展示如何把同一套 Harness 思想迁移到机器人感知和运动；Fast-RUA 展示如何在这个具身闭环中收集数据、进行 SFT 与 RL，并部署高效 VLM。

| 知识层次 | 最应该掌握的能力 |
|---|---|
| Agent Loop | 解释每轮决策、工具、反馈和停止 |
| Agent Harness | 实现可信执行、上下文、记录和验证 |
| Agent Training | 区分 SFT、蒸馏、GRPO 和环境交互 |
| Embodied Harness | 追踪代码到空间感知和底层控制 |
| Embodied Post-training | 理解专家数据、在线 Rollout 与模型更新 |
| Deployment | 区分推理延迟、物理执行时间和安全验收 |

关键不是记住某个仓库所有接口，而是能够把新项目映射到这套统一机制，并判断任务失败主要来自模型、工具、感知、控制还是评估。

#### 部署流程
| 阶段 | 验收要点 |
|---|---|
| 仿真和契约测试 | 坐标、工具参数、运动及错误语义一致 |
| 真机只读测试 | 观测、标定、TCP、连接、时间戳一致 |
| 受控运动 | 独立安全层、低速、边界、碰撞监控、急停、人工授权 |
| 任务评估 | 逐级增加复杂度，记录成功率、失败及延迟 |

Fast-RUA 论文在 Franka Research 3 上 5 项任务各 10 次，基础模型加同一 Harness 成功 9/50（18%），训练模型 35/50（70%）。这是该平台与协议下的结果，不代表其他机器人。论文的 zero-shot 指不使用真机训练数据；仓库另有面向 FR3 的定制仿真训练 checkpoint。无需真机微调不等于无需适配或目标本体相关仿真。[F14](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot.md) [F16](https://arxiv.org/html/2612.06021v1)

#### 一套系统，两种优化方向
完整性能由模型参数 $\theta$ 和 Harness 设计 $\phi$ 共同决定。固定模型改进工具、几何、控制、Prompt 和安全；固定主要接口，通过 SFT、蒸馏或 RL 改进模型；通过独立评估分析失败，交替优化。学习型低层策略也可作为工具独立训练和部署，不必由 VLM 逐帧控制。

$$\boxed{\max_{\theta,\phi}J(\theta,\phi)
=\max_{\theta,\phi}\mathbb E_{\tau\sim p_{\theta,\phi}}[R(\tau)]}$$
```mermaid
flowchart TD
A[Model and harness] --> B[Independent evaluation]
B --> C[Failure analysis]
C --> D[Improve harness]
C --> E[Collect data and train model]
D --> F[Improved agent]
E --> F
F --> B
```

**结课验收。** 学生应能够完整解释 General Agent 的闭环运行、模型如何从真实轨迹学习、具身 Harness 如何将代码变成物理行为、Fast-RUA 如何进行多轮 SFT/RL，以及如何将训练后的模型部署到经过独立验证的机器人系统。通用原理、具身系统和训练算法必须互相配合；任何一层不能代替其他层。参考：[H1](https://github.com/HexaFuture/HexaShell/blob/main/README.md) [H12](https://github.com/HexaFuture/HexaShell) [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F16](https://arxiv.org/html/2612.06021v1)。

<a id="agents-references"></a>
## 参考源码与资料

<a id="agents-references-hexashell"></a>

### 具身系统：HexaShell

- [H1](https://github.com/HexaFuture/HexaShell/blob/main/README.md) HexaShell：项目总览.
- [H9](https://github.com/HexaFuture/HexaShell/blob/main/docs/adding_benchmarks_and_robots_zh.md) HexaShell：适配指南.
- [H11](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/real) HexaShell：真机后端.
- [H12](https://github.com/HexaFuture/HexaShell) HexaShell：项目与 HexaModel 更新.

<a id="agents-references-fast-rua"></a>

### 具身训练与部署：Fast-RUA

- [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) Fast-RUA：项目总览.
- [F13](https://github.com/roboterax/Fast-RUA/blob/main/serving/README.md) Fast-RUA：Serving.
- [F14](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot.md) Fast-RUA：FR3 部署.
- [F15](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/real/franka) Fast-RUA：FR3 适配.
- [F16](https://arxiv.org/html/2612.06021v1) Fast-RUA：论文.
- [F17](https://roboterax.github.io/Fast-RUA/) Fast-RUA：项目主页.
