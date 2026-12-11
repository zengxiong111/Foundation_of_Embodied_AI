# 具身智能基础：课程地图

**简体中文** | [English](COURSE_MAP_EN.md) | [PDF](COURSE_MAP_ZH.pdf)

课程分为**理论与算法（12 个主题）**、**工程与系统（7 个主题）**和**具身智能体（5 个主题）**。前两部分可并行学习，第三部分将通用 Agent 原理连接到机器人任务执行、后训练与部署。

课程编号 1–24 按当前显示顺序排列，与 [README](https://github.com/zengxiong111/Foundation_of_Embodied_AI/blob/main/README.zh-CN.md) 一致。

## 目录

- [三大课程部分](#map-section-01)
- [全栈概念图](#map-section-02)
- [推荐学习路线与交叉关系](#map-section-03)
- [教程内容简介](#map-section-04)
  - [理论与算法（1–12）](#theory-algorithms)
  - [工程与系统（13–19）](#engineering-systems)
  - [具身智能体（20–24）](#embodied-agents)

<a id="map-section-01"></a>

## 三大课程部分

- **Part I：理论与算法（1–12）**：基础原理、机器人学习算法、具身基础模型及 VLA和WAM的后训练。
- **Part II：工程与系统（13–19）**：开发工具、标定、仿真训练、实时推理、通信与系统集成。
- **Part III：具身智能体（20–24）**：通用 Agent 架构、机器人任务执行、后训练、评估与真机部署。

课程共 24 个主题、48 份 Markdown 和 48 份 PDF。

<a id="map-section-02"></a>

## 全栈概念图

```mermaid
flowchart LR
 A["任务指令"] --> B["视觉 / 状态估计"]
 B --> C["高层 VLA / WAM 动作策略"]
 C --> P["动作适配 / 策略部署"]
 P --> D["运控策略 / 底层控制器"]
 D --> T["SDK / 实时通信"]
 T --> E["机器人与环境"]
 E --> B
 F["示教数据 / 模仿学习"] --> C
 G["物理引擎 / 仿真平台"] --> H["PPO / SAC / MBRL 策略优化"]
 H --> C
 H --> D
 M["学习动力学 / BPTT"]
 G --> M
 M --> H
 A --> X["具身智能 Agent / 任务编排"]
 X --> B
 X --> C
 E --> X
```

- **理论与算法**解释视觉、策略学习、模型和控制的原理。
- **工程与系统**实现仿真、感知、计算、通信、部署和机器人反馈闭环。
- **具身智能体**编排任务、调用感知与执行接口，并依据反馈推进任务。

动作适配与底层接口取决于机器人及动作空间；不同 VLA/WAM 不必经过同一种运控策略。

<a id="map-section-03"></a>

## 推荐学习路线与交叉关系

以下路线可跨三个部分选课。

### 路线 A：理论研究

深度学习基础 **1** → 模仿学习和VLA **8** → 流匹配 **9** → PPO **5** / SAC **6** → 基于模型的强化学习 **7** → GR00T/SONIC **10** → 世界动作模型 **11** → VLA和WAM的后训练 **12**。

按研究问题补充视觉基础模型 **2**、动力学 **3**、底层控制 **4**。完整数学推导可作进阶阅读，不要求全部推导完成后才能实践。

### 路线 B：机器人工程

Git **13** / ROS 2 **14**（按需）→ 相机标定 **15** → 动力学 **3** / 底层控制 **4** → 仿真与强化学习 **16** → 运动控制强化学习 **17** → 高效训练与实时推理 **18** → 通信与实时系统 **19**。

关注训练环境、动作语义、执行器参数、实时频率、时延、同步和异常处理。PPO/SAC 的算法推导见 **5/6**，工程主题 **16/17** 侧重任务、训练、评估与仿真到现实。

### 路线 C：具身智能全栈

交叉采用 A/B 路线，以“机器人感知/控制 → 仿真与训练 → 模仿学习、强化学习和基础模型 → VLA和WAM的后训练 → 实时部署与反馈”连接两部分，围绕感知—策略—控制—机器人闭环组织学习，再通过具身智能体课程 **20–24** 学习任务编排、执行反馈和系统评估。

### 理论与工程的交叉关系

| 理论主题 | 工程连接点 |
|---|---|
| 视觉基础模型（2） | 相机标定（15）、实时推理（18） |
| 动力学（3）与底层控制（4） | 仿真（16）、运控训练（17）、实时系统（19） |
| PPO（5）/ SAC（6）/ 基于模型的强化学习（7） | 仿真训练（16）、运动控制强化学习（17） |
| 模仿学习和VLA（8）/ 流匹配（9） | 策略训练流程（16）、高效推理（18） |
| GR00T/SONIC（10）/ 世界动作模型（11） | 实时推理（18）、系统集成（19） |
| VLA和WAM的后训练（12） | 训练/推理（18）、真机反馈与通信（19） |

这些关系表示知识连接，不表示某门工程课程完整覆盖另一门理论课程的全部实现细节。

<a id="map-section-04"></a>

## 教程内容简介

<a id="theory-algorithms"></a>

### Part I：理论与算法

#### 1. 深度学习基础

[深度学习基础](../md/Deep_Learning_Foundations_ZH.md)：以机器人任务串联线性模型、MLP、损失函数、反向传播与可靠训练；学习 CNN/ViT 视觉 Token、Q/K/V 与手算注意力、Transformer 模块及多模态动作头，再连接预训练、SFT/LoRA、强化学习后训练、部署时序与控制器接口。BPTT 与可微世界模型作为进阶附录。

#### 2. 视觉基础模型

[视觉基础模型](../md/Visual_State_Estimation_ZH.md)：比较分割、位姿估计、双目深度与三维基础模型，理解已知物体、双目几何、未知形状和人体示教四类机器人工作流。

#### 3. 机器人动力学

[机器人动力学](../md/Robot_Dynamics_Embodied_CN.md)：从一次抓取建立物理直觉，学习执行器响应、质量与惯量、关节耦合、雅可比力映射、接触与摩擦；将固定基座和浮动基座动力学连接到底层控制、仿真参数及仿真到现实故障诊断。

#### 4. 底层控制

[底层控制](../md/Robot_Low_Level_Control_ZH.md)：从电机伺服环、PD/PID 与 MIT 模式连接到阻抗、导纳和接触控制，理解策略动作语义与执行器响应、仿真硬件对齐及受保护调参之间的关系。

#### 5. PPO / 行动者–评论家

[PPO / 行动者–评论家](../md/PPO_完整推导与设计动机_中文.md)：从策略梯度、贝尔曼目标与 GAE 推导 PPO-Clip 和行动者–评论家学习，理解高斯策略更新、梯度隔离及机器人非对称观测。

#### 6. Q 学习 / SAC

[Q 学习 / SAC](../md/SAC_Complete_Derivation_CN.md)：从 Bellman 方程、TD/Q-learning 与 Fitted Q-Iteration 连接 DQN 和连续动作行动者–评论家方法；推导现代 SAC 的 Critic、Actor 与温度损失，比较 PPO、DQN 和 SAC，并联系 HIL-SERL 与 VLA/WAM 动作块价值学习；数学细节放入附录。

#### 7. 基于模型的强化学习

[基于模型的强化学习](../md/Model_Based_RL_Differentiable_World_Models_ZH.md)：从 Dyna、PETS、MBPO 与 Dreamer 理解学习动力学如何支持规划、合成训练数据与潜空间想象；推导闭环中的 BPTT，再由 SHAC 的短视野评论家自举连接到 SuperMimic 的学习代理动力学。区分模型拟合与策略想象的视野，并讨论接触梯度可靠性和模型偏差。

#### 8. 模仿学习和VLA

[模仿学习和VLA](../md/Data_Imitation_Learning_ZH.md)：从 BC/DAgger 与人类纠错数据连接到 ACT、扩散/流匹配动作块和多模态 VLA 策略；区分预测与执行视野、动作前缀连续性及过期条件信息，比较 RTC、训练时 RTC、VLASH/FutureRTC、RDP 与 RTR 如何互补地处理物理时钟下的实时执行。

#### 9. 流匹配

[流匹配](../md/Flow_Matching_详细推导_精简版.md)：推导条件流匹配、速度场及训练目标，理解 ODE 积分如何将噪声转换为带条件的机器人动作序列。

#### 10. GR00T 与 SONIC

[GR00T 与 SONIC](../md/System1_System0_GR00T_SONIC_CN.md)：以 GR00T 与 SONIC 解释人形机器人的 System 1/System 0 分层控制，连接高层动作块、运动表示、全身策略与低层执行。

#### 11. 世界动作模型

[世界动作模型](../md/World_Action_Models_ZH.md)：学习未来视频信息如何监督机器人动作，比较联合生成、特征条件化与仅动作推理；以 DreamZero、Dream-1 讨论训练与跨本体迁移，区分 Fast-WAM 和两条 Faster-WAM 路线，并从数据、鲁棒性、算力、延迟及接触控制需求比较 VLA/WAM。

#### 12. VLA和WAM的后训练

[VLA和WAM的后训练](../md/Embodied_Post_Training_ZH.md)：比较预训练 VLA 与 WAM 的监督微调和强化学习后训练，学习六类 VLA 强化学习路线、结合在线视频 SFT 与 Flow-SDE 的 WAM-RL，并联系行动者–评论家语义、RLinf 集成与机器人部署边界。

<a id="engineering-systems"></a>

### Part II：工程与系统

#### 13. Git 基础

[Git 基础](../md/Git_使用教程_中文版.md)：理解 Git 的工作区、暂存区与提交历史，学习 GitHub 协作中的分支、拉取请求、冲突处理及常见恢复命令。

#### 14. ROS 2 基础

[ROS 2 基础](../md/ROS2_Robot_Learning_Tutorial_ZH.md)：理解节点、Topic、Service、Action、QoS 与 TF，学习通过 ROS 2 接口连接传感器、状态估计、策略推理与控制器。

#### 15. 相机标定

[相机标定](../md/Robot_Camera_Calibration_Tutorial_ZH.md)：学习相机内参、畸变、外参及手眼标定，理解 RGB-D 观测与坐标变换如何转化为机器人坐标系中的物体位姿。

#### 16. 仿真与强化学习

[仿真与强化学习](../md/Isaac_MuJoCo_RL_完整教程_中文.md)：区分模型描述、物理求解器、场景与 RL 任务框架，比较 Isaac Sim/Lab、MuJoCo/mjlab、Genesis World 和 Newton；串联机器人建模、观测/动作/奖励/重置、训练评估及仿真到现实接口对齐，按任务需求选择工具。

#### 17. 运动控制强化学习

[运动控制强化学习](../md/Embodied_Motion_Control_RL_Tutorial_ZH.md)：通过观测、目标、动作、奖励与重置定义闭环运控任务；区分从零强化学习、运动跟踪、残差学习与 PPO/SAC、基于模型的优化，将参考动作和通用控制连接到教师–学生、RMA 及仿真到现实。以 G1 速度跟踪和 TRON2/Revo3 螺丝刀操作串联成功、泛化与恢复能力的评估。

#### 18. 高效训练与实时推理

[高效训练与实时推理](../md/Efficient_Training_Real_Time_Inference_ZH.md)：连接 Transformer 与 VLA/WAM 的训练成本、FlashAttention 和有效缓存，学习 DreamZero 加速、少步推理、异步机器人控制、RTC 与云端时延。

#### 19. 通信与实时系统

[通信与实时系统](../md/Robot_Communication_Real_Time_Systems_ZH.md)：区分 ROS 2/DDS、SDK 与 CAN/EtherCAT 总线，学习时间戳、数据新鲜度、延迟与抖动、多频率调度、异步推理及机器人反馈闭环中的故障处理。

<a id="embodied-agents"></a>

### Part III：具身智能体

建议按 20–24 的顺序阅读。五份讲义沿用合订版的第 1–46 章编号。

#### 20. 通用 Agent：原理与实现

[通用 Agent：原理与实现](../md/Embodied_AI_Agents_Part_01_ZH.md)（第 1–11 章）。从 LLM、工具调用和 CodeAct 出发，实现最小 Agent Harness，学习运行时、上下文管理与评估。

#### 21. 通用 Agent：训练原理与系统

[通用 Agent：训练原理与系统](../md/Embodied_AI_Agents_Part_02_ZH.md)（第 12–20 章）。以轨迹数据学习监督微调、LoRA、蒸馏和强化学习，理解多轮决策、GRPO 与并行 Rollout。

#### 22. 具身 Agent：统一机器人架构

[具身 Agent：统一机器人架构](../md/Embodied_AI_Agents_Part_03_ZH.md)（第 21–31 章）。将感知、空间定位、规划、机器人 API 与执行反馈接入统一 Harness，学习跨本体适配和任务评估。

#### 23. 具身 Agent：后训练

[具身 Agent：后训练](../md/Embodied_AI_Agents_Part_04_ZH.md)（第 32–41 章）。串联专家轨迹采集、Robot-use SFT、VQA 联合训练、在线强化学习和分布式 Rollout。

#### 24. 推理与部署

[推理与部署](../md/Embodied_AI_Agents_Part_05_ZH.md)（第 42–46 章）。分析推理延迟，学习 KV Cache 与推测解码，将本地 VLM 推理连接到 Real2Sim、Sim2Real 与真机验证。

[第五版合订版 PDF](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_ZH.pdf)
