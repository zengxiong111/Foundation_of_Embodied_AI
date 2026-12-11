---
subtitle: "从通用 Agent 到可训练的 Robot-Use Agent"
date: "2026-12-11"
---

# 具身智能 Agent（三）：具身 Agent：统一机器人架构

**从通用 Agent 到可训练的 Robot-Use Agent**

**2026-12-11 · 第五版拆分修订**

[课程仓库](https://github.com/zengxiong111/Foundation_of_Embodied_AI) · [English](Embodied_AI_Agents_Part_03_EN.md) · [PDF](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_Part_03_ZH.pdf) · [原版讲义](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_ZH.pdf)

原作：Xiong Zeng and contributors · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。基于 2026-12-10 第五版拆分，保留原章节编号并补充知识衔接。

[具身智能体课程目录](https://github.com/zengxiong111/Foundation_of_Embodied_AI/blob/main/syllabus/COURSE_MAP_ZH.md#embodied-agents) · [上一讲 21](Embodied_AI_Agents_Part_02_ZH.md) · [下一讲 23](Embodied_AI_Agents_Part_04_ZH.md)

## 目录

- [Part III. 具身 Agent：统一机器人架构](#agents-part-iii)
  - [21. 从 General Agent 到 Embodied Agent](#agents-chapter-21)
  - [22. 统一的 Embodied Agent Harness](#agents-chapter-22)
  - [23. Episode、Session 与 Robot API](#agents-chapter-23)
  - [24. CodeAct 与机器人代码运行时](#agents-chapter-24)
  - [25. 视觉感知与 Spatial Grounding](#agents-chapter-25)
  - [26. 三维几何与 Perception Tools](#agents-chapter-26)
  - [27. Motion Planning、IK 与底层控制](#agents-chapter-27)
  - [28. Robot Adapter 与跨本体迁移](#agents-chapter-28)
  - [29. 具身 Context Engineering 与 Skill Learning](#agents-chapter-29)
  - [30. 执行反馈、物理安全与错误恢复](#agents-chapter-30)
  - [31. 仿真 Benchmark、Task Checker 与评估](#agents-chapter-31)
- [参考源码与资料](#agents-references)
  - [具身系统：HexaShell](#agents-references-hexashell)
  - [具身训练与部署：Fast-RUA](#agents-references-fast-rua)

| 项目 | 说明 |
|---|---|
| 主题 | 具身 Agent：统一机器人架构 |
| 课程编号 | 22 |
| 讲义章节 | 第 21–31 章 |
| 修订日期 | 2026-12-11 |
| 许可 | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · Xiong Zeng and contributors |

<a id="agents-part-iii"></a>
## Part III. 具身 Agent：统一机器人架构

<a id="agents-chapter-21"></a>
### 21. 从 General Agent 到 Embodied Agent

前两部分建立了 Agent 执行与训练的通用机制。本部分保留这套机制，将数字环境换成机器人，并引入视觉、本体状态、运动控制及物理安全。

#### 把已经学会的 Agent 模块换成机器人版本
通用 Agent 的 `read_file()` 读取数字环境，具身 Agent 的 `robot.look()` 读取物理环境；前者的 `run_python()` 可以计算结果，后者的 `robot.goto()` 可以请求机器人运动。两者仍然由同一个闭环组织起来：模型根据当前观察生成下一步操作，Harness 执行，环境提供反馈。区别在于机器人的动作存在真实物理副作用，且观测具有误差和时延。

在具身系统中，VLM 负责“下一步做什么”，几何工具计算“物体在哪里”，运动规划和控制负责“怎样到达目标”。无需让 VLM 在每次关节控制周期重新推理，也无需让它从图像中直接猜出所有三维坐标。

通用 Agent 的模型、工具、运行时和任务验证机制不变，但环境变成具有动力学、接触和传感限制的物理世界。VLM 根据图像与历史反馈生成代码或工具调用。机器人 Controller 负责把语义目标转成可执行控制，而不是让模型逐个预测伺服周期的指令。

| 组成 | General Agent | Embodied Agent |
|---|---|---|
| Policy | LLM | VLM |
| Observation | 文本、文件、工具反馈 | 图像、深度、本体状态 |
| Action | 函数调用、代码 | 感知、运动与技能调用 |
| Environment | 数字服务 | 仿真或物理世界 |
| Checker | 答案或文件验证 | 物理目标条件 |

#### 与 VLA 的关系
传统 VLA 往往预测连续/离散动作或 Action Chunk；Robot-Use Agent 预测可执行程序，由 Harness 将其转为轨迹与连续控制。假设末端沿 x 移动 0.02 m，直接动作策略可能输出 `[0.02,0,0,...]`，代码式 Agent 则请求 `move_relative(dx=0.02)`。两者均需底层控制；后者可以将已训练 VLA/RL Policy 封装成 Tool，负责高层选择、监控、切换。不是互斥范式。参考：[H1](https://github.com/HexaFuture/HexaShell/blob/main/README.md) [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F16](https://arxiv.org/html/2612.06021v1)。

<a id="agents-chapter-22"></a>
### 22. 统一的 Embodied Agent Harness

#### 如何理解 HexaShell 的设计动机？
如果每个机器人任务都需要一个专门的函数，如 `pick_cup()`、`move_block()` 和 `open_drawer()`，新任务就可能需要额外编写技能。HexaShell 采用另一种思路：把观察、定位、测量、移动和夹爪等通用能力提供给 VLM，由模型在执行过程中组合。这既是 Code Agent，也是一个分层机器人系统。

| 组成 | 可以类比为通用 Agent 中的什么？ |
|---|---|
| VLM | 决策模型 |
| Episode / Runtime | Agent Loop 与 Context Manager |
| Python Worker / Proxy | Tool Executor 与受控代码执行 |
| Robot API | Tool Registry 和可用函数 |
| Perception / Motion | 工具的可信实现 |
| Backend / Adapter | 与外部环境连接的接口 |
| Checker | 独立任务评估 |

更换机器人时，尽可能保留前面几层，只适配本体相关接口和任务语义。这是统一 Harness 的主要价值，而不是宣称任何机器人无需工程适配即可完成任意任务。

HexaShell 是具身 Code Agent 的代表性系统。其核心思路是将感知、几何与运动能力抽象成可组合的 Robot API，在运行时接入不同机器人或 Benchmark。Fast-RUA 在此类 3D Harness 上引入系统化后训练。下图为教学统一架构，不意味着两个仓库内部完全相同。

```mermaid
flowchart TD
A[Task and observations] --> B[VLM policy]
B --> C[Episode and context]
C --> D[Python sandbox and proxy]
D --> E[Trusted robot host]
E --> F[Perception and geometry]
E --> G[Motion and control]
F --> H[Backend and adapter]
G --> H
H --> I[Simulator or real robot]
I --> J[Feedback]
J --> C
C --> B
I --> K[Task checker]
```

| 层级 | 主要责任 |
|---|---|
| Decision | 任务理解、空间推理、代码生成 |
| Runtime | 解析、执行、Session、上下文、记录 |
| Robot API | 统一工具语义、参数和反馈 |
| Perception / motion | 专用几何计算、运动规划、执行 |
| Backend / controller | 机器人 SDK、仿真步进、低层控制 |

这套结构有两个重要边界：模型与可信执行程序之间的权限边界；高层 Agent 与底层实时反馈控制之间的时间尺度边界。两者都不能只靠 Prompt 保证。参考：[H1](https://github.com/HexaFuture/HexaShell/blob/main/README.md) [H2](https://github.com/HexaFuture/HexaShell/blob/main/hexashell/runtime/episode.py) [H4](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/kernel) [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F16](https://arxiv.org/html/2612.06021v1)。

<a id="agents-chapter-23"></a>
### 23. Episode、Session 与 Robot API

#### 一条具身 Episode 的开始与结束
任务开始时，Harness 接收自然语言目标、初始场景以及 Robot API 文档；初始化仿真或机器人 Session。模型随后可能先观察场景，再执行定位、测量和运动工具。每轮工具执行产生图像、文本或结构化结果。任务结束时，模型的 `finish` 请求只是停止信号，独立 Checker 才决定任务是否成功，最终生成 Episode Trace。

下面是教学伪代码，展示具身系统与第 6 章最小 Harness 的对应关系。接口为抽象，不可直接用于真机。
```python
def run_robot_episode(model, session, task, budget):
    history = session.initial_context(task)
    for turn in range(budget):
        reply = model.generate(history)
        history.append(reply)
        if reply.requests_finish:
            break
        observation = session.execute_validated(reply)
        history.append(observation)
        if session.must_stop():
            break
    return session.evaluate_and_record(history)
```

#### 任务协议
Episode 是一次完整任务，从 task、reset、初始图像开始，到成功、失败、超时、预算耗尽或停止请求结束。Session 管理环境连接、观测、动作、预算和 Checker。Task Card 记录目标、可见信息、相机和坐标约定、控制预算。模型调用 `finish` 只是停止请求；Checker 还需判定任务成功与否。

#### 高层回合与底层控制步
令第 $k$ 轮模型产生代码 $c_k$，其中某个调用指定控制目标 $g_k$；底层控制器按 $t$ 运行：

$$c_k\sim\pi_\theta(\cdot\mid h_k,\ell),\qquad
u_t=\kappa(x_t,g_k),\qquad x_{t+1}=f(x_t,u_t).$$

若 VLM 推理 0.6 s，一次移动 2 s，底层 100 Hz，则运动期间约有 200 个控制周期，而高层只产生一次请求。代码可包含多个运动目标；因此模型回合数、工具调用次数、控制步数与墙钟时间必须独立记录和限制。数字是教学示例。参考：[H2](https://github.com/HexaFuture/HexaShell/blob/main/hexashell/runtime/episode.py) [H3](https://github.com/HexaFuture/HexaShell/blob/main/hexashell/runtime/session.py) [F11](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/agent_loop)。

<a id="agents-chapter-24"></a>
### 24. CodeAct 与机器人代码运行时

#### 从 `robot.goto()` 到环境反馈，逐层追踪
假设 VLM 生成 `robot.goto(goal)`。这不是电机指令。首先 Episode 将代码交给 Python Worker；Worker 中的 `robot` 是 Proxy，只负责传递允许的请求；Host 校验目标、权限和运动约束后交给 Motion 与 Backend；底层控制器执行轨迹并返回实际状态。最后 Worker 将返回对象或异常呈现给 VLM，供它下一轮判断。

如果一轮代码中定义了 `goal`，后续轮次可以继续使用它；但物体已移动时，之前的测量可能不再有效。持久 Python 变量提供计算记忆，并不提供真实物体状态的自动更新。

| 外层模型工具 | 内层机器人工具 |
|---|---|
| `python`：执行一段受控代码 | `look`、`find`、`measure`、`goto` 等 |
| `finish`：请求结束 | 无需再执行机器人操作 |

表中的外层工具对应 HexaShell 的典型机制；各后端的签名及结束处理应以源码为准。[H2](https://github.com/HexaFuture/HexaShell/blob/main/hexashell/runtime/episode.py) [H4](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/kernel) [H6](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/robot)

#### 通用 Robot API
HexaShell 的核心 API 跨任务共享，实际签名、可用能力和返回类型由后端决定。以下为概念分组，非精确签名表。

| 类别 | 代表接口 | 语义 |
|---|---|---|
| Observe | `look`, `image`, `camera` | 读取图像和相机信息 |
| Locate | `find`, `measure` | 定位目标并估计几何 |
| Transform | `to_world`, `to_pixel` | 坐标变换、投影 |
| Motion | `goto`, `gripper`, `home`, `wait` | 运动和执行反馈 |
| State | `state`, `task`, `things` | 本体与任务信息 |

VLM 不需要预先存在 `pick_cup()`、`open_drawer()` 等每项任务专用接口，而可组合通用 API。表达空间变大，但仍受工具、控制器和模型能力限制；不能因此获得任意物理技能。

#### 一次真实执行链的抽象
外层 Tool 为 Python 代码执行与结束任务。Worker 中的 `robot` 对象是受控代理：调用先转为 RPC 请求，由 Host 校验，再执行后端。Persistent Session 保留变量；对话历史保留模型可见的反馈。变量存在不保证它代表最新环境状态。

```mermaid
flowchart LR
A[VLM code] --> B[Python worker]
B --> C[Robot proxy]
C --> D[Trusted host]
D --> E[Robot backend]
E --> F[Result]
F --> B
B --> A
```

教学伪代码（不连接真机）：

```python
image = robot.look()
obj = robot.measure("target")
if obj.valid:
    goal = [obj.x, obj.y, obj.z + 0.05]
    print(robot.goto(goal, dry_run=True))
else:
    print("measurement_failed")
```

该代码表达观察、测量、分支、几何计算及运动验证请求。真实 API 的 `measure` 参数和 `dry_run` 能力需查阅具体后端。单次 Python 调用可能产生多个副作用，需独立限制 CPU、时间、机器人调用与环境步数。系统级隔离保护软件资源，物理安全由 Host、控制器和硬件保护实现。参考：[H4](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/kernel) [H6](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/robot) [F3](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/libero/03_api.md) [F4](https://github.com/roboterax/Fast-RUA/blob/main/harness/src/rua_harness/kernel/sandbox.py) [F6](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/robotwin/03_api.md)。

<a id="agents-chapter-25"></a>
### 25. 视觉感知与 Spatial Grounding

第 24 章的代码可以请求机器人行动，但必须知道目标在哪里。接下来依次学习目标识别、三维定位以及可行运动的生成和执行。

#### 把“看见一个物体”和“知道怎么移动”分开
假设相机图像中出现红色积木。VLM 能理解任务中的“红色积木”，却不一定知道积木中心在基座坐标系中的精确数值。先将语义描述传给定位或分割工具，获得像素区域；再利用深度和相机内外参进行三维测量；最后模型根据工具返回的位置、尺寸和有效性决定是否请求运动。

| 工作 | 由谁完成？ |
|---|---|
| 确定目标是哪个物体 | VLM |
| 得到可见物体的 Mask | 定位 / 分割工具 |
| 计算三维位置和几何 | Geometry / Perception 模块 |
| 根据目标和反馈选择操作 | VLM |
| 生成并跟踪轨迹 | Motion / Controller |

三维测量工具输出的是估计量，并不是绝对真实状态。它应该注明坐标系、单位及有效性。测量失败时，Agent 的下一步应当是重新观察或停止，而不是编造坐标。

VLM 可以理解「红色积木」等语义，却不能保证直接从图像猜出精确米制坐标。Spatial Grounding 把语义目标关联到图像区域及可执行的三维位置。先根据目标描述定位或分割物体，再将 Mask、深度与相机模型输入几何计算。将语言理解与确定性的几何运算分离，可降低模型的计算负担。

```mermaid
flowchart LR
A[Object description] --> B[Segmentation]
C[RGB or RGB-D] --> B
B --> D[Mask]
D --> E[3D measurement]
F[Camera and depth] --> E
E --> G[Geometry for planning]
```

例如 SAM 3 等分割模型返回可见目标 Mask，而不是天然返回完整 6D Pose。对 Mask 内有效深度反投影成点云，再作过滤和拟合，可估计中心、尺寸、顶面、方向等。遮挡、反光、深度缺失、物体对称和标定误差会影响结果。若只有 RGB，需结合平面约束、多视角几何或深度估计；不能默认每个像素都具有可靠三维坐标。

工具返回应包含相机 ID、采集时刻、坐标系、单位、有效性及必要置信信息。失败时重新观察或改变测量条件，而不是让模型编造数值。参考：[H6](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/robot) [F3](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/libero/03_api.md) [F6](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/robotwin/03_api.md) [F16](https://arxiv.org/html/2612.06021v1)。

<a id="agents-chapter-26"></a>
### 26. 三维几何与 Perception Tools

#### 反投影公式为什么这样写？
像素坐标只说明从相机出发的一条视线，无法单独确定三维位置。内参将像素转为射线方向，深度给出沿光轴的位置，再通过外参将点变换到机器人基座。以下图把三个计算步骤分开。

```mermaid
flowchart LR
A[Pixel u,v] --> B[Normalized camera ray]
C[Optical-axis depth] --> D[3D camera point]
B --> D
D --> E[Extrinsic transform]
E --> F[Robot base point]
```

在常见针孔模型且已校正畸变时，沿光轴深度为 z，则相机坐标满足 x=(u-cx)z/fx、y=(v-cy)z/fy。使用下面的数值例子逐步理解即可；没有有效深度时不能直接代入该公式。

设像素为 $(u,v)$，深度 $z$ 沿相机光轴，内参 $K$，相机到基座外参为 $(R_{bc},t_{bc})$。无畸变的针孔模型给出：

$$K=\begin{bmatrix}f_x&0&c_x\\0&f_y&c_y\\0&0&1\end{bmatrix},$$
$$p_c=zK^{-1}[u,v,1]^\top,\qquad p_b=R_{bc}p_c+t_{bc}.$$

相反方向：将基座坐标变回相机系 $p_c=R_{bc}^\top(p_b-t_{bc})$，再用 $K$ 投影并除以光轴深度。图像与深度必须匹配，旋转与平移方向不能混淆，眼在手上的相机外参随机器人状态更新。

**可运行 Python。** 假设相机与基座方向相同，目标像素 (380,240)，深度 0.5 m，主点 (320,240)，焦距均为 600 pixel，平移 (0.2,0,0.1) m。

```python
u, v, z = 380, 240, 0.5
fx, fy, cx, cy = 600, 600, 320, 240
p_cam = ((u-cx)*z/fx, (v-cy)*z/fy, z)
t = (0.2, 0.0, 0.1)
p_base = tuple(round(a+b, 3) for a, b in zip(p_cam, t))
assert p_base == (0.25, 0.0, 0.6)
```

像素向右偏移 60 不等于机器人移动 60 mm。坐标变换本身可由可信程序实现；VLM 只需要理解坐标含义和任务目标。几何工具需报告失败或不确定性，不能仅返回看似合理的数字。参考：[H6](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/robot) [F3](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/libero/03_api.md) [F6](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/robotwin/03_api.md)。

<a id="agents-chapter-27"></a>
### 27. Motion Planning、IK 与底层控制

第 26 章输出目标点或位姿，而非关节指令。IK 将位姿映射到关节配置，运动规划处理路径及约束，控制器则按时间跟踪轨迹。

#### 为什么高层 Agent 不应该代替 Controller？
假设 VLM 请求把末端移动到一个目标位姿。这只是几何目标，不是每个关节的时间轨迹。IK 求解目标关节位置；Motion Planner 检查从起点到终点的路径；Trajectory Generator 生成随时间变化的参考；Controller 依据每个控制周期的传感器反馈执行。如果路径被阻挡，应该由控制与安全层停止，而不是等待 VLM 生成下一轮文本。

| 层次 | 输入 | 输出 |
|---|---|---|
| VLM | 任务、视觉与历史 | 高层目标或代码 |
| IK / Planner | 目标位姿与机器人状态 | 可行轨迹 |
| Controller | 轨迹参考、关节反馈 | 伺服控制输入 |
| Robot | 控制输入 | 状态与物理行为 |

这两个闭环的时间尺度不同。VLM 按任务步骤决策，Controller 按实时控制周期运行。

#### 从目标位姿到轨迹
设关节配置 $q$，末端位姿 $T=F(q)\in SE(3)$。FK 根据关节位置计算末端；IK 寻找满足 $F(q_d)\approx T_d$ 的关节配置。IK 成功只说明目标可能可达，不证明从当前状态到目标的路径安全。规划还需检查关节限位、避碰、路径和时间约束；轨迹生成提供随时间变化的参考。

```mermaid
flowchart LR
A[Pose goal] --> B[Validate]
B --> C[IK and planner]
C --> D[Trajectory]
D --> E[Controller]
E --> F[Robot]
F --> E
```

**可运行 Python。** 单关节平面连杆（长度 1 m）说明 FK 与 IK，不是实际控制器。

```python
from math import sin, cos, atan2, pi
q, L = pi/2, 1.0
x, y = L*cos(q), L*sin(q)
assert (round(x,3), round(y,3)) == (0.0,1.0)
q_goal = atan2(0.0, 1.0)  # reachable target (1,0)
assert q_goal == 0.0
```

目标 (2,0) 不可达，即使 (1,0) 可达，转动途中也可能有障碍。控制器可以采用位置、速度、力矩或其他闭环控制；例如一种典型关节 PD 加重力补偿为：

$$\tau=K_p(q_d-q)+K_d(\dot q_d-\dot q)+g(q).$$

此式只是控制层级教学示意，不代表 HexaShell 或 Fast-RUA 的所有后端都使用该控制律。API 应明确坐标、TCP、单位、姿态、路径、容差及反馈；`dry_run` 的检查范围需核对具体实现。多臂共享工作空间，独立 arm 参数不意味着自动支持同步或避免臂间碰撞。参考：[H7](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/motion) [H10](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/benches/robotwin) [F3](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/libero/03_api.md) [F5](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/motion) [F6](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/robotwin/03_api.md)。

<a id="agents-chapter-28"></a>
### 28. Robot Adapter 与跨本体迁移

#### 一套上层 API，多个底层实现
同样的 `goto` 接口可分别连接单臂、双臂和其他具有不同运动能力的本体。上层模型输出目标位姿，Adapter 将其转换为具体控制系统支持的目标，再返回统一的结果。注意 API 能够复用不等于控制能力完全相同；双臂同步、工作空间和可达性可能需要新的工具或约束。

```mermaid
flowchart TD
A[Universal robot API] --> B[Single-arm adapter]
A --> C[Dual-arm adapter]
A --> D[Simulation adapter]
B --> E[Single-arm controller]
C --> F[Dual-arm controller]
D --> G[Simulator]
```

同一高层 `goto` 请求在不同机器人上可由不同 IK、轨迹规划与 SDK 实现。Adapter 将任务、单位、坐标、观测、运动和错误契约映射到 Backend。HexaShell 的适配指南覆盖 Harness 主动驱动仿真、评测器驱动环境与机器人服务接入等模式。依赖版本可用独立环境或进程隔离。

| 接入模块 | 需要实现的责任 |
|---|---|
| Protocol | Task、坐标、预算、观测与结果 |
| Sim / control | Reset、step、传感、动作映射 |
| Server | 受控环境服务，隔离依赖 |
| Host / proxy | 授权、校验、工具暴露和序列化 |
| Session | 生命周期、记录和成功判定 |

**可运行 Python。** 两个 Mock Backend 返回统一米制坐标，演示适配契约。

```python
class SimAdapter:
    def get_state(self):
        return {"x_m": 0.3}
class DeviceAdapter:
    def get_state(self):
        x_mm = 300  # mock SDK value, not real hardware
        return {"x_m": x_mm/1000}
for backend in (SimAdapter(), DeviceAdapter()):
    assert backend.get_state()["x_m"] == 0.3
```

可复用的是循环、消息、代码执行协议、通用几何及部分工具语义；需要适配的是相机标定、工作空间、TCP、关节限位、动力学、控制器和任务判定。统一函数名称不等于统一行为。参考：[H3](https://github.com/HexaFuture/HexaShell/blob/main/hexashell/runtime/session.py) [H9](https://github.com/HexaFuture/HexaShell/blob/main/docs/adding_benchmarks_and_robots_zh.md) [H10](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/benches/robotwin) [H11](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/real) [F7](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/benches) [F15](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/real/franka)。

<a id="agents-chapter-29"></a>
### 29. 具身 Context Engineering 与 Skill Learning

#### Skill Learning 并不一定是在训练神经网络
例如，多次仿真任务显示，Agent 在使用旧的物体测量值时容易失败。分析日志后，可以增加一条文字 Skill：“环境变化后，在下一次关键动作之前重新测量目标；仅在结果有效时继续。”再用独立任务验证这条知识是否提高成功率。模型仍使用已有参数，只是下一次推理多了一条可复用指导。

相比之下，若将成功与恢复轨迹制成 SFT 数据，再反向传播更新 VLM 参数，就属于 Model Post-training。两种方式都可能改善任务成功率，但修改的系统对象不同。文字 Skill 不是已训练的连续动作 Policy。

#### 具身上下文
HexaShell 将系统 Prompt 按 Rules、World、API、Seeing、Acting、Checking 等信息组织；Fast-RUA 的环境 Prompt 也包含相应规则。World 解释本体、相机与坐标；API 明确调用契约；Seeing 解释感知限制；Acting 解释运动与异常；Checking 定义停止和成功判定。Task Card 与当前图像、最近反馈及必要历史共同构成模型输入。

例如工具说明不应只有“goto moves robot”，还应明确目标为基座坐标系、单位米，返回实际位姿和异常原因。Prompt 不能代替 Host 校验。历史图片要按预算管理，旧几何测量应记录时间并在关键动作前验证。

#### 从经验生成文字 Skill
HexaShell 的可选 Skills 为模型提供任务指导；可从成功与失败 Trace 中总结有效操作顺序、参数、常见错误和恢复条件，再在独立任务中验证。文字 Skill 改变模型输入，而不是改变模型权重。下图为通用经验提炼流程。

```mermaid
flowchart LR
A[Episode traces] --> B[Analyze outcomes]
B --> C[Draft text skill]
C --> D[Validate and refine]
D --> E[Skill library]
E --> F[Agent context]
```

语言 Skill、程序 Skill 与学习策略需分别理解：语言指导模型如何调用工具；程序直接执行受控过程；学习策略输出低层动作。它们都可封装为统一接口，但后两者的通用集成是教学扩展，并非两个项目默认实现全部类型。评估应遵守 Benchmark 的 Skill 使用规则，避免泄漏测试任务答案。参考：[H5](https://github.com/HexaFuture/HexaShell/tree/main/prompts/libero) [H8](https://github.com/HexaFuture/HexaShell/tree/main/skills) [F2](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/libero/01_rules.md) [F14](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot.md)。

<a id="agents-chapter-30"></a>
### 30. 执行反馈、物理安全与错误恢复

#### 反馈为什么是闭环中不可缺少的一环？
如果一条移动工具只返回 `success`，VLM 无法区分目标到达、命令被接收、运动被阻挡或已经完成任务。合理反馈应把“请求被接受”“实际运动完成”“物体目标满足”分别表达。比如目标位置为 0.35 m，实际停在 0.30 m 且报告 blocked，VLM 只能知道动作未完成；安全层必须先停止并确认允许恢复，然后才考虑重新观察或重新规划。

安全恢复是系统能力，而不是单靠模型生成更加聪明的代码就能获得。执行端应保证任何非法目标都无法越过权限、限位、碰撞或紧急停止约束。

动作到达目标不等于任务完成。运动结果应报告实际到达位姿、状态、失败原因和控制步数；任务 Checker 独立确认物体是否达到目标。在仿真中 Checker 可以使用基准允许的隐藏状态，但不得把隐藏状态当作模型特权输入。

| 反馈（概念） | 合理处理 |
|---|---|
| NotFound | 重新观察，改变感知条件 |
| NotExecuted | 检查输入，重新规划 |
| Blocked | 停止动作，检查接触和环境 |
| Holding=False | 核查抓取，必要时重新规划 |
| Timeout / safety fault | 停止、检查实际状态，必要时人工介入 |

Fast-RUA API 文档描述 Move、Grip、Thing 等结果对象，具体返回取决于后端。教学反馈示例如下：

```json
{"ok":false,"reason":"blocked",
 "target":[0.35,0.0,0.2],"actual":[0.30,0.0,0.2],
 "steps":25}
```

目标与实际位置相差 0.05 m。不要盲目重复或增大力；可信安全层需要判断恢复是否允许。工作空间、速度、加速度、关节限位、碰撞约束和紧急停止均应独立于 VLM 的下一轮推理。错误恢复遵循：停止危险动作 → 获取可信状态 → 分类原因 → 在授权及预算内恢复 → 独立验证。参考：[H2](https://github.com/HexaFuture/HexaShell/blob/main/hexashell/runtime/episode.py) [H7](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/motion) [H11](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/real) [F3](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/libero/03_api.md) [F6](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/robotwin/03_api.md) [F14](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot.md)。

<a id="agents-chapter-31"></a>
### 31. 仿真 Benchmark、Task Checker 与评估

#### Benchmark、Trace 和 Checker 各是什么？
以一次仿真任务为例，Simulator 负责物理环境与相机；Benchmark 规定需要完成哪些任务、允许使用哪些观察以及如何判定成功；Agent Harness 执行模型输出；Checker 在任务结束后独立计算结果；Trace 则记录整个过程。后续的 SFT 和 RL 都会利用这些信息，但训练时不能将 Checker 的隐藏信息混入模型决策输入。

```mermaid
flowchart LR
A[Task and seed] --> B[Reset simulator]
B --> C[Run agent episode]
C --> D[Independent checker]
C --> E[Trace]
D --> F[Success and reward]
E --> G[Debugging and training]
F --> G
```

仿真器提供动力学、传感和控制；Benchmark 还定义任务集、初始状态、允许观测、预算、成功标准和统计协议。LIBERO 常用于单臂任务，RoboTwin 包含双臂任务，RoboDojo、RoboCasa 等提供其他操作场景。不同协议、模型、工具或 Skill 设置的数字不能直接排名。

#### 轨迹日志与失败定位
保存任务和 seed、模型与代码版本、Prompt/Skills、调用、返回结果、关键图像、本体状态、控制步数、模型回合、各模块耗时及终止原因。示意日志：

| Turn | 决策 | 反馈 | 耗时 (s) |
|---:|---|---|---:|
| 0 | observe | target not found | 0.7 |
| 1 | observe again | valid geometry | 0.8 |
| 2 | request motion | reached target | 2.5 |
| 3 | finish | checker false | 0.3 |

总耗时 4.3 s；Agent 已恢复感知失败、运动到达目标，但任务失败，需核查目标条件与物体状态。成功率用第 11 章的独立 Checker 计算，同时报告任务覆盖、预算、失败类型及不确定性。

#### HexaShell 的源码阅读路径
从 `hexashell/runtime/episode.py` [H2](https://github.com/HexaFuture/HexaShell/blob/main/hexashell/runtime/episode.py) 和 `runtime/session.py` [H3](https://github.com/HexaFuture/HexaShell/blob/main/hexashell/runtime/session.py) 看循环、会话及结束；沿 `kernel/` [H4](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/kernel) 到 `robot/` [H6](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/robot) 与 `motion/` [H7](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/motion)；再读 `benches/robotwin` [H10](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/benches/robotwin)、`real/` [H11](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/real)、Prompt [H5](https://github.com/HexaFuture/HexaShell/tree/main/prompts/libero) 与 Skills [H8](https://github.com/HexaFuture/HexaShell/tree/main/skills)。这是模块阅读顺序，非所有后端的逐函数调用栈。接入新环境时阅读 [H9](https://github.com/HexaFuture/HexaShell/blob/main/docs/adding_benchmarks_and_robots_zh.md)。Fast-RUA 对应训练侧循环与仿真适配参见 [F7](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/benches) [F11](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/agent_loop)。

**阶段验收。** 能追踪一次感知/运动调用、区分模型决策频率和控制频率、说明坐标及安全边界、独立分析失败 Episode，并保证 Checker 隐藏信息不泄漏。只有 Harness 验证通过，才能可靠地构建训练数据。

<a id="agents-references"></a>
## 参考源码与资料

<a id="agents-references-hexashell"></a>

### 具身系统：HexaShell

- [H1](https://github.com/HexaFuture/HexaShell/blob/main/README.md) HexaShell：项目总览.
- [H2](https://github.com/HexaFuture/HexaShell/blob/main/hexashell/runtime/episode.py) HexaShell：Episode.
- [H3](https://github.com/HexaFuture/HexaShell/blob/main/hexashell/runtime/session.py) HexaShell：Session.
- [H4](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/kernel) HexaShell：Kernel / Sandbox.
- [H5](https://github.com/HexaFuture/HexaShell/tree/main/prompts/libero) HexaShell：LIBERO Prompt.
- [H6](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/robot) HexaShell：Robot API.
- [H7](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/motion) HexaShell：Motion.
- [H8](https://github.com/HexaFuture/HexaShell/tree/main/skills) HexaShell：Skills.
- [H9](https://github.com/HexaFuture/HexaShell/blob/main/docs/adding_benchmarks_and_robots_zh.md) HexaShell：适配指南.
- [H10](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/benches/robotwin) HexaShell：RoboTwin.
- [H11](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/real) HexaShell：真机后端.

<a id="agents-references-fast-rua"></a>

### 具身训练与部署：Fast-RUA

- [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) Fast-RUA：项目总览.
- [F2](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/libero/01_rules.md) Fast-RUA：LIBERO 规则.
- [F3](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/libero/03_api.md) Fast-RUA：LIBERO API.
- [F4](https://github.com/roboterax/Fast-RUA/blob/main/harness/src/rua_harness/kernel/sandbox.py) Fast-RUA：Sandbox.
- [F5](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/motion) Fast-RUA：Motion.
- [F6](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/robotwin/03_api.md) Fast-RUA：RoboTwin API.
- [F7](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/benches) Fast-RUA：仿真适配.
- [F11](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/agent_loop) Fast-RUA：Agent Loop.
- [F14](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot.md) Fast-RUA：FR3 部署.
- [F15](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/real/franka) Fast-RUA：FR3 适配.
- [F16](https://arxiv.org/html/2612.06021v1) Fast-RUA：论文.
