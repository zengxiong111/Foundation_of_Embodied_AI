---
subtitle: "From general agents to trainable robot-use agents"
date: "2026-12-11"
---

# Embodied AI Agents, Part III: Embodied Agent Engineering

**From general agents to trainable robot-use agents**

**2026-12-11 · Fifth edition, modular revision**

[Course repository](https://github.com/zengxiong111/Foundation_of_Embodied_AI) · [中文](Embodied_AI_Agents_Part_03_ZH.md) · [PDF](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_Part_03_EN.pdf) · [Original notes](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_EN.pdf)

Original authors: Xiong Zeng and contributors · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Adapted from the fifth edition (2026-12-10), retaining chapter numbers and adding brief conceptual bridges.

[Embodied Agents course map](https://github.com/zengxiong111/Foundation_of_Embodied_AI/blob/main/syllabus/COURSE_MAP_EN.md#embodied-agents) · [Previous lecture 21](Embodied_AI_Agents_Part_02_EN.md) · [Next lecture 23](Embodied_AI_Agents_Part_04_EN.md)

## Contents

- [Part III. Embodied Agent Engineering](#agents-part-iii)
  - [21. From general agents to embodied agents](#agents-chapter-21)
  - [22. A unified embodied agent harness](#agents-chapter-22)
  - [23. Episodes, sessions and robot APIs](#agents-chapter-23)
  - [24. CodeAct and the robot code runtime](#agents-chapter-24)
  - [25. Visual perception and spatial grounding](#agents-chapter-25)
  - [26. 3D geometry and perception tools](#agents-chapter-26)
  - [27. Motion planning, IK and low-level control](#agents-chapter-27)
  - [28. Robot adapters and cross-embodiment transfer](#agents-chapter-28)
  - [29. Embodied context engineering and skill learning](#agents-chapter-29)
  - [30. Execution feedback, physical safety and recovery](#agents-chapter-30)
  - [31. Simulation benchmarks, task checkers and evaluation](#agents-chapter-31)
- [Source references and further reading](#agents-references)
  - [Embodied systems: HexaShell](#agents-references-hexashell)
  - [Embodied training and deployment: Fast-RUA](#agents-references-fast-rua)

| Item | Details |
|---|---|
| Topic | Embodied Agent Engineering |
| Lecture | 22 |
| Chapters | 21–31 |
| Revision date | 2026-12-11 |
| License | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · Xiong Zeng and contributors |

<a id="agents-part-iii"></a>
## Part III. Embodied Agent Engineering

<a id="agents-chapter-21"></a>
### 21. From general agents to embodied agents

Parts I and II established general mechanisms for agent execution and training. This part retains them while replacing the digital environment with a robot and introducing vision, proprioception, motion control and physical safety.

#### Replace the agent modules you already know with robot counterparts
A general agent's `read_file()` reads a digital environment; an embodied agent's `robot.look()` reads a physical environment. The former's `run_python()` can compute a result; the latter's `robot.goto()` can request robot movement. Both are organized by the same loop: model decision from current observation, harness execution, and environmental feedback. Robot actions, however, have physical consequences, and observations contain uncertainty and delay.

The VLM determines what to do next, geometry tools compute where objects are, and motion planning and control determine how to reach the goal. The VLM need not reason on every servo cycle or guess every metric coordinate directly from an image.

Model, tool, runtime and verification mechanisms remain unchanged, but the environment becomes a physical world subject to dynamics, contact and sensing constraints. A VLM generates code or tool calls from images and feedback. A robot controller turns semantic goals into executable control rather than asking the model to generate every servo command.

| Component | General agent | Embodied agent |
|---|---|---|
| Policy | LLM | VLM |
| Observation | Text, files, feedback | Images, depth, robot state |
| Action | Function calls, code | Perception, motion, skill calls |
| Environment | Digital services | Simulator or physical world |
| Checker | Answer or file validation | Physical goal conditions |

#### Relation to VLA
Conventional VLAs often predict continuous/discrete actions or action chunks. A robot-use agent predicts executable programs that a harness translates into trajectories and continuous control. To move the end effector 0.02 m along x, a direct-action policy might output `[0.02,0,0,...]`, whereas a code agent requests `move_relative(dx=0.02)`. Both need low-level control; a code agent can wrap a pretrained VLA/RL policy as a tool and manage high-level selection, monitoring and switching. The paradigms are not mutually exclusive. References: [H1](https://github.com/HexaFuture/HexaShell/blob/main/README.md) [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F16](https://arxiv.org/html/2612.06021v1).

<a id="agents-chapter-22"></a>
### 22. A unified embodied agent harness

#### What motivates HexaShell's design?
If every robot task needs a dedicated function such as `pick_cup()`, `move_block()` or `open_drawer()`, a new task may require another handcrafted skill. HexaShell instead exposes shared capabilities such as observation, localization, measurement, movement and gripper operation, which the VLM composes during execution. It is both a code agent and a hierarchical robotics system.

| Component | General-agent counterpart |
|---|---|
| VLM | Decision model |
| Episode / runtime | Agent loop and context manager |
| Python worker / proxy | Tool executor and controlled code execution |
| Robot API | Tool registry and available functions |
| Perception / motion | Trusted tool implementations |
| Backend / adapter | Interface to the external environment |
| Checker | Independent task evaluation |

When changing robots, preserve the upper layers where possible and adapt embodiment-specific interfaces and task semantics. This is the value of a unified harness, not a claim that any robot can perform arbitrary tasks without integration work.

HexaShell exemplifies embodied code agents. Its central idea is to expose perception, geometry and motion through composable robot APIs and connect different robots or benchmarks at runtime. Fast-RUA introduces systematic post-training over this kind of 3D harness. The following is a unified teaching abstraction, not a claim that both repositories have identical internals.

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

| Layer | Primary responsibility |
|---|---|
| Decision | Task understanding, spatial reasoning, code generation |
| Runtime | Parsing, execution, session, context and logging |
| Robot API | Shared tool semantics, arguments and feedback |
| Perception / motion | Specialized geometry, planning and execution |
| Backend / controller | Robot SDK, simulation stepping, low-level control |

Two boundaries matter: the permission boundary between the model and trusted execution, and the timescale boundary between high-level decisions and real-time low-level feedback control. Prompts alone cannot guarantee either. References: [H1](https://github.com/HexaFuture/HexaShell/blob/main/README.md) [H2](https://github.com/HexaFuture/HexaShell/blob/main/hexashell/runtime/episode.py) [H4](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/kernel) [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F16](https://arxiv.org/html/2612.06021v1).

<a id="agents-chapter-23"></a>
### 23. Episodes, sessions and robot APIs

#### The beginning and end of an embodied episode
At the start, the harness receives a natural-language goal, initial scene and Robot API documentation, and initializes a simulation or robot session. The model may inspect the scene, then call localization, measurement and motion tools. Each turn produces images, text or structured feedback. A model's `finish` request is only a stop signal; an independent checker decides whether the goal was achieved, after which an episode trace is produced.

The following teaching pseudocode maps the embodied system to the minimal harness in Chapter 6. Interfaces are abstract and must not be used directly on hardware.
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

#### Task protocol
An episode starts with task, reset and initial images; it ends in success, failure, timeout, budget exhaustion or a stop request. A session manages environment connections, observations, actions, budgets and checker. A task card records goals, visible information, cameras, coordinate conventions and control budgets. Model invocation of `finish` requests termination only; the checker still determines success.

#### High-level turns and low-level control steps
At turn $k$, the model generates code $c_k$. One call in that code specifies control goal $g_k$; the low-level controller runs at index $t$:

$$c_k\sim\pi_\theta(\cdot\mid h_k,\ell),\qquad
u_t=\kappa(x_t,g_k),\qquad x_{t+1}=f(x_t,u_t).$$

If VLM inference takes 0.6 s, motion takes 2 s and control runs at 100 Hz, motion involves about 200 control cycles but only one high-level request. Code may contain multiple motion goals, so model turns, tool calls, control steps and wall-clock time require independent recording and limits. The numbers are illustrative. References: [H2](https://github.com/HexaFuture/HexaShell/blob/main/hexashell/runtime/episode.py) [H3](https://github.com/HexaFuture/HexaShell/blob/main/hexashell/runtime/session.py) [F11](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/agent_loop).

<a id="agents-chapter-24"></a>
### 24. CodeAct and the robot code runtime

#### Trace `robot.goto()` layer by layer to environmental feedback
Suppose a VLM generates `robot.goto(goal)`. This is not a motor command. The episode first sends the code to a Python worker. The worker's `robot` is a proxy that forwards permitted requests. The host validates the target, permissions and motion constraints, then delegates to motion and backend modules. A controller executes the trajectory and returns the actual state. The worker finally presents the result or exception to the VLM for its next decision.

If one code cell defines `goal`, later cells can reuse it; however, an earlier measurement may be invalid after an object moves. Persistent Python variables provide computational memory, not automatic updates of physical object state.

| Outer model tool | Inner robot tools |
|---|---|
| `python`: execute controlled code | `look`, `find`, `measure`, `goto`, etc. |
| `finish`: request termination | No further robot operation required |

The outer tools illustrate HexaShell's typical mechanism; exact signatures and termination behavior depend on source implementation. [H2](https://github.com/HexaFuture/HexaShell/blob/main/hexashell/runtime/episode.py) [H4](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/kernel) [H6](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/robot)

#### Universal robot APIs
HexaShell's core APIs are shared across tasks. Exact signatures, supported capabilities and return types depend on the backend. The following is a conceptual grouping, not an exact API signature table.

| Category | Representative APIs | Semantics |
|---|---|---|
| Observe | `look`, `image`, `camera` | Read images and camera information |
| Locate | `find`, `measure` | Locate objects and estimate geometry |
| Transform | `to_world`, `to_pixel` | Coordinate transforms and projection |
| Motion | `goto`, `gripper`, `home`, `wait` | Motion and execution feedback |
| State | `state`, `task`, `things` | Robot and task information |

The VLM need not have one task-specific API such as `pick_cup()` or `open_drawer()` for every task; it can compose general APIs. This expands expressivity but remains limited by tools, controllers and model capability. It does not confer arbitrary physical skills.

#### Abstracting an execution chain
Outer tools execute Python code and request completion. The worker's `robot` object is a controlled proxy: calls become RPC requests validated by a host before reaching a backend. A persistent session retains variables; conversation history retains model-visible feedback. A persistent variable may still represent stale environment state.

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

Teaching pseudocode (no real robot connection):

```python
image = robot.look()
obj = robot.measure("target")
if obj.valid:
    goal = [obj.x, obj.y, obj.z + 0.05]
    print(robot.goto(goal, dry_run=True))
else:
    print("measurement_failed")
```

This code expresses observation, measurement, branching, geometry calculation and a motion-validation request. Consult backend documentation for actual `measure` arguments and `dry_run` support. A Python call may cause several side effects; independently bound CPU, time, robot calls and environment steps. System-level isolation protects software resources; the host, controller and hardware protection enforce physical safety. References: [H4](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/kernel) [H6](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/robot) [F3](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/libero/03_api.md) [F4](https://github.com/roboterax/Fast-RUA/blob/main/harness/src/rua_harness/kernel/sandbox.py) [F6](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/robotwin/03_api.md).

<a id="agents-chapter-25"></a>
### 25. Visual perception and spatial grounding

The code in Chapter 24 can request robot actions, but it needs spatial information. The next chapters cover target identification, 3D localization, and feasible motion generation and execution.

#### Separate seeing an object from knowing how to move
Suppose a camera image contains a red block. The VLM can understand the phrase “red block” in the task, but may not know its exact center in the robot base frame. First pass the semantic description to localization or segmentation to obtain an image region. Then use depth and camera calibration for 3D measurement. Finally the model uses the returned position, dimensions and validity to decide whether to request motion.

| Operation | Who performs it? |
|---|---|
| Identify the relevant object | VLM |
| Obtain a visible object mask | Localization / segmentation tool |
| Compute 3D location and geometry | Geometry / perception module |
| Select operation from goal and feedback | VLM |
| Generate and track trajectory | Motion / controller |

A measurement tool returns an estimate, not absolute ground truth. It should report the coordinate frame, units and validity. When measurement fails, the next action should be to observe again or stop, not invent coordinates.

A VLM can understand semantic references such as “the red block” but cannot reliably guess precise metric coordinates directly from images. Spatial grounding associates semantic targets with image regions and actionable 3D locations. Locate or segment the target using its description, then combine masks, depth and camera models in geometric computation. Separating semantic understanding from deterministic geometry reduces the model's computational burden.

```mermaid
flowchart LR
A[Object description] --> B[Segmentation]
C[RGB or RGB-D] --> B
B --> D[Mask]
D --> E[3D measurement]
F[Camera and depth] --> E
E --> G[Geometry for planning]
```

Segmentation models such as SAM 3 return masks of visible targets, not inherently full 6D poses. Back-project valid depths inside masks into point clouds, then filter and fit them to estimate centers, dimensions, top surfaces or directions. Occlusion, reflections, missing depth, object symmetry and calibration error affect estimates. With RGB alone, use plane constraints, multi-view geometry or depth estimation; reliable metric depth is not guaranteed for every pixel.

Tool results should include camera ID, capture time, coordinate frame, units, validity and relevant confidence. On failure, reobserve or change measurement conditions rather than inventing coordinates. References: [H6](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/robot) [F3](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/libero/03_api.md) [F6](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/robotwin/03_api.md) [F16](https://arxiv.org/html/2612.06021v1).

<a id="agents-chapter-26"></a>
### 26. 3D geometry and perception tools

#### Why does the back-projection formula have this form?
A pixel only specifies a viewing ray from a camera; it does not uniquely determine a 3D location. Intrinsics convert the pixel into a ray direction, depth fixes the location along the optical axis, and extrinsics transform the point to the robot base. The diagram separates these three computations.

```mermaid
flowchart LR
A[Pixel u,v] --> B[Normalized camera ray]
C[Optical-axis depth] --> D[3D camera point]
B --> D
D --> E[Extrinsic transform]
E --> F[Robot base point]
```

For a common distortion-corrected pinhole model with optical-axis depth z, camera coordinates satisfy x=(u-cx)z/fx and y=(v-cy)z/fy. Follow the numerical example below step by step; the formula cannot be applied directly without valid depth.

Let $(u,v)$ be a pixel, $z$ depth along the optical axis, $K$ camera intrinsics, and $(R_{bc},t_{bc})$ the camera-to-base extrinsics. An undistorted pinhole model gives

$$K=\begin{bmatrix}f_x&0&c_x\\0&f_y&c_y\\0&0&1\end{bmatrix},$$
$$p_c=zK^{-1}[u,v,1]^\top,\qquad p_b=R_{bc}p_c+t_{bc}.$$

Conversely, transform base coordinates back to camera coordinates using $p_c=R_{bc}^\top(p_b-t_{bc})$, project with $K$, then divide by optical-axis depth. Align images and depth; do not confuse transformation direction. Eye-in-hand extrinsics change with robot state.

**Runnable Python.** Assume camera and base axes align, target pixel (380,240), depth 0.5 m, principal point (320,240), focal lengths 600 pixels, and translation (0.2,0,0.1) m.

```python
u, v, z = 380, 240, 0.5
fx, fy, cx, cy = 600, 600, 320, 240
p_cam = ((u-cx)*z/fx, (v-cy)*z/fy, z)
t = (0.2, 0.0, 0.1)
p_base = tuple(round(a+b, 3) for a, b in zip(p_cam, t))
assert p_base == (0.25, 0.0, 0.6)
```

A 60-pixel offset does not imply 60 mm of robot motion. Coordinate transforms can be implemented in trusted code; the VLM needs to understand coordinate semantics and task goals. Geometry tools must report failures or uncertainty rather than merely plausible-looking numbers. References: [H6](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/robot) [F3](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/libero/03_api.md) [F6](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/robotwin/03_api.md).

<a id="agents-chapter-27"></a>
### 27. Motion planning, IK and low-level control

Chapter 26 produces a target point or pose, not joint-level commands. IK maps poses to joint configurations, motion planning handles paths and constraints, and the controller tracks a trajectory over time.

#### Why should the high-level agent not replace the controller?
Suppose a VLM requests an end-effector target pose. This is a geometric goal, not a time-indexed joint trajectory. IK solves for target joint configurations; a motion planner checks a path from start to goal; a trajectory generator produces time-varying references; and a controller executes them using sensor feedback at each control cycle. If a path is blocked, control and safety layers must stop it rather than wait for the VLM's next text response.

| Layer | Input | Output |
|---|---|---|
| VLM | Task, vision and history | High-level goal or code |
| IK / planner | Target pose and robot state | Feasible trajectory |
| Controller | Trajectory reference, joint feedback | Servo control input |
| Robot | Control input | State and physical behavior |

The two loops operate at different time scales. The VLM decides by task step; the controller runs at real-time control cycles.

#### From target pose to trajectory
Let $q$ be joint configuration and $T=F(q)\in SE(3)$ the end-effector pose. Forward kinematics computes end-effector pose from joints; inverse kinematics seeks $q_d$ such that $F(q_d)\approx T_d$. IK success indicates potential reachability, not a safe path from the current state. Planning must check joint limits, collision, path and time constraints; trajectory generation provides time-varying references.

```mermaid
flowchart LR
A[Pose goal] --> B[Validate]
B --> C[IK and planner]
C --> D[Trajectory]
D --> E[Controller]
E --> F[Robot]
F --> E
```

**Runnable Python.** A one-joint planar link of length 1 m illustrates FK and IK, not a real controller.

```python
from math import sin, cos, atan2, pi
q, L = pi/2, 1.0
x, y = L*cos(q), L*sin(q)
assert (round(x,3), round(y,3)) == (0.0,1.0)
q_goal = atan2(0.0, 1.0)  # reachable target (1,0)
assert q_goal == 0.0
```

Target (2,0) is unreachable; even the reachable target (1,0) may require avoiding obstacles. Controllers can use position, velocity, torque or other feedback modes. A typical joint PD controller with gravity compensation is

$$\tau=K_p(q_d-q)+K_d(\dot q_d-\dot q)+g(q).$$

This formula illustrates control hierarchy; it does not describe every HexaShell or Fast-RUA backend. APIs must define frames, TCP, units, orientations, paths, tolerances and feedback. Verify each implementation's `dry_run` coverage. Multiple arms share workspace; an arm identifier does not automatically provide synchronized motion or inter-arm collision avoidance. References: [H7](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/motion) [H10](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/benches/robotwin) [F3](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/libero/03_api.md) [F5](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/motion) [F6](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/robotwin/03_api.md).

<a id="agents-chapter-28"></a>
### 28. Robot adapters and cross-embodiment transfer

#### One upper-layer API, multiple lower-layer implementations
The same `goto` interface can connect single-arm, dual-arm and other embodiments with different capabilities. The upper-level model generates a target pose; an adapter converts it to a target supported by the particular control system and returns a common result. API reuse does not imply identical control capabilities; coordinated dual-arm motion, workspace and reachability may require additional tools or constraints.

```mermaid
flowchart TD
A[Universal robot API] --> B[Single-arm adapter]
A --> C[Dual-arm adapter]
A --> D[Simulation adapter]
B --> E[Single-arm controller]
C --> F[Dual-arm controller]
D --> G[Simulator]
```

The same high-level `goto` request can use different IK, trajectory planners and SDKs on different robots. An adapter maps task, units, frames, observations, motion and error contracts to a backend. HexaShell's adapter guide covers harness-driven simulation, benchmark-driven environments and robot-service integration. Separate environments or processes can isolate dependency versions.

| Integration module | Responsibility |
|---|---|
| Protocol | Task, frames, budgets, observations and results |
| Sim / control | Reset, step, sensing, action mapping |
| Server | Controlled environment service and dependency isolation |
| Host / proxy | Authorization, validation, tool exposure and serialization |
| Session | Lifecycle, logging and success verification |

**Runnable Python.** Two mock backends return consistent metric coordinates, illustrating the adapter contract.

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

Reusable components include loops, messages, code execution protocols, general geometry and some tool semantics. Calibration, workspace, TCP, joint limits, dynamics, controllers and success verification require adaptation. Identical function names do not ensure identical behavior. References: [H3](https://github.com/HexaFuture/HexaShell/blob/main/hexashell/runtime/session.py) [H9](https://github.com/HexaFuture/HexaShell/blob/main/docs/adding_benchmarks_and_robots_zh.md) [H10](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/benches/robotwin) [H11](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/real) [F7](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/benches) [F15](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/real/franka).

<a id="agents-chapter-29"></a>
### 29. Embodied context engineering and skill learning

#### Skill learning need not train a neural network
Suppose simulation episodes show that agents often fail when using outdated object measurements. After analyzing logs, a textual skill might say: “After the environment changes, remeasure the target before the next critical action; continue only if the result is valid.” Independent tasks then test whether this knowledge increases success. The model's parameters remain unchanged; its next inference simply receives reusable guidance.

By contrast, converting successful and recovery trajectories into SFT data and updating VLM parameters by backpropagation is model post-training. Both may improve success rates, but they modify different parts of the system. A textual skill is not a learned continuous-action policy.

#### Embodied context
HexaShell organizes system prompts around information such as Rules, World, API, Seeing, Acting and Checking; Fast-RUA environment prompts also specify corresponding rules. World explains embodiment, cameras and frames; API defines call contracts; Seeing explains perception limits; Acting describes motion and errors; Checking defines termination and success. Task cards, current images, recent feedback and necessary history form the model input.

A tool description should not merely say “goto moves robot”; it should specify base-frame targets in meters, actual-pose feedback and error reasons. Prompts do not replace host validation. Manage historical images within budgets, timestamp old geometric estimates and revalidate before critical actions.

#### Deriving textual skills from experience
Optional HexaShell skills guide tasks. Successful and failed traces can be analyzed to summarize effective sequences, parameters, common errors and recovery conditions, then validated on independent tasks. A textual skill changes model inputs rather than model weights. The diagram is a generic experience-refinement procedure.

```mermaid
flowchart LR
A[Episode traces] --> B[Analyze outcomes]
B --> C[Draft text skill]
C --> D[Validate and refine]
D --> E[Skill library]
E --> F[Agent context]
```

Distinguish language skills, program skills and learned policies: language guides model tool use; programs directly execute controlled procedures; learned policies generate low-level actions. They can share interface contracts, but the general integration of the latter two is an instructional extension, not a claim that both projects implement all types by default. Respect benchmark skill-use rules and avoid leaking test solutions. References: [H5](https://github.com/HexaFuture/HexaShell/tree/main/prompts/libero) [H8](https://github.com/HexaFuture/HexaShell/tree/main/skills) [F2](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/libero/01_rules.md) [F14](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot.md).

<a id="agents-chapter-30"></a>
### 30. Execution feedback, physical safety and recovery

#### Why is feedback indispensable to the loop?
If a motion tool returns only `success`, the VLM cannot distinguish target reached, command accepted, movement blocked or task completed. Useful feedback distinguishes accepted requests, completed motion and achieved object goals. For example, if the target is 0.35 m but actual motion stops at 0.30 m and reports blocked, the VLM knows the action did not complete. The safety layer must first stop and confirm that recovery is allowed before reobservation or replanning.

Safe recovery is a system property, not something guaranteed by smarter code generation. Execution must enforce permissions, limits, collision constraints and emergency stopping independently of model decisions.

Reaching a motion goal is not equivalent to completing a task. Motion results should report actual pose, status, failure reason and control steps; a task checker independently verifies whether the object meets the goal. In simulation, the checker can use benchmark-permitted hidden state without exposing it as privileged model input.

| Feedback (conceptual) | Appropriate response |
|---|---|
| NotFound | Reobserve or change perception conditions |
| NotExecuted | Check inputs and replan |
| Blocked | Stop motion, inspect contact and surroundings |
| Holding=False | Verify grasp, replan if appropriate |
| Timeout / safety fault | Stop, check real state, intervene if needed |

Fast-RUA API documentation describes result objects such as Move, Grip and Thing; actual results depend on backend. Illustrative feedback:

```json
{"ok":false,"reason":"blocked",
 "target":[0.35,0.0,0.2],"actual":[0.30,0.0,0.2],
 "steps":25}
```

Target and actual positions differ by 0.05 m. Do not blindly repeat the command or increase force; a trusted safety layer determines whether recovery is permitted. Workspace, speed, acceleration, joint limits, collision constraints and emergency stops must be independent of the VLM's next inference turn. Recovery follows: stop hazardous motion, obtain trusted state, classify causes, recover within authorization and budgets, and independently verify. References: [H2](https://github.com/HexaFuture/HexaShell/blob/main/hexashell/runtime/episode.py) [H7](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/motion) [H11](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/real) [F3](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/libero/03_api.md) [F6](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/robotwin/03_api.md) [F14](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot.md).

<a id="agents-chapter-31"></a>
### 31. Simulation benchmarks, task checkers and evaluation

#### What are the benchmark, trace and checker?
For one simulation task, the simulator provides physics and cameras; the benchmark defines tasks, allowed observations and success criteria; the agent harness executes model outputs; a checker independently computes the outcome; and a trace records the full process. Later SFT and RL use these records, but hidden checker information must not enter the model's decision input.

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

A simulator provides dynamics, sensing and control; a benchmark additionally defines tasks, initial states, allowed observations, budgets, success conditions and evaluation protocols. LIBERO often targets single-arm tasks, RoboTwin includes dual-arm tasks, and RoboDojo and RoboCasa cover other manipulation settings. Do not directly rank results obtained with different protocols, models, tools or skill settings.

#### Trajectory logs and failure localization
Store task and seed, model and code versions, prompts/skills, calls and responses, key images, robot states, control steps, model turns, component latencies and termination reason. Illustrative log:

| Turn | Decision | Feedback | Time (s) |
|---:|---|---|---:|
| 0 | observe | target not found | 0.7 |
| 1 | observe again | valid geometry | 0.8 |
| 2 | request motion | reached target | 2.5 |
| 3 | finish | checker false | 0.3 |

Total time is 4.3 s. The agent recovered from perception failure and reached its motion goal but failed the task. Inspect the task condition and object state. Compute success rate using Chapter 11's independent checker and report task coverage, budgets, failure types and uncertainty.

#### Reading the HexaShell source
Start with `hexashell/runtime/episode.py` [H2](https://github.com/HexaFuture/HexaShell/blob/main/hexashell/runtime/episode.py) and `runtime/session.py` [H3](https://github.com/HexaFuture/HexaShell/blob/main/hexashell/runtime/session.py) for the loop, session and termination. Follow `kernel/` [H4](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/kernel) to `robot/` [H6](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/robot) and `motion/` [H7](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/motion), then read `benches/robotwin` [H10](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/benches/robotwin), `real/` [H11](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/real), prompts [H5](https://github.com/HexaFuture/HexaShell/tree/main/prompts/libero) and skills [H8](https://github.com/HexaFuture/HexaShell/tree/main/skills). This is a module reading path, not an exact call stack for every backend. Consult [H9](https://github.com/HexaFuture/HexaShell/blob/main/docs/adding_benchmarks_and_robots_zh.md) for new environments and [F7](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/benches) [F11](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/agent_loop) for Fast-RUA simulation adapters and training-side loops.

**Stage checkpoint.** Trace a perception/motion call, distinguish model and control frequencies, explain frames and safety boundaries, analyze failed episodes independently, and prevent checker-state leakage. Only after harness validation should one build training data reliably.

<a id="agents-references"></a>
## Source references and further reading

<a id="agents-references-hexashell"></a>

### Embodied systems: HexaShell

- [H1](https://github.com/HexaFuture/HexaShell/blob/main/README.md) HexaShell: overview.
- [H2](https://github.com/HexaFuture/HexaShell/blob/main/hexashell/runtime/episode.py) HexaShell: episode.
- [H3](https://github.com/HexaFuture/HexaShell/blob/main/hexashell/runtime/session.py) HexaShell: session.
- [H4](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/kernel) HexaShell: kernel / sandbox.
- [H5](https://github.com/HexaFuture/HexaShell/tree/main/prompts/libero) HexaShell: LIBERO prompt.
- [H6](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/robot) HexaShell: robot API.
- [H7](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/motion) HexaShell: motion.
- [H8](https://github.com/HexaFuture/HexaShell/tree/main/skills) HexaShell: skills.
- [H9](https://github.com/HexaFuture/HexaShell/blob/main/docs/adding_benchmarks_and_robots_zh.md) HexaShell: adapter guide.
- [H10](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/benches/robotwin) HexaShell: RoboTwin.
- [H11](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/real) HexaShell: real backends.

<a id="agents-references-fast-rua"></a>

### Embodied training and deployment: Fast-RUA

- [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) Fast-RUA: overview.
- [F2](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/libero/01_rules.md) Fast-RUA: LIBERO rules.
- [F3](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/libero/03_api.md) Fast-RUA: LIBERO API.
- [F4](https://github.com/roboterax/Fast-RUA/blob/main/harness/src/rua_harness/kernel/sandbox.py) Fast-RUA: sandbox.
- [F5](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/motion) Fast-RUA: motion.
- [F6](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/robotwin/03_api.md) Fast-RUA: RoboTwin API.
- [F7](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/benches) Fast-RUA: simulation adapters.
- [F11](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/agent_loop) Fast-RUA: agent loop.
- [F14](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot.md) Fast-RUA: FR3 deployment.
- [F15](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/real/franka) Fast-RUA: FR3 adapter.
- [F16](https://arxiv.org/html/2612.06021v1) Fast-RUA: paper.
