---
subtitle: "From general agents to trainable robot-use agents"
date: "2026-12-11"
---

# Embodied AI Agents, Part V: Inference and Deployment

**From general agents to trainable robot-use agents**

**2026-12-11 · Fifth edition, modular revision**

[Course repository](https://github.com/zengxiong111/Foundation_of_Embodied_AI) · [中文](Embodied_AI_Agents_Part_05_ZH.md) · [PDF](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_Part_05_EN.pdf) · [Original notes](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_EN.pdf)

Original authors: Xiong Zeng and contributors · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Adapted from the fifth edition (2026-12-10), retaining chapter numbers and adding brief conceptual bridges.

[Embodied Agents course map](https://github.com/zengxiong111/Foundation_of_Embodied_AI/blob/main/syllabus/COURSE_MAP_EN.md#embodied-agents) · [Previous lecture 23](Embodied_AI_Agents_Part_04_EN.md)

## Contents

- [Part V. Inference and Deployment](#agents-part-v)
  - [42. Agent inference latency](#agents-chapter-42)
  - [43. KV cache and speculative decoding](#agents-chapter-43)
  - [44. Local VLM serving](#agents-chapter-44)
  - [45. Real2Sim and Sim2Real](#agents-chapter-45)
  - [46. Hardware integration, safety verification and synthesis](#agents-chapter-46)
- [Source references and further reading](#agents-references)
  - [Embodied systems: HexaShell](#agents-references-hexashell)
  - [Embodied training and deployment: Fast-RUA](#agents-references-fast-rua)

| Item | Details |
|---|---|
| Topic | Inference and Deployment |
| Lecture | 24 |
| Chapters | 42–46 |
| Revision date | 2026-12-11 |
| License | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · Xiong Zeng and contributors |

<a id="agents-part-v"></a>
## Part V. Inference and Deployment

<a id="agents-chapter-42"></a>
### 42. Agent inference latency

The first four parts yield a robot agent with task-level decision capability. Deployment must also satisfy latency, interface and physical safety constraints. We first optimize inference, then validate simulation-to-hardware alignment.

#### Where does the “Fast” in Fast-RUA come from?
High-level decisions can become faster in four ways: delegate geometry to dedicated tools to reduce computation the model must perform; use concise SFT to reduce output length; use non-thinking output mode to avoid long explicit reasoning; and use serving engines, caches and speculative decoding to shorten generation time. These address problem structure, model behavior and inference systems respectively.

| Method | Main cost reduced |
|---|---|
| 3D harness | Spatial computation assigned to model |
| Concise SFT | Number of generated tokens |
| KV cache | Repeated processing of historical prefixes |
| Speculative decoding | Serial computation during token generation |

Even if a model decision takes less than one second, grasping, moving or waiting for settling still takes physical time. Measure both decision latency and end-to-end task duration; do not equate them.

Model-decision latency is not robot control frequency. A serial turn can be approximated by model, perception, RPC, motion and feedback durations:

$$T_{\rm turn}\approx T_{\rm model}+T_{\rm perception}+T_{\rm RPC}+T_{\rm motion}+T_{\rm feedback}.$$
$$T_{\rm model}\approx T_{\rm prefill}+\frac{N_{\rm gen}}{v_{\rm decode}}.$$

If model inference takes 1.0 s, perception 0.3 s, RPC 0.1 s, motion 2.0 s and feedback 0.1 s, total time is 3.5 s. Making inference five times faster leaves 2.7 s overall, a 1.30x end-to-end speedup. In concurrent execution measure the critical path rather than summing overlapping durations. Fast-RUA's reported sub-second metric measures time from current observation submission to a complete tool call, not total robot-action time or a guarantee for every device.

Report time to first token (TTFT), time per output token (TPOT), complete-call latency, P50/P95, component timings and total task time. Training efficiency also depends on generated tokens per rollout, simulation duration and GPU utilization. References: [F13](https://github.com/roboterax/Fast-RUA/blob/main/serving/README.md) [F16](https://arxiv.org/html/2612.06021v1).

<a id="agents-chapter-43"></a>
### 43. KV cache and speculative decoding

A model call includes input processing and output generation. KV caching reduces repeated computation, while speculative decoding improves decoding efficiency; neither is the same as reducing output token count.

#### Why is multi-turn agent inference particularly suited to caching?
Turn 1 receives system rules, tool descriptions, the task and initial image. Turn 2 usually retains them and appends the first code action and new observation; turn 3 appends more. Recomputing the whole history each time wastes work. A compatible prefix cache can reuse previously computed keys and values, while new tokens still require processing.

Speculative decoding addresses a different problem: ordinary autoregressive generation decodes token by token; a draft mechanism can propose several tokens for the target model to verify in a batch. Only accepted candidate prefixes are reused, and speedups depend on acceptance rate, models, hardware and overhead. This differs from concise SFT, which reduces the number of tokens that must be generated.

#### KV cache and multi-turn context
During autoregressive generation, a transformer can cache keys/values for preceding tokens to avoid repeated computation. An agent typically appends new feedback to prior context, enabling reuse when prefixes match. Within-request KV cache is not identical to cross-request prefix caching; the latter also needs serving-engine support and matching templates/token prefixes. Image replacement, history compression and model updates may invalidate cache portions.

```mermaid
flowchart LR
A[Stable context prefix] --> B[Cached keys and values]
C[New observation] --> D[New prefill]
B --> E[Decode next action]
D --> E
```

#### Speculative decoding
A lighter draft mechanism proposes several candidate tokens, which the target model verifies in parallel. Standard lossless schemes require correct acceptance/rejection rules. Speed depends on acceptance rate, verification overhead and sequence length. Fast-RUA's Dec 9, 2026 update uses DFlash2 and non-thinking in the updated 3D-harness default evaluation configuration. [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F13](https://github.com/roboterax/Fast-RUA/blob/main/serving/README.md)

```mermaid
flowchart LR
A[Context] --> B[Draft candidates]
B --> C[Target verification]
C --> D[Accepted output]
D --> A
```

Reducing token count (concise SFT) and increasing token throughput (serving) are separate optimization directions. Speculative decoding does not accelerate physical arm motion or replace perception and safety checks.

<a id="agents-chapter-44"></a>
### 44. Local VLM serving

#### Deployment is more than an isolated model file
A local inference service loads the trained Qwen checkpoint. The harness sends task, images and history; the service generates code. The harness executes the Robot API, receives new observations and issues the next request. The robot controller maintains its own feedback loop. The model, template, tool protocol, perception service, controller and adapter must all agree before generated code becomes physical behavior.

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

Local deployment separates model serving from the robot harness. The harness sends messages, images, tools and sampling configuration through a compatible protocol; the inference server returns code or tool calls; trusted execution translates them to motion requests. Serving and control can run on separate hosts, but network timeouts, permissions, model versions, disconnections and state synchronization require independent handling.

| Serving check | Reason |
|---|---|
| Model / tokenizer / processor | Match training and serving templates |
| Thinking mode / tool parser | Parse complete actions correctly |
| Context budget / image handling | Prevent overflow and missing observations |
| Cache / batching / speculative decode | Improve latency and throughput |
| Timeouts / cancellation / logging | Diagnose failures and stop safely |

Fast-RUA source entry points include `harness/`, `sft/`, `rl/`, `src/fast_rua/`, `serving/` and `examples/eval/`. Verify a single harness episode, then use `examples/eval/eval_libero.sh` or the corresponding multi-node script. Configure versions, environments and checkpoints per the official README; avoid mixing old evaluation recipes with updated serving defaults. References: [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F13](https://github.com/roboterax/Fast-RUA/blob/main/serving/README.md).

<a id="agents-chapter-45"></a>
### 45. Real2Sim and Sim2Real

A functioning inference service does not establish safe physical execution. Perception coordinates, motion interfaces, feedback and physical constraints require further validation.

#### Zero-shot real-world deployment does not mean no integration work
A high-level agent emits unified tool code and can therefore reuse much of its learned decision capability. Simulation and real-world `goto` must share coordinate, motion and error semantics. Even without fine-tuning the VLM on real-robot data, camera calibration, TCP alignment, workspace and collision checks, SDK integration and real-task verification remain necessary.

| Concept | Meaning |
|---|---|
| No real-robot training data | Model not fine-tuned on physical robot trajectories |
| No target-embodiment simulation | Simulation training also did not target this robot configuration |
| No engineering adaptation | Existing interfaces already connect reliably to the device |

These are distinct conditions. Target-embodiment simulation data may aid transfer, but cannot replace real hardware safety verification. Fast-RUA's FR3-related checkpoint illustrates this distinction. [F14](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot.md) [F16](https://arxiv.org/html/2612.06021v1)

Shared robot APIs reduce dependence on a particular embodiment but cannot remove physical discrepancies. Real2Sim reproduces important physical geometry, sensing and control semantics in simulation; Sim2Real transfers a simulation-validated or trained system to hardware. High-level decision models can often reuse interfaces more readily than dynamics-sensitive low-level policies, but still require accurate perception and reliable control.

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

| Gap source | Required verification |
|---|---|
| Camera | Intrinsics/extrinsics, distortion, depth units, occlusion, latency |
| Geometry | Base, world, TCP, object positions and dimensions |
| Motion | Workspace, limits, velocity, trajectory, feedback |
| Dynamics / contact | Friction, mass, compliance, grasp/contact errors |
| Tool semantics | State, errors, budgets, termination |

If both simulation and hardware express a `goto` target as x=0.30 m but TCP or camera extrinsics differ by 0.02 m, physical targets may still differ by centimeters. Calibrate, test contracts and perform bounded low-risk tests rather than checking only code execution. Domain randomization or simulation tasks matched to actual setups may help; these are general engineering approaches, not claims that both projects use identical training strategies. References: [H9](https://github.com/HexaFuture/HexaShell/blob/main/docs/adding_benchmarks_and_robots_zh.md) [H11](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/real) [F14](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot.md) [F15](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/real/franka).

<a id="agents-chapter-46"></a>
### 46. Hardware integration, safety verification and synthesis

#### Return to the course's four initial questions
General agents explain how models interact with environments through tools. General agent training explains how expert trajectories or rewards update models. HexaShell illustrates how the same harness principles transfer to robotic perception and motion. Fast-RUA illustrates how to collect data inside that embodied loop, perform SFT and RL, and deploy an efficient VLM.

| Knowledge level | Main competence |
|---|---|
| Agent loop | Explain decisions, tools, feedback and termination |
| Agent harness | Implement trusted execution, context, records and verification |
| Agent training | Distinguish SFT, distillation, GRPO and environment interaction |
| Embodied harness | Trace code to spatial perception and low-level control |
| Embodied post-training | Understand expert data, online rollouts and model updates |
| Deployment | Separate decision latency, physical execution and safety tests |

The goal is not to memorize every interface of one repository, but to map new projects onto these shared mechanisms and diagnose whether failures arise from the model, tools, perception, control or evaluation.

#### Deployment procedure
| Stage | Acceptance criteria |
|---|---|
| Simulation and contract tests | Consistent frames, tool parameters, motion and errors |
| Read-only hardware tests | Observations, calibration, TCP, connection, timestamps |
| Bounded motion | Independent safety, low speeds, limits, collision monitoring, emergency stop, human authorization |
| Task evaluation | Increase complexity gradually; record success, failure and latency |

The Fast-RUA paper evaluates five Franka Research 3 tasks with ten trials each: the base model with the same harness succeeds 9/50 (18%), while the trained model succeeds 35/50 (70%). These results belong to that platform and protocol. Zero-shot in the paper means no real-robot training data; the repository additionally offers a checkpoint trained in FR3-specific simulation. No real-data fine-tuning does not imply no adapter or embodiment-specific simulation. [F14](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot.md) [F16](https://arxiv.org/html/2612.06021v1)

#### One system, two optimization directions
Overall performance depends on model parameters $\theta$ and harness design $\phi$. With fixed model weights, improve tools, geometry, control, prompts and safety; with fixed main interfaces, improve the model through SFT, distillation or RL. Analyze failures using independent evaluation and alternate improvements. Learned low-level policies may also be trained and deployed separately as tools rather than requiring frame-by-frame VLM control.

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

**Final checkpoint.** Students should explain the entire general-agent loop, how models learn from real traces, how embodied harnesses translate code to physical behavior, how Fast-RUA performs multi-turn SFT/RL, and how to deploy a trained model on an independently validated robot system. General principles, embodied execution and training algorithms must work together; no layer substitutes for the others. References: [H1](https://github.com/HexaFuture/HexaShell/blob/main/README.md) [H12](https://github.com/HexaFuture/HexaShell) [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F16](https://arxiv.org/html/2612.06021v1).

<a id="agents-references"></a>
## Source references and further reading

<a id="agents-references-hexashell"></a>

### Embodied systems: HexaShell

- [H1](https://github.com/HexaFuture/HexaShell/blob/main/README.md) HexaShell: overview.
- [H9](https://github.com/HexaFuture/HexaShell/blob/main/docs/adding_benchmarks_and_robots_zh.md) HexaShell: adapter guide.
- [H11](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/real) HexaShell: real backends.
- [H12](https://github.com/HexaFuture/HexaShell) HexaShell: project and HexaModel updates.

<a id="agents-references-fast-rua"></a>

### Embodied training and deployment: Fast-RUA

- [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) Fast-RUA: overview.
- [F13](https://github.com/roboterax/Fast-RUA/blob/main/serving/README.md) Fast-RUA: serving.
- [F14](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot.md) Fast-RUA: FR3 deployment.
- [F15](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/real/franka) Fast-RUA: FR3 adapter.
- [F16](https://arxiv.org/html/2612.06021v1) Fast-RUA: paper.
- [F17](https://roboterax.github.io/Fast-RUA/) Fast-RUA: project page.
