# Foundation of Embodied AI: Course Map

[简体中文](COURSE_MAP_ZH.md) | **English** | [PDF](COURSE_MAP_EN.pdf)

The course has three parts: **Theory & Algorithms (12 topics)**, **Engineering & Systems (7 topics)**, and **Embodied Agents (5 topics)**. The first two parts can be studied in parallel. The third connects general agent principles to robot task execution, post-training, and deployment.

Courses are numbered 1–24 in the current display order, matching the [README](https://github.com/zengxiong111/Foundation_of_Embodied_AI/blob/main/README.md).

## Contents

- [Three course parts](#map-section-01)
- [Embodied AI system map](#map-section-02)
- [Recommended reading paths and connections](#map-section-03)
- [Tutorial overview](#map-section-04)
  - [Theory & Algorithms (1–12)](#theory-algorithms)
  - [Engineering & Systems (13–19)](#engineering-systems)
  - [Embodied Agents (20–24)](#embodied-agents)

<a id="map-section-01"></a>

## Three course parts

- **Part I: Theory & Algorithms (1–12):** foundations, robot learning algorithms, embodied foundation models and post-training for VLA and WAM.
- **Part II: Engineering & Systems (13–19):** tools, calibration, simulation training, real-time inference, communication and integration.
- **Part III: Embodied Agents (20–24):** general agent architectures, robot task execution, post-training, evaluation, and real-robot deployment.

The collection contains 24 topics, 48 Markdown files, and 48 PDFs.

<a id="map-section-02"></a>

## Embodied AI system map

```mermaid
flowchart LR
 A["Task command"] --> B["Visual / state estimation"]
 B --> C["High-level VLA / WAM policy"]
 C --> P["Action adapter / policy deployment"]
 P --> D["Motion policy / low-level control"]
 D --> T["SDK / real-time communication"]
 T --> E["Robot and environment"]
 E --> B
 F["Demonstrations / imitation"] --> C
 G["Physics engines / simulators"] --> H["PPO / SAC / MBRL optimization"]
 H --> C
 H --> D
 M["Learned dynamics / BPTT"]
 G --> M
 M --> H
 A --> X["Embodied AI agent / task orchestration"]
 X --> B
 X --> C
 E --> X
```

- **Theory & Algorithms** explains vision, policy learning, models and control.
- **Engineering & Systems** implements simulation, sensing, compute, communication, deployment and robot feedback loops.
- **Embodied Agents** orchestrates tasks, calls perception and execution interfaces, and uses feedback to decide the next step.

Action adapters and low-level interfaces depend on the robot and action space; VLA/WAM designs need not share a single motion-policy interface.

<a id="map-section-03"></a>

## Recommended reading paths and connections

These optional paths draw from all three parts.

### Path A: Theory Research

Deep Learning Basics **1** → Imitation Learning and VLA **8** → Flow Matching **9** → PPO **5** / SAC **6** → Model-Based RL **7** → GR00T/SONIC **10** → World Action Models **11** → Post-training for VLA and WAM **12**.

Supplement Vision Foundation Models **2**, Robot Dynamics **3** and Low-Level Control **4** as the research question requires. Full mathematical derivations are advanced reading; practice need not wait until every derivation is complete.

### Path B: Robotics Engineering

Git **13** / ROS 2 **14** as needed → Camera Calibration **15** → Robot Dynamics **3** / Low-Level Control **4** → Simulation & RL **16** → Motion Control RL **17** → Efficient Training & Inference **18** → Communication & Real-Time Systems **19**.

Focus on training environments, action semantics, actuator parameters, real-time frequencies, latency, synchronization and fault handling. PPO/SAC derivations belong to **5/6**; engineering topics **16/17** focus on tasks, training, evaluation and sim-to-real.

### Path C: Full-Stack Embodied AI

Combine paths A/B through robot perception/control → simulation and training → imitation learning, RL and foundation models → post-training for VLA and WAM → real-time deployment and feedback. Then study Embodied Agents topics **20–24** to connect the perception–policy–control–robot loop to task orchestration, execution feedback, and system evaluation.

### Theory–engineering connections

| Theory topic | Engineering connection |
|---|---|
| Vision Foundation Models (2) | Camera Calibration (15), real-time inference (18) |
| Robot Dynamics (3) and Low-Level Control (4) | Simulation (16), motion-policy training (17), real-time systems (19) |
| PPO (5) / SAC (6) / Model-Based RL (7) | Simulation training (16), Motion Control RL (17) |
| Imitation Learning and VLA (8) / Flow Matching (9) | Policy-training workflows (16), efficient inference (18) |
| GR00T/SONIC (10) / World Action Models (11) | Real-time inference (18), system integration (19) |
| Post-training for VLA and WAM (12) | Training/inference (18), real-robot feedback and communication (19) |

These are knowledge connections, not claims that an engineering course implements every detail of a linked theory course.

<a id="map-section-04"></a>

## Tutorial overview

<a id="theory-algorithms"></a>

### Part I: Theory & Algorithms

#### 1. Deep Learning Basics

[Deep Learning Basics](../md/Deep_Learning_Foundations_EN.md) — Follow a robot task from linear models and MLPs through losses, backpropagation and reliable training. Study CNN/ViT visual tokens, Q/K/V and hand-worked Attention, Transformer blocks and multimodal action heads; connect pretraining, SFT/LoRA and RL post-training to deployment timing and controller interfaces. BPTT and differentiable world models form an advanced appendix.

#### 2. Vision Foundation Models

[Vision Foundation Models](../md/Visual_State_Estimation_EN.md) — Compare segmentation, pose estimation, stereo depth and 3D foundation models. Follow four robotics workflows spanning known objects, stereo geometry, unknown shapes and human demonstrations.

#### 3. Robot Dynamics

[Robot Dynamics](../md/Robot_Dynamics_Embodied_EN.md) — Build physical intuition from a grasp: actuator response, mass and inertia, joint coupling, Jacobian force mapping, contact and friction. Connect fixed- and floating-base dynamics to low-level control, simulator parameters and diagnosis of sim-to-real failures.

#### 4. Low-Level Control

[Low-Level Control](../md/Robot_Low_Level_Control_EN.md) — Connect motor servo loops, PD/PID and MIT Mode to impedance, admittance and contact control. Relate policy action semantics to actuator response, simulated hardware alignment and protected tuning.

#### 5. PPO / Actor–Critic

[PPO / Actor–Critic](../md/PPO_Complete_Derivation_and_Design_Motivations_English.md) — Derive PPO-Clip and Actor–Critic learning from policy gradients, Bellman targets and GAE. Explain Gaussian policy updates, gradient isolation and asymmetric robot observations.

#### 6. Q-learning / SAC

[Q-learning / SAC](../md/SAC_Complete_Derivation_EN.md) — Trace Bellman equations, TD/Q-learning and fitted Q-iteration toward DQN and continuous-action actor–critic methods. Derive modern SAC’s critic, actor and temperature losses; compare PPO, DQN and SAC; connect HIL-SERL and VLA/WAM action-chunk value learning, with mathematical details in appendices.

#### 7. Model-Based RL

[Model-Based RL](../md/Model_Based_RL_Differentiable_World_Models_EN.md) — Study how learned dynamics support planning, synthetic training data and latent imagination through Dyna, PETS, MBPO and Dreamer. Derive BPTT through the feedback loop, then connect SHAC’s short-horizon critic bootstrap to SuperMimic’s learned surrogate dynamics. Distinguish model-fitting and policy-imagination horizons, and examine contact-gradient reliability and model bias.

#### 8. Imitation Learning and VLA

[Imitation Learning and VLA](../md/Data_Imitation_Learning_EN.md) — Connect BC/DAgger and human corrections to ACT, Diffusion/Flow action chunks and multimodal VLA policies. Distinguish prediction/execution horizons, prefix continuity and stale conditioning; compare RTC, Training-Time RTC, VLASH/FutureRTC, RDP and RTR as complementary approaches to physical-time execution.

#### 9. Flow Matching

[Flow Matching](../md/Flow_Matching_Step_by_Step_Derivation_EN.md) — Derive conditional Flow Matching, velocity fields and the training objective. Explain how ODE integration transforms noise into conditional robot action sequences.

#### 10. GR00T & SONIC

[GR00T & SONIC](../md/System1_System0_GR00T_SONIC_EN.md) — Use GR00T and SONIC to explain System 1/System 0 humanoid control. Connect high-level action chunks, motion representations, whole-body policies and low-level execution.

#### 11. World Action Models

[World Action Models](../md/World_Action_Models_EN.md) — Study how future video information supervises robot actions, then compare joint, feature-conditioned and action-only inference. Use DreamZero and Dream-1 to discuss training and cross-embodiment transfer; distinguish Fast-WAM and the two Faster-WAM approaches, and compare VLA/WAM designs through data, robustness, compute, latency and contact-control requirements.

#### 12. Post-training for VLA and WAM

[Post-training for VLA and WAM](../md/Embodied_Post_Training_EN.md) — Compare SFT and RL for pretrained VLA and WAM models. Study six VLA RL routes, WAM-RL with online video SFT and Flow-SDE, then connect actor–critic semantics, RLinf integration and robot deployment limits.

<a id="engineering-systems"></a>

### Part II: Engineering & Systems

#### 13. Git Basics

[Git Basics](../md/Git_Tutorial_English.md) — Learn Git’s working tree, staging area and commit history, then follow a GitHub workflow covering branches, pull requests, conflict resolution and common recovery commands.

#### 14. ROS 2 Basics

[ROS 2 Basics](../md/ROS2_Robot_Learning_Tutorial_EN.md) — Understand nodes, topics, services, actions, QoS and TF. Connect sensors, state estimation, policy inference and controllers through ROS 2 interfaces.

#### 15. Camera Calibration

[Camera Calibration](../md/Robot_Camera_Calibration_Tutorial_EN.md) — Study camera intrinsics, distortion, extrinsics and hand–eye calibration. Relate RGB-D observations and coordinate transforms to robot-frame object poses.

#### 16. Simulation & RL

[Simulation & RL](../md/Isaac_MuJoCo_RL_Complete_Guide_EN.md) — Distinguish model descriptions, physics solvers, scenes and RL task frameworks across Isaac Sim/Lab, MuJoCo/mjlab, Genesis World and Newton. Follow robot modeling, observations/actions/rewards/resets, training and evaluation through sim-to-real interface alignment; compare tools by task requirements rather than a universal speed ranking.

#### 17. Motion Control RL

[Motion Control RL](../md/Embodied_Motion_Control_RL_Tutorial_EN.md) — Define closed-loop motion tasks through observations, goals, actions, rewards and resets. Distinguish from-scratch RL, Motion Tracking and Residual RL from PPO/SAC and model-based optimization; connect reference motions and generalist controllers to teacher–student learning, RMA and Sim-to-Real. Use G1 velocity tracking and TRON2/Revo3 screwdriver manipulation to organize evaluation of success, generalization and recovery.

#### 18. Efficient Training & Inference

[Efficient Training & Inference](../md/Efficient_Training_Real_Time_Inference_EN.md) — Connect Transformer and VLA/WAM training costs, FlashAttention and valid caching to DreamZero acceleration, few-step inference, asynchronous robot control, RTC and cloud latency.

#### 19. Communication & Real-Time Systems

[Communication & Real-Time Systems](../md/Robot_Communication_Real_Time_Systems_EN.md) — Separate ROS 2/DDS, SDKs and CAN/EtherCAT buses. Explain timestamps, data freshness, latency and jitter, multirate scheduling, asynchronous inference and fault handling in robot feedback loops.

<a id="embodied-agents"></a>

### Part III: Embodied Agents

Read topics 20–24 in order. The five notes share the compilation’s chapter numbering from 1 to 46.

#### 20. General Agent Engineering

[General Agent Engineering](../md/Embodied_AI_Agents_Part_01_EN.md) (Chapters 1–11). Start with LLMs, tool calling, and CodeAct. Build a minimal agent harness and study runtimes, context, and evaluation.

#### 21. General Agent Training

[General Agent Training](../md/Embodied_AI_Agents_Part_02_EN.md) (Chapters 12–20). Learn supervised fine-tuning, LoRA, distillation, and RL from agent trajectories. Study multi-turn decisions, GRPO, and parallel rollout.

#### 22. Embodied Agent Engineering

[Embodied Agent Engineering](../md/Embodied_AI_Agents_Part_03_EN.md) (Chapters 21–31). Connect perception, spatial grounding, planning, robot APIs, and execution feedback in one harness. Study embodiment adapters and task evaluation.

#### 23. Embodied Agent Post-training

[Embodied Agent Post-training](../md/Embodied_AI_Agents_Part_04_EN.md) (Chapters 32–41). Connect expert trajectory collection, robot-use SFT, VQA co-training, online RL, and distributed rollout.

#### 24. Inference and Deployment

[Inference and Deployment](../md/Embodied_AI_Agents_Part_05_EN.md) (Chapters 42–46). Analyze inference latency, KV caching, and speculative decoding. Connect local VLM serving to Real2Sim, Sim2Real, and hardware validation.

[Fifth-edition compilation PDF](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_EN.pdf)
