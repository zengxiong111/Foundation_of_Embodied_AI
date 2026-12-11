---
subtitle: "From general agents to trainable robot-use agents"
date: "2026-12-11"
---

# Embodied AI Agents, Part IV: Embodied Agent Post-training

**From general agents to trainable robot-use agents**

**2026-12-11 · Fifth edition, modular revision**

[Course repository](https://github.com/zengxiong111/Foundation_of_Embodied_AI) · [中文](Embodied_AI_Agents_Part_04_ZH.md) · [PDF](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_Part_04_EN.pdf) · [Original notes](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_EN.pdf)

Original authors: Xiong Zeng and contributors · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Adapted from the fifth edition (2026-12-10), retaining chapter numbers and adding brief conceptual bridges.

[Embodied Agents course map](https://github.com/zengxiong111/Foundation_of_Embodied_AI/blob/main/syllabus/COURSE_MAP_EN.md#embodied-agents) · [Previous lecture 22](Embodied_AI_Agents_Part_03_EN.md) · [Next lecture 24](Embodied_AI_Agents_Part_05_EN.md)

## Contents

- [Part IV. Embodied Agent Post-training](#agents-part-iv)
  - [32. The embodied agent training pipeline](#agents-chapter-32)
  - [33. Collecting expert agent trajectories](#agents-chapter-33)
  - [34. Robot-use SFT datasets](#agents-chapter-34)
  - [35. Concise reasoning and non-thinking SFT](#agents-chapter-35)
  - [36. VQA co-training and capability preservation](#agents-chapter-36)
  - [37. Online robot-agent RL environments](#agents-chapter-37)
  - [38. Episode rewards and token-level optimization](#agents-chapter-38)
  - [39. Group filtering and adaptive sampling](#agents-chapter-39)
  - [40. Distributed rollouts and GRPO training](#agents-chapter-40)
  - [41. Contributions of harness, SFT and RL](#agents-chapter-41)
- [Source references and further reading](#agents-references)
  - [Embodied systems: HexaShell](#agents-references-hexashell)
  - [Embodied training and deployment: Fast-RUA](#agents-references-fast-rua)

| Item | Details |
|---|---|
| Topic | Embodied Agent Post-training |
| Lecture | 23 |
| Chapters | 32–41 |
| Revision date | 2026-12-11 |
| License | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · Xiong Zeng and contributors |

<a id="agents-part-iv"></a>
## Part IV. Embodied Agent Post-training

<a id="agents-chapter-32"></a>
### 32. The embodied agent training pipeline

Part III established an executable, observable and evaluable robot harness. This part uses that loop as a source of data and rewards: first imitate expert traces, then improve the current model through online simulation interactions.

#### Why does Fast-RUA need model post-training?
A powerful general VLM can already control robots through a HexaShell-style harness, but a smaller open model may not know the tools, may generate incorrect code, or may produce excessively long reasoning every turn. Fast-RUA does not primarily build another low-level robot policy. It uses a capable 3D harness to train a VLM that is better at robot tasks while reducing inference latency.

| Stage | Input | Output | Update VLM? |
|---|---|---|---|
| Harness verification | Base model, tools, simulator | Baseline success rate | No |
| Expert collection | Strong teacher, simulation tasks | Successful agent traces | No |
| SFT | Expert decisions and VQA data | SFT model | Yes |
| Online RL | Current model, simulation environment | GRPO-trained model | Yes |
| Deployment | Trained model, robot adapter | Real task behavior | Usually no |

Fast-RUA's 3D perception and control harness draws on HexaShell, while its distributed RL and rollout infrastructure builds on PEAR (official README [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md)). This extends a general embodied harness into a trainable agent.

#### What is fixed, and what is learned?
Fast-RUA's main backbone is Qwen3.8-27B; the embodied harness exposes general perception and control tools. Training improves the VLM's tool selection, concise code generation and feedback-driven decisions, rather than learning IK, camera geometry or joint controllers from scratch. First validate the harness; collect expert traces; perform embodied action SFT with VQA co-training; then execute the current model in simulation and perform online RL using task rewards.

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

#### Relationship between HexaShell and Fast-RUA
HexaShell emphasizes a general harness; Fast-RUA explicitly draws on its 3D harness design and adds speed-oriented training and serving. Both can train models: updated HexaShell reports SFT and GRPO experiments with HexaModel, so “no training” versus “training” is not an accurate classification. Both fit the objective $J(\theta,\phi)$ in Chapter 12. References: [H12](https://github.com/HexaFuture/HexaShell) [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F16](https://arxiv.org/html/2612.06021v1).

<a id="agents-chapter-33"></a>
### 33. Collecting expert agent trajectories

#### The teacher executes the environment rather than writing a reference answer
Each task starts with a reset. The teacher generates code from the initial image; tools execute it and return new images or numerical results; the teacher then selects its next action. At termination, a checker evaluates the simulation's goal conditions. Successful trajectories can be used for SFT. Correctness is established through execution rather than by merely inspecting whether generated code looks reasonable.

The paper reports the following data sources (task settings and decision steps use the paper's definitions; [F16](https://arxiv.org/html/2612.06021v1)).

| Simulation suite | Task settings | Successful trajectories | Decision steps |
|---|---:|---:|---:|
| RoboDojo | 50 | 594 | 11,803 |
| LIBERO-PRO | 155 | 1,240 | 8,929 |
| RoboTwin 2.0 | 50 | 482 | 4,341 |
| RoboCasa | 51 | 477 | 8,859 |
| Total | 306 | 2,793 | 33,932 |

A 12-turn trajectory can provide about 12 decision-level SFT examples; its number of low-level control steps is usually much larger. Agent dataset sizes cannot be compared directly with traditional robot control-frame counts.

A teacher actually executes tasks in simulation; the harness logs images, code, returned values and errors on each turn. Fast-RUA uses GPT-6 Astra in RoboDojo, LIBERO-PRO, RoboTwin 2.0 and RoboCasa. Successful episodes are selected by an independent checker; terminal verdicts are removed from model inputs. Paper §4.1 reports 306 task settings, 2,793 trajectories and 33,932 decisions, about 12.1 decisions per trajectory, not low-level control steps. [F16](https://arxiv.org/html/2612.06021v1)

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

Data quality is not determined solely by success: inspect benchmark-rule violations, future-feedback leakage, faulty execution and privileged-state access. Real errors and recovery within successful trajectories can teach the student to respond to failures. Cover different layouts, goals, views and action sequences. Multi-simulator data requires consistent executable semantics, not simply concatenated files. References: [F8](https://github.com/roboterax/Fast-RUA/blob/main/sft/README.md) [F9](https://github.com/roboterax/Fast-RUA/blob/main/sft/scripts/export_episodes_to_sft.py) [F16](https://arxiv.org/html/2612.06021v1).

<a id="agents-chapter-34"></a>
### 34. Robot-use SFT datasets

An expert episode is a complete interaction record. Preserve the history visible at each decision and supervise the corresponding expert output; future feedback and privileged checker information must not leak into the input.

#### The same SFT principle, now with multimodal input
Recall Chapters 13–14: a general agent's supervised target is text for reading files or calling functions, while an embodied agent's target is robot code generated by a VLM. Inputs also contain images. When splitting examples, each turn must see only earlier images and tool results, never feedback from executing its current or future action. The model learns which code to generate in a given scene and history, not to predict the simulator's hidden state.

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

Fast-RUA splits successful episodes into decision-level samples $(H_k,a_k)$. Input $H_k$ includes task, historical images, tool feedback and preceding code; target $a_k$ is that turn's teacher response. Illustrative record below (actual file structure and image encoding follow the project exporter).

```text
User:       Move to the target.
Assistant:  robot.look()
Tool:       image_001, target visible
Assistant:  robot.measure("target")
Tool:       xyz=[0.3, 0.0, 0.2], valid=true
Assistant:  robot.goto([0.3, 0.0, 0.2])
Tool:       reached=true
```

| Sample | Input history ends at | Supervised target |
|---|---|---|
| 1 | User | `robot.look()` |
| 2 | First tool result | `robot.measure(...)` |
| 3 | Second tool result | `robot.goto(...)` |

Sample 3 must not see `reached=true` prematurely. Splitting by turns can leak one episode across train and validation, so group by episode or task before expanding samples. Multimodal records also require checks of image references, message templates, assistant spans, empty labels, valid lengths after truncation and image readability.

#### Source and actual entry point
The project provides `sft/scripts/export_episodes_to_sft.py` and `sft/README.md`. Its released action dataset contains 33,932 training and 255 validation turns (Dec 7, 2026 update). The SFT entry supports a data and supervision-boundary preflight: `bash sft/scripts/run_sft_qwen27b.sh --check-data`. Configure model, paths and dependencies first. References: [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F8](https://github.com/roboterax/Fast-RUA/blob/main/sft/README.md) [F9](https://github.com/roboterax/Fast-RUA/blob/main/sft/scripts/export_episodes_to_sft.py).

<a id="agents-chapter-35"></a>
### 35. Concise reasoning and non-thinking SFT

#### Why not simply disable thinking mode?
Directly limiting a base model's reasoning length may prevent it from finishing code or reduce success on complex tasks. Fast-RUA instead obtains short decision descriptions and complete executable actions from a teacher, and trains a student on these demonstrations so that non-thinking mode better suits robot interaction.

| Method | Generated content | Potential issue |
|---|---|---|
| Long reasoning | Long text before tool calls | Many tokens and slow decisions |
| Direct truncation | Hard token limit | May cut off decision or code |
| Concise SFT | Short explanation and complete code | Requires high-quality training data |

Non-thinking does not mean absence of reasoning ability; it emphasizes an output format without lengthy explicit reasoning. Evaluate success and decision latency under comparable task protocols, not just output length.

A reasoning model may generate long reasoning each turn, increasing tool-call latency and the number of tokens per RL rollout. Fast-RUA's teacher produces short decision explanations and executable code. The student is trained in non-thinking format, with supervision beginning after the empty thinking block. The aim is to maintain decision quality while reducing verbose explicit reasoning, not eliminate reasoning capability.

For the same goal, a concise decision might be:

```python
# The measured target is valid. Approach from above.
# Conceptual API only, not a real motion command.
robot.goto(approach_pose)
```

For an illustrative 20-turn task, reducing 2,000 tokens per turn to 100 reduces generated tokens from 40,000 to 2,000, about 95%. Actual gains depend on prefill, decode, tools and turn count. Simply truncating model output may produce incomplete code; training the model to emit complete, concise calls is a different mechanism.

The SFT documentation also describes freezing the vision encoder. The decision model receives supervision; independent segmentation tools and low-level controllers are not retrained. Consult the configuration for the precise trainable parameter set. References: [F8](https://github.com/roboterax/Fast-RUA/blob/main/sft/README.md) [F16](https://arxiv.org/html/2612.06021v1).

<a id="agents-chapter-36"></a>
### 36. VQA co-training and capability preservation

#### Why train two output behaviors in one model?
For robot tasks, the input contains images, the task and earlier tool results; the target is a short decision description and code. For VQA, the input is an image and a question; the target is a fuller visual reasoning response and answer. Fast-RUA trains both behaviors in one model to reduce robot decision output length while trying to preserve original visual capabilities.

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

The two datasets do not produce two separate models. The key to co-training is averaging each source's loss separately before combining them with chosen weights, so that longer VQA sequences do not dominate merely because they contain more tokens.

Training only on robot code can impair general visual understanding. Fast-RUA co-trains robot-use and VQA: action samples use short non-thinking responses; VQA comes from FineVision and LLaVA-OneVision-1.5, with base-model targets generated in thinking mode. Token losses are averaged separately for each source and combined equally (paper Eq. 2). Let $T_s$ denote target tokens from source $s$:

$$\mathcal L_s=-\frac1{|T_s|}\sum_{j\in T_s}\log p_\theta(y_j\mid h_j),$$
$$\mathcal L=0.5\mathcal L_{\rm robot}+0.5\mathcal L_{\rm VQA}.$$

If a batch has 100 robot tokens and 900 VQA tokens, global token averaging gives VQA 90% weight; separate source averages give 50% each. Equal sample counts do not imply equal loss weights. VQA is supervision for general competence, not a robot-action reward.

The repository released 100,722 VQA teacher turns on Dec 9, 2026. Evaluate multimodal competence outside robot tasks; co-training does not prove forgetting is eliminated. References: [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F8](https://github.com/roboterax/Fast-RUA/blob/main/sft/README.md) [F16](https://arxiv.org/html/2612.06021v1).

<a id="agents-chapter-37"></a>
### 37. Online robot-agent RL environments

SFT learns demonstrated behavior; online RL lets the current model attempt tasks itself. Online means collecting fresh interaction trajectories during training, not necessarily training on physical robots.

#### How does online RL differ from expert data collection?
During SFT, a strong teacher executes tasks and the student learns recorded actions. During online RL, the current student executes tasks itself. It may take different actions, encounter new images, fail and recover using feedback. A simulation checker returns terminal success or failure; a teacher need not provide reference code at every turn.

| | SFT | Online agent RL |
|---|---|---|
| Who runs the environment? | Teacher during data collection | Current Qwen |
| Data | Previously collected demonstrations | Continuously generated trajectories |
| Label / reward | Expert action at each turn | Terminal task outcome |
| Optimization | Learn tools and basic decisions | Improve autonomous task success |

Online RL must therefore run the actual agent loop rather than statically supervise one action from one image.

SFT-model actions may diverge from the teacher, producing unfamiliar observations. Online RL lets the current Qwen interact with simulation and optimize whole episodes using task success. Fast-RUA's principal RL experiment uses the four LIBERO suites: Spatial, Object, Goal and Long. Independently reproduce initial states and reset Python sessions, tool variables, environment state and task budgets.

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

| Component | Training responsibility |
|---|---|
| Policy | Generate short code and decision explanations |
| Harness | Execute code, maintain context and record tokens |
| Simulator | Physical state, observations and action transitions |
| Checker | Terminal task reward without hidden-state leakage |
| Trainer | Optimize model using GRPO, not the robot SDK |

Test reset, stepping and task verification independently before connecting the model. One model turn can consume many control steps, so individual tokens are not independent physical actions. References: [F7](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/benches) [F10](https://github.com/roboterax/Fast-RUA/blob/main/rl/README.md) [F11](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/agent_loop) [F12](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/sim).

<a id="agents-chapter-38"></a>
### 38. Episode rewards and token-level optimization

#### How do eight attempts produce a training signal?
Recall Chapter 18. Fast-RUA independently runs eight episodes from the same task and initial state. Suppose four succeed and four fail. Successful trajectories receive positive advantages and unsuccessful ones negative advantages. Each trajectory also interleaves generated code with tool text and images; their sources must be distinguished.

| Position | Source | Direct policy optimization? |
|---|---|---|
| Task and API documentation | Harness / user | No |
| Short decision and Python code | Qwen | Yes |
| Images, measurements, errors | Environment / tool | No |
| Final success verdict | Checker | Reward, not action token |

A successful trajectory may call the wrong tool before recovering and still receive a positive advantage. This does not imply that the incorrect call was itself good; it illustrates the credit-assignment limitation of terminal rewards. GRPO's ratios and clipping still apply to eligible model tokens as in Chapter 18.

Fast-RUA's main RL reward is binary task completion, $R_i\in\{0,1\}$. Each group contains $G=8$ independent rollouts from the same task and initial state. Mean reward and sample standard deviation estimate trajectory advantages. From paper Eq. 3:

$$A_{i,t}=m_{i,t}\frac{R_i-\bar R_g}{\sigma_g+10^{-6}}.$$

$m_{i,t}=1$ only for model-generated tokens and zero elsewhere. All valid generated tokens in an episode share its terminal advantage. If eight rollout rewards are [1,0,1,0,1,1,0,0], mean reward is 0.5 and sample standard deviation is $\sqrt{2/7}\approx0.535$; success/failure advantages are about +0.935 and -0.935.

**Runnable Python:** distinguish trajectory advantage from token mask.

```python
from statistics import mean, stdev
R = [1,0,1,0,1,1,0,0]
A = [(r-mean(R))/(stdev(R)+1e-6) for r in R]
mask = [0,1,1,0,0,1]  # context, code, context, code
adv_tokens = [round(A[0]*m,3) for m in mask]
print(adv_tokens)  # [0.0,0.935,0.935,0.0,0.0,0.935]
```

The policy loss follows Chapter 18's GRPO principles; actual veRL clipping, KL and aggregation depend on project configuration. Environment tokens are not directly optimized, but still condition decisions. Terminal reward does not automatically identify individual action contributions: an incorrect action before recovery may also receive positive advantage. References: [F10](https://github.com/roboterax/Fast-RUA/blob/main/rl/README.md) [F16](https://arxiv.org/html/2612.06021v1).

<a id="agents-chapter-39"></a>
### 39. Group filtering and adaptive sampling

#### Group filtering is not success-only filtering
For binary rewards, an all-success group contains no within-group quality difference, and neither does an all-failure group. Mixed groups compare different execution policies from the same initial state. Keeping only successful trajectories would remove failures as relative references for GRPO. Fast-RUA filters groups without relative signals and reduces future sampling frequency for mastered initial states.

This resembles allocating more practice to incompletely mastered tasks, but it does not guarantee that very difficult states automatically receive enough learning signal. Reports must distinguish sampled success rates, retained-group fractions and success on fixed test sets.

```text
Task A:  [1,1,1,1,1,1,1,1]  -> skip; downweight state
Task B:  [0,0,0,0,0,0,0,0]  -> skip; no relative signal
Task C:  [1,0,1,1,0,0,1,0]  -> keep; compute advantages
```

This is a sampling-efficiency mechanism, not a definition of task success. Report success over all sampled episodes, retained-group counts and optimization-token counts separately. All-failure states may still be valuable but may require better initialization, curriculum or other rewards. Do not discard difficult tasks indefinitely and report only easy ones. References: [F10](https://github.com/roboterax/Fast-RUA/blob/main/rl/README.md) [F16](https://arxiv.org/html/2612.06021v1).

<a id="agents-chapter-40"></a>
### 40. Distributed rollouts and GRPO training

#### What does each training-cluster component actually transmit?
Suppose one update needs several groups of full trajectories. The rollout manager assigns tasks and initial states; every rollout has its own simulator and Python session. The inference service need not load a separate model for every worker: it can batch multiple requests. Workers execute code, collect feedback and return trajectories and rewards at termination. The trainer groups episodes for advantages, calculates policy loss using saved old log-probabilities, then synchronizes new weights.

| Sender → receiver | Transmitted information |
|---|---|
| Manager → worker | Task, seed, group ID, policy version |
| Worker → inference | Current multimodal context |
| Inference → worker | Code, tokens, sampling probability record |
| Worker → trainer | Trajectory, mask, reward, old policy version |
| Trainer → inference | Updated model weights |

This is a concrete embodied instance of harness-based training. Since robot environments differ in turn duration, throughput depends not only on GPU count but also on simulation, perception, batching, synchronization and task lengths.

#### From one episode to a training cluster
Embodied rollouts involve image rendering, perception, Python execution, motion and repeated model calls, with varying duration. Distributed training decouples simulation workers from inference and gradient updates, while preserving policy versions, context, old probabilities and independent environment state.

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

| Infrastructure | Role |
|---|---|
| Ray | Distributed task and resource scheduling |
| veRL | RL algorithms and training infrastructure |
| vLLM | Model generation service |
| DeepSpeed | Multi-GPU SFT |
| LMCache | Inference caching support |
| Simulator / perception service | Environment execution and perception tools |

**Teaching pseudocode.** Emphasizes collecting complete episodes before group comparison and token optimization, not official training code.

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

Records need episode ID, task/seed, generated tokens, images/feedback, masks, old log probabilities, policy version and reward. General asynchronous designs are in Chapter 20; distributed execution alone does not establish a particular asynchronous algorithm in Fast-RUA. The training entry is `rl/scripts/run_rl_libero.sh`; consult RL documentation for multi-node settings. Configure SAM 3 service, checkpoint, simulator, working directory, GPUs and scheduling first. References: [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F10](https://github.com/roboterax/Fast-RUA/blob/main/rl/README.md) [F11](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/agent_loop) [F12](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/sim).

<a id="agents-chapter-41"></a>
### 41. Contributions of harness, SFT and RL

#### Experiments first ask: improve the harness or train the model?
When reading the ablation table below, do not look only at the final 50.8% success rate. First compare the original interface and 3D harness to understand the contribution of specialized geometry and control tools. Then compare the base and SFT models on the same harness to understand expert data. Finally compare SFT with SFT+RL to understand the additional benefit of online interaction training.

This suggests a general experimental procedure: fix the model while evaluating harness changes, fix the harness while evaluating model changes, then test their combination. Training curves in the optimized environment and unseen-task tests of generalization must be reported separately. Absolute values from different projects do not form a fair leaderboard.

#### How to read ablations
The Fast-RUA paper reports the following on RoboLab-120, held out from the principal SFT/RL environments (same task set; see paper §4 for protocols).

| Configuration | Success rate |
|---|---:|
| Base, original interface | 5.4% |
| Base + 3D harness | 20.0% |
| Harness + SFT | 42.1% |
| Harness + direct RL | 45.0% |
| Harness + SFT + RL | 50.8% |

The 3D harness alone improves the base model. SFT then adds 22.1 percentage points, and subsequent RL adds 8.7 points. These are stage differences in a particular evaluation, not guaranteed gains in other environments. The LIBERO training curve reaches 88.76% after 30 updates, around 10 hours and 650 GPU-hours; this is the reported RL-stage cost, not total development cost or held-out test accuracy. [F16](https://arxiv.org/html/2612.06021v1)

#### Complementary evidence from HexaShell
In a paired RoboDojo perception ablation, HexaShell reports 67.8% with its full system versus 40.2% with pictures alone. Updated HexaModel uses 10,698 successful traces. Without skills, its base model scores 13.1%, 5.3% and 43.2% on RoboDojo, RoboCasa365 and RoboTwin 2.0 respectively; joint SFT yields 35.7%, 20.4% and 69.2%. [H12](https://github.com/HexaFuture/HexaShell)

These results illustrate complementary engineering and learning improvements: provide tools and geometry, then learn better decisions. Absolute rates cannot rank the two projects because models, tools, tasks and protocols differ. Use paired evaluations with fixed tasks and budgets; measure general VQA, recovery, latency and safety; record seeds and uncertainty.

**Stage checkpoint.** Explain data flow across Fast-RUA expert data, SFT templates, VQA loss, RL environments, group filtering, token masks and the training cluster. Distinguish training curves from held-out results.

<a id="agents-references"></a>
## Source references and further reading

<a id="agents-references-hexashell"></a>

### Embodied systems: HexaShell

- [H12](https://github.com/HexaFuture/HexaShell) HexaShell: project and HexaModel updates.

<a id="agents-references-fast-rua"></a>

### Embodied training and deployment: Fast-RUA

- [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) Fast-RUA: overview.
- [F7](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/benches) Fast-RUA: simulation adapters.
- [F8](https://github.com/roboterax/Fast-RUA/blob/main/sft/README.md) Fast-RUA: SFT documentation.
- [F9](https://github.com/roboterax/Fast-RUA/blob/main/sft/scripts/export_episodes_to_sft.py) Fast-RUA: data export script.
- [F10](https://github.com/roboterax/Fast-RUA/blob/main/rl/README.md) Fast-RUA: RL documentation.
- [F11](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/agent_loop) Fast-RUA: agent loop.
- [F12](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/sim) Fast-RUA: simulation and communication.
- [F16](https://arxiv.org/html/2612.06021v1) Fast-RUA: paper.
- [F17](https://roboterax.github.io/Fast-RUA/) Fast-RUA: project page.
