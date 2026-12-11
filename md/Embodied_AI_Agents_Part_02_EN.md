---
subtitle: "From general agents to trainable robot-use agents"
date: "2026-12-11"
---

# Embodied AI Agents, Part II: General Agent Training

**From general agents to trainable robot-use agents**

**2026-12-11 · Fifth edition, modular revision**

[Course repository](https://github.com/zengxiong111/Foundation_of_Embodied_AI) · [中文](Embodied_AI_Agents_Part_02_ZH.md) · [PDF](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_Part_02_EN.pdf) · [Original notes](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_EN.pdf)

Original authors: Xiong Zeng and contributors · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Adapted from the fifth edition (2026-12-10), retaining chapter numbers and adding brief conceptual bridges.

[Embodied Agents course map](https://github.com/zengxiong111/Foundation_of_Embodied_AI/blob/main/syllabus/COURSE_MAP_EN.md#embodied-agents) · [Previous lecture 20](Embodied_AI_Agents_Part_01_EN.md) · [Next lecture 22](Embodied_AI_Agents_Part_03_EN.md)

## Contents

- [Part II. General Agent Training](#agents-part-ii)
  - [12. Agent sequential decision formulation](#agents-chapter-12)
  - [13. Agent trajectories and training data](#agents-chapter-13)
  - [14. Supervised fine-tuning and loss masking](#agents-chapter-14)
  - [15. LoRA and parameter-efficient fine-tuning](#agents-chapter-15)
  - [16. Offline and on-policy distillation](#agents-chapter-16)
  - [17. Reinforcement learning and policy gradients](#agents-chapter-17)
  - [18. GRPO: from group comparison to policy updates](#agents-chapter-18)
  - [19. Multi-turn agent reinforcement learning](#agents-chapter-19)
  - [20. Harness-based training and parallel rollouts](#agents-chapter-20)
- [Source references and further reading](#agents-references)
  - [General agents and training](#agents-references-general)

| Item | Details |
|---|---|
| Topic | General Agent Training |
| Lecture | 21 |
| Chapters | 12–20 |
| Revision date | 2026-12-11 |
| License | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · Xiong Zeng and contributors |

<a id="agents-part-ii"></a>
## Part II. General Agent Training

<a id="agents-chapter-12"></a>
### 12. Agent sequential decision formulation

Part I explained how to run an agent; this part explains how to improve its model. Sequential decision theory provides a common language for the different training signals in supervised learning, distillation and reinforcement learning.

#### From the earlier agent loop to a policy
Do not initially equate an RL action with a robot joint torque. For a general agent, an action can be `read_stock("A")`, the environment state is the true inventory, an observation is a number actually returned by a tool, and the policy is the LLM that selects what to generate next. If only A's count of 3 is known, whether to query B is a policy decision.

| RL concept | Agent counterpart |
|---|---|
| State | True external state, possibly hidden from model |
| Observation | Information returned by tools |
| History | Task, prior decisions and feedback |
| Policy | LLM generating actions from history |
| Action | Generated code or call |
| Reward | Task result computed by an independent verifier |

At the environment level, one action may be an entire code cell. At the model level, it is a sequence of tokens. This relationship explains why SFT and GRPO optimize token probabilities.

#### Tasks, states, observations and actions
Model the agent as a partially observable sequential decision system. Task $\ell$ specifies the goal; $s_k$ is the true environment state, $o_k$ the observation, $h_k$ the task/history representation, $a_k$ the generated action, and $r_k$ the reward. The model is policy $\pi_\theta$; the harness determines permitted actions and visible feedback. In general,

$$a_k\sim\pi_\theta(\cdot\mid h_k,\ell),\quad s_{k+1}\sim P(\cdot\mid s_k,a_k),$$
$$o_{k+1}\sim O(\cdot\mid s_{k+1},a_k),\quad
h_{k+1}=\operatorname{Update}(h_k,a_k,o_{k+1}).$$

For example, the agent observes stock returned by its query tool, not the full database. A checker may read the full database to compute rewards without exposing it to the model. Define the action generated in turn $k$ as $a_k=(w_{k,1},\dots,w_{k,L_k})$. Then

$$\pi_\theta(a_k\mid h_k,\ell)=
\prod_{j=1}^{L_k}p_\theta(w_{k,j}\mid h_k,\ell,w_{k,<j}).$$

#### Two kinds of variables for improving agents
Let $\theta$ denote model parameters and $\phi$ harness design (tools, prompts, observations, control and evaluation contracts). The overall objective can be abstracted as

$$J(\theta,\phi)=\mathbb E_{\tau\sim p_{\theta,\phi}}[R(\tau)].$$

Improving $\phi$ with fixed model weights is harness engineering; optimizing $\theta$ with fixed main execution contracts is model post-training. Joint optimization can alternate engineering changes and gradient updates; $\phi$ need not be differentiable. Establish stable execution and evaluation baselines before training. References: [C5](https://huggingface.co/learn/training-agents-course/unit0/introduction) [C13](https://huggingface.co/docs/trl/grpo_trainer).

<a id="agents-chapter-13"></a>
### 13. Agent trajectories and training data

#### How does one trace become several training examples?
For example, a teacher first queries A, then B, and finally returns the correct answer. These three samples may come from the same episode, but their inputs must respect time order.

| Sample | Model input | Expert supervision target |
|---|---|---|
| 1 | User task | Query A |
| 2 | Task, query A, result 3 | Query B |
| 3 | Earlier history, query B, result 4 | Answer total 7 |

SFT can use turn-level samples or supervise selected assistant spans in a complete multi-turn sequence. Neither approach may reveal the current action's future tool result. One task trajectory is not necessarily one training example.

#### Traces and supervised samples
A complete trajectory is $\tau=(\ell,o_0,a_0,o_1,a_1,\ldots,a_T)$. Ordinary SFT samples may contain only questions and answers; agent data records actual execution results. A dataset contains independent episodes. The input for each action contains only history available before that action; later tool results must not be included prematurely.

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

#### Data generation and filtering
Human demonstrations, strong-model executions, real task histories, successful and recovery trajectories can all support training. The teacher generates actions, tools actually execute them, and a checker verifies tasks; the teacher must not invent observations. Preserve task, environment configuration, model version and failure reasons. Remove malformed, unauthorized or leaked data. Split by episode or task family so adjacent turns do not cross splits.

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

References: [C5](https://huggingface.co/learn/training-agents-course/unit0/introduction) [C10](https://huggingface.co/docs/trl/sft_trainer).

<a id="agents-chapter-14"></a>
### 14. Supervised fine-tuning and loss masking

The expert trajectories in Chapter 13 record actions in their contexts. SFT converts them into token-level supervision without requiring the student to execute the task again at every training step.

#### SFT learns what to do given what the model has seen
Suppose a teacher queries B when inventory A is insufficient. The student need not access the database during each training iteration. It reads the recorded history and learns to generate the teacher's next action. This is the behavior-cloning idea from imitation learning.

```mermaid
flowchart LR
A[Expert task execution] --> B[Verified trace]
B --> C[Context and target action]
C --> D[SFT loss]
D --> E[Updated student]
```

Cross-entropy penalizes low probability for the correct label. If the probability of one correct action token rises from 0.2 to 0.8, its negative log-probability decreases from about 1.61 to 0.22. Real training averages over supervised tokens and updates parameters by backpropagation. The loss mask selects positions contributing to the loss; it does not remove tool feedback from the input.

SFT is imitation learning: maximize expert-output probability given the context that the expert observed. For a sequence $w_1,\ldots,w_L$, set $m_j=1$ for supervised assistant tokens and zero otherwise. A typical masked cross-entropy is

$$\mathcal L_{\mathrm{SFT}}=-\frac{1}{\sum_j m_j}
\sum_{j=1}^{L}m_j\log p_\theta(w_j\mid w_{<j}).$$

| Token source | Directly included in loss? |
|---|---|
| System / user | No |
| Target assistant code and answer | Yes |
| Tool results and errors | No |

Tool feedback is excluded from the direct loss but remains conditioning input for subsequent generation. Do not teach the model to fabricate tool outputs. Templates must map role spans to shifted autoregressive labels correctly; padding and historical assistant spans not intended for supervision also require masking.

**Runnable Python:** set five hypothetical negative log probabilities; the first three are inputs and the last two are targets.

```python
nll = [0.1, 0.2, 0.3, 1.0, 0.6]
mask = [0, 0, 0, 1, 1]
loss = sum(x*m for x, m in zip(nll, mask)) / sum(mask)
assert abs(loss - 0.8) < 1e-9
```

SFT excels at call syntax, tool choice, standard procedures and demonstrated recovery. If a student takes a different action, however, it may visit states the expert never encountered (distribution shift). Evaluate complete episodes rather than training loss alone. References: [C5](https://huggingface.co/learn/training-agents-course/unit0/introduction) [C10](https://huggingface.co/docs/trl/sft_trainer).

<a id="agents-chapter-15"></a>
### 15. LoRA and parameter-efficient fine-tuning

#### LoRA determines how parameters change, not what data to learn from
SFT defines a supervision objective; LoRA defines which matrix parameters are trainable. These are orthogonal choices. The same agent SFT dataset can be used for full fine-tuning or LoRA. LoRA adds the result of low-rank matrices A and B to the frozen original linear layer's output; training updates A and B rather than the original W.

```mermaid
flowchart LR
A[Input] --> B[Frozen W0]
A --> C[Trainable A]
C --> D[Trainable B]
B --> E[Add outputs]
D --> E
E --> F[Output]
```

Full fine-tuning updates most or all model parameters. LoRA freezes base weight $W_0\in\mathbb R^{d\times k}$ and learns a low-rank update:

$$W=W_0+\frac{\alpha}{r}BA,\qquad
B\in\mathbb R^{d\times r},\quad A\in\mathbb R^{r\times k}.$$

For $d=k=4096,r=16$, a full matrix contains 16,777,216 parameters; its two LoRA matrices contain 131,072, about 0.78%. This is a single-matrix calculation, not the overall memory reduction. Activations, optimizer state, quantization and sequence length also matter.

#### SFT entry point (requires TRL, PEFT and Datasets)
The following teaching template assumes model-compatible `messages` JSONL, a chat template that supports assistant masks, and trainable linear layers. Verify library versions, masks and data. It has not been run as a full GPU experiment.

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

Verify templates, labels and evaluation on a small model before scaling. LoRA is a parameterization method, not an agent-specific algorithm; this example is not Fast-RUA's actual training configuration. References: [C10](https://huggingface.co/docs/trl/sft_trainer) [C11](https://huggingface.co/docs/peft/conceptual_guides/lora).

<a id="agents-chapter-16"></a>
### 16. Offline and on-policy distillation

#### Why distinguish offline and on-policy distillation?
A teacher may always query warehouse A correctly. The student, however, may mistakenly query a nonexistent warehouse C at test time. Offline expert demonstrations contain no such context, so recovery may be unfamiliar. In on-policy distillation, the student first attempts the task and the teacher supervises the actual error context, for example by suggesting that it inspect valid warehouses. This more directly covers contexts induced by the student's own policy.

| Method | Who generates contexts? | Learning signal |
|---|---|---|
| SFT / offline hard-label distillation | Expert or teacher | Expert outputs |
| Soft-label distillation | Offline or online sampling | Teacher distribution |
| On-policy distillation | Current student | Teacher supervision on visited contexts |
| Online RL | Current student | Environment reward |

These categories can overlap: offline distillation can use hard or soft labels, and on-policy distillation is not restricted to one KL direction.

#### Offline distillation
A teacher generates trajectories beforehand; the student imitates its outputs. If generated tokens are used as hard labels, sequence-level distillation can be implemented with SFT. When full teacher probabilities and aligned vocabularies/contexts are available, soft-label distillation can use, for example,

$$\mathcal L_{\mathrm{KD}}=D_{\mathrm{KL}}(p_T\Vert p_\theta).$$

Suppose the teacher assigns probabilities (0.8,0.15,0.05) to Search, Read and Finish; the student assigns (0.3,0.4,0.3). A hard label only selects Search; soft labels also convey relative confidence in alternatives. Actual LLM distillation typically computes distances over token distributions, not tool classes directly.

#### On-policy distillation
Let the student execute its own tasks, then obtain teacher supervision on contexts actually visited by the student. This reduces mismatch between offline training and deployment distributions. A simplified objective is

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

Here $d_{\pi_\theta}$ is the context distribution induced by the student. Implementations may use reverse KL, mixed objectives or other treatments, and generally separate sampling from gradient computation. Distillation depends on teacher supervision, not environment-reward-driven RL. References: [C5](https://huggingface.co/learn/training-agents-course/unit0/introduction) [C12](https://huggingface.co/docs/trl/main/distillation_trainer) (course extension).

<a id="agents-chapter-17"></a>
### 17. Reinforcement learning and policy gradients

Unlike supervised learning, reinforcement learning does not require an expert label for every step; it updates the policy using execution outcomes and rewards.

#### How can a model learn without a prescribed correct action?
Suppose we train a coding agent on programming exercises. SFT requires reference solutions. RL can let the model generate different programs and then execute tests. A program passing all tests receives 1, one passing half receives 0.5, and one passing none receives 0. The model can improve without being told each line of a reference solution.

```mermaid
flowchart LR
A[Programming task] --> B[Current policy]
B --> C[Generated code]
C --> D[Execute tests]
D --> E[Reward]
E --> F[Policy update]
F --> B
```

The intuition of policy gradient is to increase action probabilities for high-reward trajectories and decrease them for trajectories below a baseline. This is done through gradients, not by manually editing a tool probability. The learning signal comes from independent tests, not from the model's claim that it passed.

SFT needs demonstrations, whereas RL may learn solely from execution outcomes. For a verifiable coding task, run tests and use the passing fraction as reward; each code line need not be labeled. RL with verifiable rewards (RLVR) uses verifiable outcomes as its learning signal. The objective is

$$J(\theta)=\mathbb E_{\tau\sim\pi_\theta}
\left[\sum_{k=0}^{T}\gamma^k r_k\right].$$

For terminal-only rewards, set $J(\theta)=\mathbb E[R(\tau)]$. If environment transitions do not directly depend on model parameters, the log-derivative trick gives

$$\nabla_\theta J(\theta)=\mathbb E\left[
R(\tau)\sum_{k=0}^{T}\nabla_\theta\log\pi_\theta(a_k\mid h_k,\ell)\right].$$

An action-independent baseline can reduce variance, or one may use turn-wise estimated advantages $A_k$. For language models, action log probability sums generated-token log probabilities. Environment outputs are not sampled model actions and should not receive policy gradients.

**Intuition.** Suppose answering directly succeeds with probability 0.2, whereas querying a tool first succeeds with probability 0.8. Task reward tends to increase the latter behavior even without per-step human labels. If reward is misdefined, such as rewarding tool-call count instead of correctness, the model may optimize the wrong objective. Reference: [C13](https://huggingface.co/docs/trl/grpo_trainer).

<a id="agents-chapter-18"></a>
### 18. GRPO: from group comparison to policy updates

The policy gradient in Chapter 17 needs a measure of relative quality. GRPO estimates advantages using repeated attempts in a group, then combines them with current-to-old probability ratios. Advantages and ratios have different roles.

#### Understand the entire GRPO process with four trajectories
Given the same task, let the current model make four independent attempts, two successful and two unsuccessful. GRPO does not require a prescribed expert action; it uses the other responses in the group for relative comparison.

| Rollout | Terminal reward | Group mean | Normalized advantage (population SD) |
|---:|---:|---:|---:|
| 1 | 1 | 0.5 | +1 |
| 2 | 0 | 0.5 | -1 |
| 3 | 1 | 0.5 | +1 |
| 4 | 0 | 0.5 | -1 |

Three model-probability concepts must be distinguished: the old sampling policy generates trajectories, the current policy is being optimized, and the reference policy (if used) provides a KL constraint. First calculate advantages; then compare the current and old probabilities of the same token to determine the update. Advantage estimation alone is not the complete GRPO algorithm.

For a token in a successful trajectory, an old probability of 0.4 and a current probability of 0.44 give a ratio of 1.1. Raising the current probability to 0.52 gives 1.3. With a clipping range of 0.2 and positive advantage, the objective obtains no additional benefit from raising the ratio beyond 1.2. For negative advantage, excessively reducing the probability likewise stops improving the clipped objective. This explains why both advantage and probability ratio are needed, rather than simply classifying outputs by reward.

#### Group-relative advantages
Group Relative Policy Optimization samples $G$ responses or complete trajectories for the same task and compares their rewards. With reward $R_i$ for trajectory $i$, a common standardized advantage is

$$A_i=\frac{R_i-\bar R}{\sigma_R+\varepsilon},\qquad
\bar R=\frac1G\sum_iR_i.$$

**Runnable Python.** Use population standard deviation for illustration; implementations may use sample standard deviation or other normalization.

```python
from statistics import mean, pstdev
R = [1, 0, 1, 0]
mu, sigma = mean(R), pstdev(R)
A = [(r-mu)/(sigma+1e-8) for r in R]
print([round(a, 2) for a in A])  # [1.0,-1.0,1.0,-1.0]
```

If rewards within the group are identical (e.g., all succeed or all fail with binary rewards), group-relative advantages are zero. Unlike typical PPO with a separate critic, GRPO estimates relative advantages through group comparison and does not require a separately trained value network.

#### Probability ratios, clipping and KL
Denote the sampling policy by $\pi_{\theta_{\rm old}}$ and the policy being optimized by $\pi_\theta$. For generated token $j$ in trajectory $i$, $c_{i,j}$ contains preceding history and already generated tokens:

$$\rho_{i,j}=\frac{p_\theta(w_{i,j}\mid c_{i,j})}
{p_{\theta_{\rm old}}(w_{i,j}\mid c_{i,j})}.$$

Let $M_i$ be the set of generated tokens included in optimization. One typical token-level clipped GRPO loss is (instructional form; implementations vary):

$$\begin{aligned}
\mathcal L=-\frac1G\sum_{i=1}^G\frac1{|M_i|}\sum_{j\in M_i}
\big[&\min(\rho_{i,j} A_i,\,\operatorname{clip}(\rho_{i,j},1-\epsilon,1+\epsilon)A_i)\\
&-\beta D_{\rm KL}(p_\theta\Vert p_{\rm ref})_{i,j}\big].
\end{aligned}$$

The old policy supplies the sampling baseline; ratios measure probability changes; clipping suppresses overly large favorable updates; optional KL regularization limits deviation from a reference model. The old policy and fixed reference policy are different concepts. If $A=1$, $\rho=1.3$, and $\epsilon=0.2$, the clipped term is $\min(1.3,1.2)=1.2$. If $A=-1$ and $\rho=0.7$, it is $\min(-0.7,-0.8)=-0.8$. Clipping is not a strict global bound on parameter change.

#### Update procedure
Pin the sampling policy version; generate multiple trajectories per task; calculate rewards and group advantages; retain old log probabilities; backpropagate losses over model-generated tokens; use updated parameters for the next rollouts. Distinguish implementation-specific length normalization, KL estimation, importance sampling and group filtering. Reference: [C13](https://huggingface.co/docs/trl/grpo_trainer).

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
### 19. Multi-turn agent reinforcement learning

#### One rollout is not one model call
Consider a data analysis agent that lists files, reads a CSV, generates Python, encounters a column-name error, inspects columns, retries and submits an answer. This may require six model generations but constitutes one complete episode. If an independent verifier confirms the final answer, the terminal reward is 1.

| Turn | Model action | Environment feedback |
|---:|---|---|
| 1 | `list_files()` | `income.csv` |
| 2 | `read_csv(...)` | Columns and data |
| 3 | `run_python(...)` | `KeyError` |
| 4 | `inspect_columns()` | Correct column names |
| 5 | `run_python(...)` | Mean income 8500 |
| 6 | `submit_answer(8500)` | Verified |

In ordinary single-turn RL, a reward usually corresponds to one completion. In multi-turn agent RL, it may correspond to several model outputs separated by environment feedback. Tool results come from the environment and must not contribute policy gradients like generated actions. Error recovery can be part of a successful trajectory.

#### Single-turn generation vs multi-turn interaction
Single-turn RL evaluates after one generation. Multi-turn agent RL alternates model, harness and environment execution; each episode contains multiple generations and tool results. The environment should expose resettable state, an independent checker, bounded budgets and reproducible task configurations.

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

**Runnable Python:** a minimal training environment (no language model), illustrating reset, step and reward.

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

#### Terminal rewards and credit assignment
A trajectory may call a wrong tool, recover, and succeed with terminal reward one. Assigning the same advantage to the entire trajectory does not automatically identify the faulty action. This is the credit assignment problem. Task rewards, invalid-call penalties and time costs may be combined, e.g. $R=R_{\rm success}-\lambda_1 n_{\rm tool}-\lambda_2 n_{\rm invalid}$; excessive penalties can induce premature termination. Safety constraints must be enforced by the runtime, not reward alone.

TRL environment interfaces (including `environment_factory` or OpenEnv integration) can organize tools and environments; signatures vary by version. References: [C13](https://huggingface.co/docs/trl/grpo_trainer) [C14](https://huggingface.co/docs/trl/openenv) (course extension).

<a id="agents-chapter-20"></a>
### 20. Harness-based training and parallel rollouts

#### How does a runnable agent become a trainable agent?
Suppose one agent can already analyze a CSV. Online RL requires multiple independent task environments, records of each generated token and its sampling log-probability, and training batches built after independent checkers return rewards. Keeping only the final user-visible answer cannot reconstruct the information required for multi-turn GRPO.

| System | Main responsibility |
|---|---|
| Agent harness | Run one task |
| Rollout manager | Organize independent trajectories |
| Inference server | Batch model generation |
| RL trainer | Update parameters from trajectories and rewards |

Two rollouts must not modify the same working copy of a CSV, for example, because one agent's actions would change the other's environment and make rewards difficult to interpret. Independent sandboxes and resets are among the engineering requirements for correct training.

#### From a deployable to a trainable harness
When training and deployment use different prompts, tools, feedback and state management, models may fail to adapt to the deployed distribution. Harness-based training aligns the main contracts while providing reproducible reset, independent rewards, trainable token records and parallel isolation. A harness that executes tasks is not automatically trainable.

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

| Rollout field | Purpose |
|---|---|
| Task / seed / episode ID | Reproduce tasks and groups |
| Context and generated token IDs | Reconstruct training inputs and actions |
| Observation / images | Conditioning context |
| Model-token mask | Exclude environment tokens |
| Old log probabilities | Old/new policy ratios |
| Reward / termination | Advantages, evaluation and filtering |
| Policy version | Model synchronization and policy lag |

A rollout manager allocates tasks and workers; an inference server batches generation; each worker holds isolated environment and Python-session state; a trainer reads trajectories, computes losses and updates weights. Synchronous training waits for a batch before updating. Asynchronous training can overlap inference and updates, but introduces stale policy samples, lag and synchronization issues requiring version tracking, filtering or suitable correction. Asynchrony does not eliminate the need for consistent sampling probabilities.

#### When is training necessary?
If a frozen model already satisfies success, latency and cost requirements, training may be unnecessary. Otherwise, fix obvious interface problems first and establish a baseline. SFT improves syntax and basic decisions; distillation transfers teacher competence; RL optimizes verifiable task reward. The three methods need not all be applied in a fixed order.

**Stage checkpoint.** Construct masked supervised samples from traces, explain differences among SFT, distillation and RL, derive GRPO ratios and group advantages, and draw multi-turn rollout/trainer data flow. References: [C5](https://huggingface.co/learn/training-agents-course/unit0/introduction) [C13](https://huggingface.co/docs/trl/grpo_trainer) [C15](https://huggingface.co/docs/trl/async_grpo_trainer) (parallel and asynchronous topics are extensions).

<a id="agents-references"></a>
## Source references and further reading

<a id="agents-references-general"></a>

### General agents and training

- [C5](https://huggingface.co/learn/training-agents-course/unit0/introduction) HF Training Agents Course.
- [C10](https://huggingface.co/docs/trl/sft_trainer) TRL: SFTTrainer.
- [C11](https://huggingface.co/docs/peft/conceptual_guides/lora) PEFT: LoRA.
- [C12](https://huggingface.co/docs/trl/main/distillation_trainer) TRL: distillation.
- [C13](https://huggingface.co/docs/trl/grpo_trainer) TRL: GRPO.
- [C14](https://huggingface.co/docs/trl/openenv) TRL: OpenEnv.
- [C15](https://huggingface.co/docs/trl/async_grpo_trainer) TRL: async GRPO.
