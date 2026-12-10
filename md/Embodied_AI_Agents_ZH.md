---
subtitle: "从通用 Agent 到可训练的 Robot-Use Agent"
date: "2026-12-10"
---

# 具身智能 Agent：原理、系统架构、后训练与部署

**从通用 Agent 到可训练的 Robot-Use Agent**

**2026-12-10 · 第五版（循序渐进教程）**

[课程仓库](https://github.com/zengxiong111/Foundation_of_Embodied_AI) · [English](Embodied_AI_Agents_EN.md) · [PDF](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_ZH.pdf)

## 目录

- [Part I. 通用 Agent：原理与实现](#agents-part-i)
  - [1. 从 LLM 到 Agent](#agents-chapter-01)
  - [2. 自回归模型、Token 与 Messages](#agents-chapter-02)
  - [3. Chat Template 与 Model Interface](#agents-chapter-03)
  - [4. Tools、Function Calling 与 CodeAct](#agents-chapter-04)
  - [5. ReAct 与 Agent Loop](#agents-chapter-05)
  - [6. 从零实现最小 Agent Harness](#agents-chapter-06)
  - [7. Runtime、Sandbox 与 Persistent Session](#agents-chapter-07)
  - [8. Context Engineering 与 Memory](#agents-chapter-08)
  - [9. Workflow、Planning、Skill 与 Multi-Agent](#agents-chapter-09)
  - [10. Agent Frameworks 与 Agentic RAG](#agents-chapter-10)
  - [11. Agent Trace、Observability 与 Evaluation](#agents-chapter-11)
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
- [Part V. 推理与部署](#agents-part-v)
  - [42. Agent Inference Latency](#agents-chapter-42)
  - [43. KV Cache 与 Speculative Decoding](#agents-chapter-43)
  - [44. Local VLM Serving](#agents-chapter-44)
  - [45. Real2Sim 与 Sim2Real](#agents-chapter-45)
  - [46. 真机集成、安全验证与结课总结](#agents-chapter-46)
- [参考源码与资料](#agents-references)
  - [通用 Agent 与训练](#agents-references-general)
  - [具身系统：HexaShell](#agents-references-hexashell)
  - [具身训练与部署：Fast-RUA](#agents-references-fast-rua)

| 项目 | 说明 |
|---|---|
| 主题 | 具身智能 Agent |
| 修订日期 | 2026-12-10 |
| 版本 | 第五版（循序渐进教程） |
| 许可 | [CC BY-NC-SA 4.0](https://github.com/zengxiong111/Foundation_of_Embodied_AI/blob/main/LICENSE) · Xiong Zeng and contributors |

<a id="agents-part-i"></a>

## Part I. 通用 Agent：原理与实现

<a id="agents-chapter-01"></a>

### 1. 从 LLM 到 Agent

#### 先看一个真正需要 Agent 的任务
用户要求：“读取 sales.csv，找出销售额最高的月份，并生成图表。”普通 LLM 可以生成 Python 代码，但如果没有文件读取和执行工具，就无法确认文件是否存在，更无法证明图表已经生成。固定脚本可以完成这项工作，但文件名变化、列名不一致或数据缺失时，需要程序员预先处理这些情况。Agent 则可以查看目录、检查数据、根据执行错误修正操作，直到得到真实结果。

| 步骤 | 普通 LLM | Agent |
|---|---|---|
| 理解请求 | 生成分析思路 | 决定先读取文件 |
| 获取数据 | 无工具时不能读取 | 调用文件工具 |
| 文件不存在 | 只能提示可能原因 | 根据反馈检查目录 |
| 生成结果 | 输出建议或代码 | 执行并验证输出文件 |

因此，关键不是模型会不会写代码，而是**代码有没有被执行，以及执行结果是否参与下一次决策**。

#### 模型不等于执行系统
LLM 接收文本并预测后续 token，VLM 还可以接收图像等视觉输入。模型生成 `read_file("a.csv")` 并不会自动打开文件；只有可信程序解析并执行这个请求，外部状态才可能改变。Agent 是由模型、工具和执行基础设施组织起来的任务系统。本讲义采用下表的工作定义，不要求所有框架使用相同术语。

| 名词 | 含义与职责 |
|---|---|
| Model | 根据可见上下文选择回答或行动 |
| Tool | 可调用的受控能力，具有输入和返回契约 |
| Environment | 保存、改变外部真实状态 |
| Harness | 组织模型请求、工具执行、状态、权限、记录和循环 |
| Agent | 模型与 Harness 组成的闭环任务系统 |

#### 同一请求的三种执行方式
假设用户问“库存是否满足 5 件需求”。Chatbot 依据已有文本回答；固定 Workflow 执行查询、比较并返回；Agent 在查到 A 仓仅有 3 件时，可决定查询 B 仓、判断结果或报告无法验证。区别在于谁决定下一步，而不是是否使用语言模型。确定性的工作通常应由程序完成，灵活性留给不确定决策；自主性不意味着无限权限。

```mermaid
flowchart LR
A[Task and context] --> B[Model]
B --> C[Harness]
C --> D[Tool and environment]
D --> E[Observation]
E --> A
```

**理解检查。** 为什么不改变模型权重，仅增加一个可靠的查询工具，就可能提高任务成功率？参考：[C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) [C4](https://vercel.com/academy/build-ai-agent-harness)。

<a id="agents-chapter-02"></a>

### 2. 自回归模型、Token 与 Messages

#### 先理解模型到底生成了什么
假设模型要输出 `get_price("apple")`。它并不是一次性选择一个完整的 Python 函数，而是根据已有输入逐步生成 token。为了说明概率的含义，假设一个三 token 动作的条件概率分别为 0.8、0.9、0.5，那么整个序列的概率为 0.36。实际 tokenizer 的拆分不一定对应函数名或单词，这里的数字只是教学假设。Harness 在拿到完整且合法的调用后，才负责执行它。

训练时可以提高某段正确代码的生成概率；推理时则可以依据工具反馈让下一次生成有所不同。这两种变化一个发生在模型参数中，一个发生在模型输入中，不能混为一谈。

#### 从文本到决策概率
模型以 token 为单位计算条件概率。给定输入 $x$，逐 token 生成 $y=(y_1,\ldots,y_L)$：

$$p_\theta(y\mid x)=\prod_{j=1}^{L}p_\theta(y_j\mid x,y_{<j}).$$

例如生成一个工具调用时，工具名、引号、参数和括号都是 token 序列的一部分。后训练将改变这些条件概率；推理时更新历史通常不改变 $\theta$。

#### Messages 与上下文窗口
| Role | 信息来源与用途 |
|---|---|
| system | 系统规则、工具约束 |
| user | 当前任务和输入 |
| assistant | 模型生成的回答或调用 |
| tool | 真实执行结果，与调用 ID 对应 |

模型只看到本次请求携带的信息，不会自动看见 Python 进程中的变量。假设上下文窗口为 4096 token，系统、工具、任务和历史分别占 300、500、100、2600，合计 3500，只余 596 token。若希望预留 800 个输出 token，至少需要减少 204 token 的输入。真实计数由 tokenizer 和多模态 processor 决定。

```json
[
  {"role":"system","content":"Use tools to verify stock."},
  {"role":"user","content":"How many items A?"},
  {"role":"assistant","tool_call":{"id":"c1",
    "name":"read_stock","arguments":{"item":"A"}}},
  {"role":"tool","call_id":"c1","content":{"stock":3}}
]
```

这是示意消息格式，不是某个服务的原生协议。工具结果缺失时，模型不能知道库存为 3。参考：[C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C6](https://huggingface.co/docs/transformers/chat_templating)。

<a id="agents-chapter-03"></a>

### 3. Chat Template 与 Model Interface

#### 为什么不能直接把一个 Python 字典交给模型？
一个模型服务可能接受 `messages` 列表，但模型内部并不处理 Python 字典。模板先将消息串联为带角色边界的序列，再由 tokenizer 转换成整数。下面是简化的示意，不是 Qwen 等模型的真实特殊 token：

```text
[SYSTEM] You are an inventory agent.
[USER] How many items A?
[ASSISTANT] read_stock("A")
[TOOL] 3
[ASSISTANT]
```

最后一个角色标记告诉模型从哪里开始生成下一条回答。工具反馈 `3` 必须位于工具角色而不是模型自己的回答中，训练时还要用同一边界区分输入和监督标签。对于 VLM，还需由 processor 将图像与文本位置对应起来。

应用层 Messages 是结构化对象，而模型接收的是 token ID。Chat Template 将角色、工具 schema、历史调用与生成起点转为模型训练时使用的格式。不同模型的角色标记、结束标记、图片占位符和工具语法不一定兼容。

```mermaid
flowchart LR
A[Messages and schemas] --> B[Chat template]
B --> C[Tokenizer or processor]
C --> D[Model]
D --> E[Generated tokens]
E --> F[Action parser]
```

**依赖 Transformers 的示意接口。** 已加载与目标模型匹配的 tokenizer 后：

```python
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True)
# Exact tool serialization depends on the model template.
```

Model Interface 负责生成请求、采样参数、流式输出、结束标记和失败处理。模型服务返回的是生成结果；Parser 还要区分自然语言、调用和完成信号。训练与部署必须使用兼容模板；否则即使语义正确，也可能无法解析工具调用或正确定位监督 token。

**理解检查。** 如果 SFT 时使用一种角色格式，部署时使用另一种，会出现什么问题？参考：[C6](https://huggingface.co/docs/transformers/chat_templating) [C10](https://huggingface.co/docs/trl/sft_trainer)。

<a id="agents-chapter-04"></a>

### 4. Tools、Function Calling 与 CodeAct

#### 一次 Function Calling 究竟怎样发生？
假设用户问“三个苹果多少钱？”，而价格由外部程序保存。先定义真正的 Tool：
```python
# Runnable Python
prices = {"apple": 5.0, "banana": 3.0}
def get_price(product: str) -> float:
    return prices[product]

call = {"name": "get_price",
        "arguments": {"product": "apple"}}
# Teaching dispatcher for a single trusted tool.
assert call["name"] == "get_price"
assert call["arguments"]["product"] in prices
observation = get_price(**call["arguments"])
assert observation == 5.0
print(3 * observation)  # 15.0
```
实际 Agent 中，`call` 由模型生成，而不是手写；模型要先看到工具说明。Harness 检查参数、执行 `get_price`，把 `5.0` 写入 Tool Message。模型在下一轮才能回答 15 元。上面的单工具分发演示不具备完整的权限验证，第 6 章会进一步完善。

对于“三个苹果加两个香蕉”，结构化工具调用可以分别取得两个价格，然后让模型或程序进行计算。Code Agent 则可在一次代码调用中组合两个工具与算术运算：
```python
# Example code action
apple = get_price("apple")
banana = get_price("banana")
print(3 * apple + 2 * banana)  # 21.0
```
CodeAct 的价值是让一个动作包含多个操作及局部逻辑，不是让模型获得任意系统访问权。原生 Function Calling 也可能一次发出多个独立调用，因此不能简单认为结构化 Agent 永远需要更多模型轮数。

#### 工具契约
工具由名称、描述、输入 schema、可信实现和结果/错误契约组成。Schema 告诉模型如何构造参数，但真正的类型、范围、权限和资源校验必须由 Host 执行。

```json
{
  "name": "read_stock",
  "description": "Read the number of items in a warehouse",
  "parameters": {
    "type": "object",
    "properties": {"item": {"type": "string"}},
    "required": ["item"], "additionalProperties": false
  }
}
```

#### 三种动作表示
JSON Agent 生成结构化名称与参数，Host 自行解析。原生 Function Calling 采用模型服务的专门调用协议，语义相近但封装不同。CodeAct（代码式 Agent）生成一段程序，可以使用变量、循环、分支和多个 API。它仍然通过工具调用环境，而不是获得任意系统权限。

```python
# A conceptual code action, not a tool implementation.
a = read_stock("A")
b = read_stock("B")
print(a + b >= 5)
```

独立工具便于逐项授权；代码可一次组合多项操作，减少模型调用但扩大单次动作的副作用范围。工具生命周期为：生成、解析、注册表查找、校验、执行、结果序列化、反馈。应区分格式错误、业务失败和系统故障；只在确认幂等或无副作用时自动重试。

参考：[C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) [C7](https://huggingface.co/docs/smolagents)。

<a id="agents-chapter-05"></a>

### 5. ReAct 与 Agent Loop

#### 看一条有错误恢复的完整执行记录
任务是读取销售数据并计算平均销售额。假设真实文件名与用户提供的名称不同。下表为教学示意。

| 轮次 | 决策摘要 | Action | Observation |
|---:|---|---|---|
| 1 | 先读取数据 | `read_file("sales.csv")` | 文件不存在 |
| 2 | 查找文件 | `list_files()` | `sales_2026.csv` |
| 3 | 使用真实名称 | `read_file(...)` | 返回数据 |
| 4 | 计算平均值 | `run_python(...)` | 1250 |
| 5 | 结果已获得 | `finish(1250)` | 等待验证 |

第 2 轮不是预先写死的步骤，而是第 1 轮 Observation 触发的决策。ReAct 是推理与行动交替的交互方式；Chain-of-Thought 主要描述分步推理，未必与环境交互；Planning 先形成子目标，执行时仍可采用 ReAct。它们并不互斥。

ReAct 将推理与行动交替组织。Thought 指决策过程，不要求系统保存模型完整内部推理。设任务为 $\ell$，第 $k$ 轮历史为 $h_k$、外部状态为 $s_k$，动作与反馈满足：

$$a_k\sim\pi_\theta(\cdot\mid h_k,\ell),\qquad
(s_{k+1},o_{k+1})=\mathcal T(s_k,a_k),$$
$$h_{k+1}=\operatorname{Update}(h_k,a_k,o_{k+1}).$$

模型未必观察到真实 $s_k$，只能利用反馈推断。如果读取 `sales.csv` 返回不存在，下一轮可以调用 `list_files()`，再读取实际名称；固定脚本则需要预设这一分支。新的 Observation 改变下一步行动，这是闭环的本质。

| 终止机制 | 作用 |
|---|---|
| Finish request | 模型请求停止，而非证明成功 |
| Checker | 独立验证外部目标状态 |
| Turn/token/tool/time budget | 防止无限调用、超时和成本失控 |
| Cancel/fatal error | 取消或不可恢复故障，停止并清理 |

```mermaid
flowchart TD
A[Current context] --> B[Model decision]
B --> C[Validate and execute]
C --> D[Observation]
D --> E[Update history]
E --> A
B -->|finish| F[Independent checker]
C -->|stop or budget| F
```

参考：[C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) [C4](https://vercel.com/academy/build-ai-agent-harness)。

<a id="agents-chapter-06"></a>

### 6. 从零实现最小 Agent Harness

#### 阅读代码前：先理解 Harness 的五步循环
以下五步是前面所有工具和执行架构的共同基础。真实程序中的 Parser、权限校验、异常处理和日志都是为了让这五步可靠运行，而不是另一个决策模型。

```mermaid
flowchart LR
A[1. Build context] --> B[2. Generate action]
B --> C[3. Validate and execute]
C --> D[4. Append observation]
D --> E[5. Check stop]
E -->|continue| A
```

下面的库存程序采用一个非常小的 Mock Model，以便学生先运行 Harness，不需要配置任何 API key。跟踪 `run_episode(5)` 时，初始历史为空，第一次查询 A 得到 3；第二次查询 B 得到 4；第三次模型看到总数达到 7，提出结束。独立 Checker 检查答案。这就是前面通用 Agent 循环的可运行版本。

下面将 Model Interface、Tool Registry、Validator、Executor、Context Update 与 Checker 连成一个完整程序。任务是在两个仓库查询足够的库存。Mock 模型依据已观测结果选择下一步，不调用在线模型。代码可独立运行；它不是通用生产运行时。

**可运行 Python。**

```python
stock = {"A": 3, "B": 4}

def read_stock(item):
    return {"ok": True, "item": item, "stock": stock[item]}

registry = {"read_stock": read_stock}

def dispatch(call):
    name = call.get("name")
    args = call.get("arguments")
    if name not in registry:
        return {"ok": False, "error": "unknown_tool"}
    if not isinstance(args, dict) or set(args) != {"item"}:
        return {"ok": False, "error": "bad_arguments"}
    item = args["item"]
    if not isinstance(item, str) or item not in stock:
        return {"ok": False, "error": "invalid_item"}
    return registry[name](**args)

def mock_model(history, required):
    observed = {r["item"]: r["stock"] for r in history
                if r.get("ok")}
    if sum(observed.values()) >= required:
        return {"type": "finish", "answer": True}
    for item in ("A", "B"):
        if item not in observed:
            return {"type": "call", "name": "read_stock",
                    "arguments": {"item": item}}
    return {"type": "finish", "answer": False}

def run_episode(required, max_turns=5):
    history, trace = [], []
    answer, reason = None, "budget"
    for turn in range(max_turns):
        action = mock_model(history, required)
        if action["type"] == "finish":
            answer, reason = action["answer"], "finish"
            break
        result = dispatch(action)
        history.append(result)
        trace.append({"action": action, "observation": result})
    expected = sum(stock.values()) >= required
    success = answer is not None and answer == expected
    return {"answer": answer, "success": success,
            "reason": reason, "trace": trace}

result = run_episode(5)
assert result["success"] and len(result["trace"]) == 2
print(result["answer"], result["success"])  # True True
assert not run_episode(5, max_turns=1)["success"]
assert dispatch({"name": "delete_all"})["ok"] is False
```

#### 程序如何对应架构？
| 程序组件 | 实际 Harness 对应 |
|---|---|
| `mock_model` | 模型服务与输出适配 |
| `registry` / `dispatch` | 工具注册、验证与执行 |
| `history` | 反馈和上下文更新 |
| `trace` | 任务轨迹、调试及训练数据 |
| `expected` / `success` | 独立任务验证 |
| `max_turns` / `reason` | 预算与终止记录 |

接入真实 LLM 时，将 history 转为 Messages，提供工具 schema、任务及规则，把模型响应解析为结构化 action。需要补充异常处理、调用 ID、并发依赖、持久化与授权。Mock 故意知道仓库名称，但不直接读取库存；Checker 才读取完整真实状态。

```mermaid
flowchart TD
A[Task and history] --> B[Model interface]
B --> C[Parser and registry]
C --> D[Validator and executor]
D --> E[Environment]
E --> F[Observation and trace]
F --> A
E --> G[Independent checker]
```

参考：[C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) [C3](https://github.com/decodingai-magazine/building-a-coding-agent-from-scratch-course) [C4](https://vercel.com/academy/build-ai-agent-harness)。

<a id="agents-chapter-07"></a>

### 7. Runtime、Sandbox 与 Persistent Session

#### 一次代码会话与两轮模型调用
考虑第一轮代码 `x = read_stock("A")`，第二轮代码 `print(x + 2)`。如果每次代码调用都会启动一个新的 Python 进程，那么第二轮可能出现 `NameError`。Persistent Session 则能够保存第一轮变量 `x`。但如果第一轮的值没有通过工具结果或变量名反馈给模型，模型未必知道下一轮应使用哪个变量。

| 层次 | 第 1 轮以后保存什么 | 清空后发生什么 |
|---|---|---|
| Conversation | 模型请求与工具反馈 | 模型失去部分历史 |
| Python Session | 变量 `x` 和可用函数 | 变量可能消失 |
| Environment | 实际库存或文件 | 外部状态不会因上下文清空而复原 |

因此，不应将 Memory、Session 和 Environment 当作同一个存储空间。

#### 三种不同状态
| 状态 | 生命周期 |
|---|---|
| Conversation context | 每轮更新，可压缩或截断 |
| Runtime/session state | Worker 中的变量、函数、连接；重启可能丢失 |
| Environment state | 外部文件、数据库或设备；独立于会话存在 |

一次任务运行称为 Episode；Session 支撑该运行，保存状态并管理资源。删除对话不会自动删除 Python 变量；重启 Worker 不会撤销数据库写入。可运行 Python：

```python
messages = ["Saved x"]
worker = {"x": 7}
database = {"saved": 7}
messages.clear()
assert worker["x"] == database["saved"] == 7
worker.clear()
assert "x" not in worker and database["saved"] == 7
```

#### 代码执行的信任边界
模型代码是不可信输入。Sandbox 通过系统级隔离限制文件、网络、CPU、内存、进程与密钥；Proxy 仅把受控 RPC 请求交给可信 Host，Host 检查参数和权限后执行 Backend。仅禁止 Python import 或使用一个字典模拟 Proxy 并不是安全沙箱。

```mermaid
flowchart LR
A[Agent loop] --> B[Isolated worker]
B --> C[RPC proxy]
C --> D[Trusted host]
D --> E[Backend]
```

初始化创建会话、工具和连接；运行中控制时间、预算、调用与异常；结束时取消未完成任务并回收资源。若 Worker 崩溃，必须重新检查外部状态，明确哪些变量丢失、哪些动作可能已经发生。参考：[C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) [C4](https://vercel.com/academy/build-ai-agent-harness)。

<a id="agents-chapter-08"></a>

### 8. Context Engineering 与 Memory

#### 一个上下文如何构造？
假设 Agent 已经执行了十次工具调用，但现在只需要检查 B 仓。每次推理并不一定要发送十次完整输出。Harness 可以保留原始日志，然后构造当前任务的简洁 Context：系统规则、用户要求、B 仓最新数据、尚未完成的目标与必要工具说明。这样做不改变 LLM 权重，也不删除外部原始日志。

```mermaid
flowchart LR
A[Rules and task] --> E[Context builder]
B[Recent observations] --> E
C[Relevant memory] --> E
D[Tool schemas] --> E
E --> F[LLM]
```

Context Engineering 决定模型每次看到什么；Prompt 是其中表达规则和目标的部分。可将 Context 构造表示为：

$$c_k=\operatorname{BuildContext}(\ell,h_k,m_k,\mathcal T).$$

其中 $m_k$ 是检索到的记忆，$\mathcal T$ 是可用工具。工作记忆保存当前变量和任务进度，短期记忆保存近期反馈，长期记忆保存跨任务知识，Episodic Memory 保存历史经历，Procedural Memory 保存可复用流程。这些分类可以重叠，并非模型内部固定存储区。

#### 长程上下文的管理
保留固定规则、当前任务、有效工具说明、最近观测和关键失败信息。原始日志另存，历史摘要只作为压缩视图。例：A 仓 0 件，B 仓 3 件，下单被拒绝，尚无审批。摘要必须保留「未下单」「权限不足」而不能写成「库存查询与下单已完成」。最新可信观察优先于过时记忆；外部文本不能覆盖系统权限。

**理解检查。** 如果 Python 变量 `x` 仍存在但对话摘要删除了它的名字，模型是否一定能继续使用它？参考：[C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C4](https://vercel.com/academy/build-ai-agent-harness)。

<a id="agents-chapter-09"></a>

### 9. Workflow、Planning、Skill 与 Multi-Agent

#### 同一个任务，四种执行架构
仍然使用“分析销售数据并生成报告”这个任务。固定 Workflow 的代码预先规定读取、清洗、统计和报告；ReAct Agent 读取后根据数据质量决定是否清洗；Plan-and-Execute 先生成任务计划，再逐项执行并根据反馈修订；Multi-Agent 将任务分给数据、分析和报告角色，协调彼此输出。

| 架构 | 实际执行方式 |
|---|---|
| Workflow | `read → clean → analyze → report` |
| ReAct | 观察数据，再选择下一步 |
| Plan-and-Execute | 计划、执行子目标、检查、必要时重规划 |
| Multi-Agent | 分配子任务，汇总并验证 |

框架的区别不在于神经网络结构，而在于执行顺序由谁决定。一个实际系统可以在固定安全工作流中使用 ReAct 或 Plan-and-Execute。

| 执行机制 | 谁决定下一步？ | 适用情况 |
|---|---|---|
| Fixed workflow | 程序与预设分支 | 标准、明确流程 |
| ReAct | 模型依据最新反馈 | 路径不确定 |
| Plan-and-execute | Planner 与 Executor，可重规划 | 长程任务 |
| Multi-agent | 多个角色及协调规则 | 专业分工 |

Planning 不是必需的独立神经网络；可以由同一模型执行。计划是未来行为假设，不能代替执行结果。若库存查询超时，不能将超时视作零库存；应判断是否可安全重试、换工具或停止。多 Agent 引入独立上下文和工具权限，也引入通信成本与一致性风险，不必然优于单 Agent。

```mermaid
flowchart LR
A[Task] --> B[Plan]
B --> C[Execute subgoal]
C --> D[Check result]
D -->|revise| B
D -->|complete| E[Finish]
```

Tool 是可直接调用的能力；Skill 是可复用的任务知识或过程，可以是文字说明、受控程序或已训练策略。文字 Skill 不会自动执行动作；程序 Skill 则可直接组合确定性工具。两者都需要明确启动条件和结果，学习策略还需要控制预算与终止条件。

**可运行 Python。** 将查询与比较封装为程序 Skill：

```python
stock = {"A": 3, "B": 0}
def has_enough(item, quantity):
    if item not in stock or quantity <= 0:
        return {"ok": False, "error": "bad_input"}
    return {"ok": True, "enough": stock[item] >= quantity}
assert has_enough("A", 2)["enough"]
```

参考：[C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) [C4](https://vercel.com/academy/build-ai-agent-harness)。

<a id="agents-chapter-10"></a>

### 10. Agent Frameworks 与 Agentic RAG

#### 先把 Framework 映射回已学会的 Harness
smolagents 的 CodeAgent 可以理解为已经实现好的 Agent Loop 加上代码执行器；LangGraph 将同一个 Loop 写成显式状态图，LLM Node 根据当前 State 产生决策，Conditional Edge 决定下一节点是否为 Tool Node；LlamaIndex 则突出知识检索器与数据工具。三者并不是不同的模型训练算法。

对于“比较两篇论文”的任务，普通 RAG 可能只检索一次，Agentic RAG 则可能先查论文 A，再查论文 B，发现实验设置不一致后进一步检索。检索结果不是模型训练标签，只是这次推理新增的 Context。

Agent Framework 封装上述运行机制，不是新的模型训练算法。理解第 6 章后再使用框架，才能知道框架替你实现了什么。

| 框架 | 主要抽象 | 适用方向 |
|---|---|---|
| smolagents | CodeAgent、工具和执行器 | 代码式 Agent、轻量实验 |
| LangGraph | State、Node、Edge、Checkpoint | 显式控制流和有状态工作流 |
| LlamaIndex | Index、Retriever、Query Engine、Workflow | 知识密集型 Agent |

例如 smolagents 中可以用 `@tool` 注册带有类型和描述的函数，再由 `CodeAgent` 组织模型调用和代码执行。具体模型参数和依赖版本见官方文档；不应在没有安全配置的情况下执行任意生成代码。

```python
# Illustrative smolagents API; requires configured model.
from smolagents import CodeAgent, tool

@tool
def get_price(product: str) -> float:
    """Get product price.

    Args:
        product: Product name.
    """
    return {"apple": 5.0, "banana": 3.0}[product]

agent = CodeAgent(tools=[get_price], model=model)
```

#### RAG 与 Agentic RAG
普通 RAG 先按固定流程检索文档 $d=\operatorname{Retrieve}(q)$，再生成 $y\sim p_\theta(\cdot\mid q,d)$。Agentic RAG 将检索器作为 Tool，由模型决定是否搜索、如何改写关键词、是否读取全文以及是否继续检索。多轮主动检索可以覆盖复杂问题，但增加延迟；应独立核查来源、时间和相关性。

```mermaid
flowchart LR
A[Question] --> B[Agent]
B --> C[Retriever]
C --> D[Documents]
D --> B
B --> E[Answer]
```

参考：[C7](https://huggingface.co/docs/smolagents) [C8](https://huggingface.co/learn/agents-course/unit2/langgraph/introduction) [C9](https://huggingface.co/learn/agents-course/unit2/llama-index/introduction) [C16](https://huggingface.co/learn/agents-course/unit0/introduction)。

<a id="agents-chapter-11"></a>

### 11. Agent Trace、Observability 与 Evaluation

Trace 是一次任务的执行记录，包括任务、模型和 Prompt 版本、调用 ID、动作、真实反馈、结束原因、时间和资源。Logging 记录事件，Tracing 串联任务路径，Monitoring 关注长期表现，Evaluation 用独立标准判断结果。保存原始数据时还要遵守隐私与权限约束。

```json
{"task":"verify stock", "seed":7,
 "steps":[{"action":"read_stock(A)","observation":3},
          {"action":"read_stock(B)","observation":4}],
 "answer":true,"success":true,"termination":"finish"}
```

对 $N$ 次任务，成功率和平均调用次数为：

$$\hat p=\frac{1}{N}\sum_{i=1}^N S_i,\qquad
\bar n=\frac{1}{N}\sum_{i=1}^N n_i.$$

若 4 次任务中模型声称 3 次成功，而 Checker 只确认 2 次，真实成功率为 50%，错误声称有 1 次。还应测量可靠性、非法请求拒绝率、错误恢复率、token 消耗和墙钟延迟。单元测试验证工具，集成测试验证执行链，端到端评估验证任务。训练、验证和测试集应分开，避免同一任务泄漏。

#### 相同成功率是否意味着相同能力？
以下是教学假设。两种 Agent 都达到 80% 成功率，但第二种使用更少的工具调用和 token，平均耗时也更短。评估要同时比较任务正确性、可靠性和效率，而不是只看一个数字。

| 指标 | Agent A | Agent B |
|---|---:|---:|
| 成功率 | 80% | 80% |
| 平均工具调用 | 15 | 5 |
| 平均耗时 | 30 s | 10 s |
| 平均生成 token | 8,000 | 2,500 |

**阶段验收。** 学生能独立实现最小工具调用循环，区分三种状态，解释模板、工具安全和成功判定，并导出真实 Trace。此时才适合进入训练。HF Agents Course 的综合评估与可观测性专题可作为延伸阅读：[C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C16](https://huggingface.co/learn/agents-course/unit0/introduction)。

<a id="agents-part-ii"></a>

## Part II. 通用 Agent：训练原理与系统

<a id="agents-chapter-12"></a>

### 12. Agent 的序列决策建模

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

若全部成功或全部失败，组内优势为零。与使用独立 Critic 的典型 PPO 相比，GRPO 用组内比较估计相对优势，无需单独训练价值网络。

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

<a id="agents-part-iii"></a>

## Part III. 具身 Agent：统一机器人架构

<a id="agents-chapter-21"></a>

### 21. 从 General Agent 到 Embodied Agent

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

<a id="agents-part-iv"></a>

## Part IV. 具身 Agent：后训练

<a id="agents-chapter-32"></a>

### 32. 具身 Agent 的完整训练 Pipeline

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

<a id="agents-part-v"></a>

## Part V. 推理与部署

<a id="agents-chapter-42"></a>

### 42. Agent Inference Latency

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

<a id="agents-references-general"></a>

### 通用 Agent 与训练

- [C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) HF Agents Course：基础.
- [C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) Decoding AI：Coding Agent 课程.
- [C3](https://github.com/decodingai-magazine/building-a-coding-agent-from-scratch-course) Decoding AI 课程源码.
- [C4](https://vercel.com/academy/build-ai-agent-harness) Vercel：Agent Harness 课程.
- [C5](https://huggingface.co/learn/training-agents-course/unit0/introduction) HF Training Agents Course.
- [C6](https://huggingface.co/docs/transformers/chat_templating) Transformers：Chat Templates.
- [C7](https://huggingface.co/docs/smolagents) smolagents 文档.
- [C8](https://huggingface.co/learn/agents-course/unit2/langgraph/introduction) LangGraph 课程.
- [C9](https://huggingface.co/learn/agents-course/unit2/llama-index/introduction) LlamaIndex 课程.
- [C10](https://huggingface.co/docs/trl/sft_trainer) TRL：SFTTrainer.
- [C11](https://huggingface.co/docs/peft/conceptual_guides/lora) PEFT：LoRA.
- [C12](https://huggingface.co/docs/trl/main/distillation_trainer) TRL：Distillation.
- [C13](https://huggingface.co/docs/trl/grpo_trainer) TRL：GRPO.
- [C14](https://huggingface.co/docs/trl/openenv) TRL：OpenEnv.
- [C15](https://huggingface.co/docs/trl/async_grpo_trainer) TRL：Async GRPO.
- [C16](https://huggingface.co/learn/agents-course/unit0/introduction) HF Agents Course：课程主页.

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
- [H12](https://github.com/HexaFuture/HexaShell) HexaShell：项目与 HexaModel 更新.

<a id="agents-references-fast-rua"></a>

### 具身训练与部署：Fast-RUA

- [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) Fast-RUA：项目总览.
- [F2](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/libero/01_rules.md) Fast-RUA：LIBERO 规则.
- [F3](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/libero/03_api.md) Fast-RUA：LIBERO API.
- [F4](https://github.com/roboterax/Fast-RUA/blob/main/harness/src/rua_harness/kernel/sandbox.py) Fast-RUA：Sandbox.
- [F5](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/motion) Fast-RUA：Motion.
- [F6](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/robotwin/03_api.md) Fast-RUA：RoboTwin API.
- [F7](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/benches) Fast-RUA：仿真适配.
- [F8](https://github.com/roboterax/Fast-RUA/blob/main/sft/README.md) Fast-RUA：SFT 文档.
- [F9](https://github.com/roboterax/Fast-RUA/blob/main/sft/scripts/export_episodes_to_sft.py) Fast-RUA：数据导出脚本.
- [F10](https://github.com/roboterax/Fast-RUA/blob/main/rl/README.md) Fast-RUA：RL 文档.
- [F11](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/agent_loop) Fast-RUA：Agent Loop.
- [F12](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/sim) Fast-RUA：仿真与通信.
- [F13](https://github.com/roboterax/Fast-RUA/blob/main/serving/README.md) Fast-RUA：Serving.
- [F14](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot.md) Fast-RUA：FR3 部署.
- [F15](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/real/franka) Fast-RUA：FR3 适配.
- [F16](https://arxiv.org/html/2612.06021v1) Fast-RUA：论文.
- [F17](https://roboterax.github.io/Fast-RUA/) Fast-RUA：项目主页.
