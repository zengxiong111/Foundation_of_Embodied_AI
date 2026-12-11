---
subtitle: "从通用 Agent 到可训练的 Robot-Use Agent"
date: "2026-12-11"
---

# 具身智能 Agent（一）：通用 Agent：原理与实现

**从通用 Agent 到可训练的 Robot-Use Agent**

**2026-12-11 · 第五版拆分修订**

[课程仓库](https://github.com/zengxiong111/Foundation_of_Embodied_AI) · [English](Embodied_AI_Agents_Part_01_EN.md) · [PDF](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_Part_01_ZH.pdf) · [原版讲义](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_ZH.pdf)

原作：Xiong Zeng and contributors · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。基于 2026-12-10 第五版拆分，保留原章节编号并补充知识衔接。

[具身智能体课程目录](https://github.com/zengxiong111/Foundation_of_Embodied_AI/blob/main/syllabus/COURSE_MAP_ZH.md#embodied-agents) · [下一讲 21](Embodied_AI_Agents_Part_02_ZH.md)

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
- [参考源码与资料](#agents-references)
  - [通用 Agent 与训练](#agents-references-general)

| 项目 | 说明 |
|---|---|
| 主题 | 通用 Agent：原理与实现 |
| 课程编号 | 20 |
| 讲义章节 | 第 1–11 章 |
| 修订日期 | 2026-12-11 |
| 许可 | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · Xiong Zeng and contributors |

<a id="agents-part-i"></a>
## Part I. 通用 Agent：原理与实现

<a id="agents-chapter-01"></a>
### 1. 从 LLM 到 Agent

先从数字任务出发。模型决定下一步，工具提供受控的执行能力，Harness 把二者组织成可验证的闭环。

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

上一章解释消息如何变成 token 序列；本章解释哪些输出表示动作，以及如何把模型的动作请求变成真实结果。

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

阅读实现时，请把每一段代码与第 5 章的模型调用、工具执行、反馈记录和停止判断一一对应。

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

<a id="agents-references"></a>
## 参考源码与资料

<a id="agents-references-general"></a>

### 通用 Agent 与训练

- [C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) HF Agents Course：基础.
- [C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) Decoding AI：Coding Agent 课程.
- [C3](https://github.com/decodingai-magazine/building-a-coding-agent-from-scratch-course) Decoding AI 课程源码.
- [C4](https://vercel.com/academy/build-ai-agent-harness) Vercel：Agent Harness 课程.
- [C6](https://huggingface.co/docs/transformers/chat_templating) Transformers：Chat Templates.
- [C7](https://huggingface.co/docs/smolagents) smolagents 文档.
- [C8](https://huggingface.co/learn/agents-course/unit2/langgraph/introduction) LangGraph 课程.
- [C9](https://huggingface.co/learn/agents-course/unit2/llama-index/introduction) LlamaIndex 课程.
- [C10](https://huggingface.co/docs/trl/sft_trainer) TRL：SFTTrainer.
- [C16](https://huggingface.co/learn/agents-course/unit0/introduction) HF Agents Course：课程主页.
