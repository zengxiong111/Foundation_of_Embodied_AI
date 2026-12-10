---
subtitle: "From general agents to trainable robot-use agents"
date: "2026-12-10"
---

# Embodied AI Agents: Fundamentals, System Architecture, Post-training, and Deployment

**From general agents to trainable robot-use agents**

**2026-12-10 · Fifth edition (step-by-step tutorial)**

[Course repository](https://github.com/zengxiong111/Foundation_of_Embodied_AI) · [简体中文](Embodied_AI_Agents_ZH.md) · [PDF](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_EN.pdf)

## Contents

- [Part I. General Agent Engineering](#agents-part-i)
  - [1. From LLMs to agents](#agents-chapter-01)
  - [2. Autoregressive models, tokens and messages](#agents-chapter-02)
  - [3. Chat templates and the model interface](#agents-chapter-03)
  - [4. Tools, function calling and CodeAct](#agents-chapter-04)
  - [5. ReAct and the agent loop](#agents-chapter-05)
  - [6. Implementing a minimal agent harness](#agents-chapter-06)
  - [7. Runtime, sandbox and persistent sessions](#agents-chapter-07)
  - [8. Context engineering and memory](#agents-chapter-08)
  - [9. Workflows, planning, skills and multi-agent systems](#agents-chapter-09)
  - [10. Agent frameworks and agentic RAG](#agents-chapter-10)
  - [11. Agent traces, observability and evaluation](#agents-chapter-11)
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
- [Part V. Inference and Deployment](#agents-part-v)
  - [42. Agent inference latency](#agents-chapter-42)
  - [43. KV cache and speculative decoding](#agents-chapter-43)
  - [44. Local VLM serving](#agents-chapter-44)
  - [45. Real2Sim and Sim2Real](#agents-chapter-45)
  - [46. Hardware integration, safety verification and synthesis](#agents-chapter-46)
- [Source references and further reading](#agents-references)
  - [General agents and training](#agents-references-general)
  - [Embodied systems: HexaShell](#agents-references-hexashell)
  - [Embodied training and deployment: Fast-RUA](#agents-references-fast-rua)

| Item | Details |
|---|---|
| Topic | Embodied AI Agents |
| Revision date | 2026-12-10 |
| Edition | Fifth edition (step-by-step tutorial) |
| License | [CC BY-NC-SA 4.0](https://github.com/zengxiong111/Foundation_of_Embodied_AI/blob/main/LICENSE) · Xiong Zeng and contributors |

<a id="agents-part-i"></a>

## Part I. General Agent Engineering

<a id="agents-chapter-01"></a>

### 1. From LLMs to agents

#### Start with a task that genuinely needs an agent
The user asks: “Read sales.csv, identify the month with the highest sales, and generate a chart.” An ordinary LLM may write Python code, but without file and execution tools it cannot confirm that the file exists or that a chart has been produced. A fixed script can do the job, but its programmer must anticipate changed filenames, inconsistent column names and missing data. An agent can inspect the directory, examine data and revise an operation after an execution error until it obtains a real result.

| Step | Ordinary LLM | Agent |
|---|---|---|
| Understand request | Suggest an analysis | Decide to read the file |
| Get data | Cannot read without a tool | Call a file tool |
| File missing | Suggest possible causes | Inspect directory using feedback |
| Produce result | Provide advice or code | Execute and verify output file |

The key is not whether a model can write code, but **whether the code runs and its result informs the next decision**.

#### A model is not an execution system
An LLM predicts subsequent tokens from text; a VLM can also receive visual inputs. Generating `read_file("a.csv")` does not open a file. A trusted program must interpret and execute the request before external state can change. An agent is a task system organized around a model, tools, and execution infrastructure. We use the following working definitions; frameworks may use different terminology.

| Term | Responsibility |
|---|---|
| Model | Select an answer or action from visible context |
| Tool | Controlled callable capability with input and result contracts |
| Environment | Maintain and change external state |
| Harness | Organize model requests, execution, state, permissions, records and loops |
| Agent | Closed-loop task system combining a model and harness |

#### Three ways to handle the same request
Suppose the user asks whether stock is sufficient for five items. A chatbot answers from existing text. A fixed workflow queries stock, compares against the threshold, and returns. An agent that finds only three items in warehouse A may decide to query warehouse B, evaluate the results, or report that verification is impossible. The distinction is who selects the next step, not whether a language model is present. Deterministic operations usually belong in programs; autonomy is not unlimited authority.

```mermaid
flowchart LR
A[Task and context] --> B[Model]
B --> C[Harness]
C --> D[Tool and environment]
D --> E[Observation]
E --> A
```

**Check.** Why can adding a reliable retrieval tool improve task success without changing model weights? References: [C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) [C4](https://vercel.com/academy/build-ai-agent-harness).

<a id="agents-chapter-02"></a>

### 2. Autoregressive models, tokens and messages

#### First understand what a model actually generates
Suppose the model must output `get_price("apple")`. It does not select an entire Python function in one operation; it generates tokens conditioned on its input and previous tokens. To illustrate probability, suppose a three-token action has conditional probabilities 0.8, 0.9 and 0.5. The sequence probability is 0.36. Actual tokenization need not follow function names or words; these numbers are hypothetical. The harness executes a call only after it has received and validated it.

Training can raise the probability of a correct code sequence. Inference can instead use tool feedback to change the next output. One changes model parameters; the other changes model input.

#### From text to decision probability
The model computes conditional probabilities over tokens. Given input $x$, it generates $y=(y_1,\ldots,y_L)$ token by token:

$$p_\theta(y\mid x)=\prod_{j=1}^{L}p_\theta(y_j\mid x,y_{<j}).$$

When generating a tool call, names, quotes, arguments and brackets are all parts of a token sequence. Post-training changes these conditional probabilities; updating history during inference ordinarily does not change $\theta$.

#### Messages and the context window
| Role | Source and purpose |
|---|---|
| system | Rules and tool constraints |
| user | Current task and inputs |
| assistant | Model-generated answer or call |
| tool | Actual execution result, linked to the call ID |

The model only sees information included in the current request; variables inside the Python process are not automatically visible. Suppose a context window holds 4096 tokens. Rules, tools, task and history consume 300, 500, 100 and 2600 tokens respectively, leaving 596. Reserving 800 output tokens requires removing at least 204 input tokens. Real counts depend on the tokenizer and multimodal processor.

```json
[
  {"role":"system","content":"Use tools to verify stock."},
  {"role":"user","content":"How many items A?"},
  {"role":"assistant","tool_call":{"id":"c1",
    "name":"read_stock","arguments":{"item":"A"}}},
  {"role":"tool","call_id":"c1","content":{"stock":3}}
]
```

This is an illustrative message format, not a provider's native protocol. Without the tool result, the model cannot know that stock equals three. References: [C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C6](https://huggingface.co/docs/transformers/chat_templating).

<a id="agents-chapter-03"></a>

### 3. Chat templates and the model interface

#### Why not pass a Python dictionary directly to the model?
A model service may accept a `messages` list, but the neural model does not process Python dictionaries. A template first serializes messages with role boundaries, and a tokenizer then converts the sequence to integers. The following is a simplified illustration, not the actual special tokens of Qwen or another model:

```text
[SYSTEM] You are an inventory agent.
[USER] How many items A?
[ASSISTANT] read_stock("A")
[TOOL] 3
[ASSISTANT]
```

The final role marker indicates where the next response starts. The tool result `3` belongs to the tool role, not to the model's own reply. Training uses compatible boundaries to distinguish inputs from supervised labels. For a VLM, a processor also aligns images with their positions in the text sequence.

Application messages are structured objects, whereas models receive token IDs. A chat template serializes roles, tool schemas, historical calls and the generation boundary into the format used during model training. Role delimiters, end markers, image placeholders and tool syntax vary between models.

```mermaid
flowchart LR
A[Messages and schemas] --> B[Chat template]
B --> C[Tokenizer or processor]
C --> D[Model]
D --> E[Generated tokens]
E --> F[Action parser]
```

**Illustrative interface using Transformers.** After loading the tokenizer matching the target model:

```python
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True)
# Exact tool serialization depends on the model template.
```

The model interface handles generation requests, sampling parameters, streaming, stop markers and failures. The parser still needs to distinguish text, calls and termination signals. Training and serving must use compatible templates; otherwise even semantically correct output may fail parsing or place supervision on the wrong tokens.

**Check.** What happens if SFT uses one role format and deployment uses another? References: [C6](https://huggingface.co/docs/transformers/chat_templating) [C10](https://huggingface.co/docs/trl/sft_trainer).

<a id="agents-chapter-04"></a>

### 4. Tools, function calling and CodeAct

#### What actually happens during function calling?
Suppose a user asks for the price of three apples and the price is stored by an external program. First define the actual tool:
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
In a real agent, the model generates `call` instead of a developer writing it. The model first receives the tool description. The harness validates the argument, executes `get_price`, and records `5.0` as a tool message. Only then can the model answer 15. The single-tool dispatcher above is not a complete authorization mechanism; Chapter 6 extends the implementation.

For three apples and two bananas, structured calls can retrieve two prices separately, after which the model or a program calculates the total. A code agent can compose both calls and arithmetic within one code action:
```python
# Example code action
apple = get_price("apple")
banana = get_price("banana")
print(3 * apple + 2 * banana)  # 21.0
```
CodeAct allows an action to express several operations and local logic; it does not grant arbitrary system access. Native function calling can also issue multiple independent calls in one response, so structured agents do not necessarily require more model turns.

#### Tool contracts
A tool consists of a name, description, input schema, trusted implementation, and result/error contract. The schema tells the model how to construct arguments; the host must actually validate types, ranges, permissions and resource limits.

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

#### Three action representations
A JSON agent generates structured names and arguments, parsed by the host. Native function calling uses a model provider's specialized call protocol: similar semantics, different packaging. CodeAct (a code agent) generates a program that may use variables, loops, branches and multiple APIs. It still acts through tools rather than receiving arbitrary operating-system privileges.

```python
# A conceptual code action, not a tool implementation.
a = read_stock("A")
b = read_stock("B")
print(a + b >= 5)
```

Independent tools simplify per-tool authorization; code can compose several operations in a single call, reducing model invocations but enlarging the scope of side effects. The lifecycle is generation, parsing, registry lookup, validation, execution, result serialization and feedback. Distinguish malformed requests, business failures and system faults; retry automatically only when idempotence or absence of side effects is established.

References: [C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) [C7](https://huggingface.co/docs/smolagents).

<a id="agents-chapter-05"></a>

### 5. ReAct and the agent loop

#### Follow a complete execution with error recovery
The task is to read sales data and calculate mean sales. Suppose the real filename differs from the user's requested name. The following trace is illustrative.

| Turn | Decision summary | Action | Observation |
|---:|---|---|---|
| 1 | Read data first | `read_file("sales.csv")` | File not found |
| 2 | Find actual file | `list_files()` | `sales_2026.csv` |
| 3 | Use actual name | `read_file(...)` | Data returned |
| 4 | Compute mean | `run_python(...)` | 1250 |
| 5 | Result obtained | `finish(1250)` | Await verification |

Turn 2 is not a predetermined step: it is a decision triggered by the observation from turn 1. ReAct interleaves reasoning and action; chain-of-thought concerns stepwise reasoning and need not interact with an environment; planning establishes subgoals and can still execute them with ReAct. These mechanisms are not mutually exclusive.

ReAct interleaves reasoning and acting. Thought denotes decision making; it does not require recording a model's full internal reasoning. Let $\ell$ denote the task, $h_k$ the visible history and $s_k$ external state at turn $k$. Actions and feedback obey:

$$a_k\sim\pi_\theta(\cdot\mid h_k,\ell),\qquad
(s_{k+1},o_{k+1})=\mathcal T(s_k,a_k),$$
$$h_{k+1}=\operatorname{Update}(h_k,a_k,o_{k+1}).$$

The model may not observe $s_k$ directly and must infer it from feedback. If reading `sales.csv` returns “not found,” the next turn can call `list_files()` and read the actual filename; a fixed script must have such a branch in advance. New observations alter subsequent actions: this is the essence of closed-loop behavior.

| Termination mechanism | Purpose |
|---|---|
| Finish request | Model requests termination, not proof of success |
| Checker | Independently verifies the external goal |
| Turn/token/tool/time budget | Prevents endless calls, timeouts and uncontrolled costs |
| Cancel/fatal error | Stops and cleans up after cancellation or unrecoverable failure |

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

References: [C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) [C4](https://vercel.com/academy/build-ai-agent-harness).

<a id="agents-chapter-06"></a>

### 6. Implementing a minimal agent harness

#### Before reading the code: understand the five-step harness loop
These five steps underlie the tool and execution architectures above. Parsers, authorization, error handling and logging make the loop reliable; they are not another decision model.

```mermaid
flowchart LR
A[1. Build context] --> B[2. Generate action]
B --> C[3. Validate and execute]
C --> D[4. Append observation]
D --> E[5. Check stop]
E -->|continue| A
```

The inventory program below uses a tiny mock model so that students can run a harness without configuring an API key. Trace `run_episode(5)`: history starts empty, the first lookup returns 3 for A, and the second returns 4 for B. At the third model call, the total is 7 and the model requests termination. An independent checker verifies the answer. This is a runnable version of the general agent loop.

The following connects a model interface, registry, validator, executor, context update and checker into one complete program. The task is to verify sufficient stock across two warehouses. A mock model selects the next step based on observed results, without an online model. This is runnable but not a production runtime.

**Runnable Python.**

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

#### Mapping code to architecture
| Program component | Harness responsibility |
|---|---|
| `mock_model` | Model service and response adapter |
| `registry` / `dispatch` | Tool registration, validation and execution |
| `history` | Feedback and context update |
| `trace` | Task trace, debugging and training data |
| `expected` / `success` | Independent task verification |
| `max_turns` / `reason` | Budget and termination record |

To connect a real LLM, convert history into messages, provide task, rules and tool schemas, and parse the response into structured actions. Add exception handling, call IDs, concurrent-call dependencies, persistence and authorization. The mock deliberately knows warehouse names but does not directly read stock; only the checker reads the full ground truth.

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

References: [C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) [C3](https://github.com/decodingai-magazine/building-a-coding-agent-from-scratch-course) [C4](https://vercel.com/academy/build-ai-agent-harness).

<a id="agents-chapter-07"></a>

### 7. Runtime, sandbox and persistent sessions

#### One code session and two model calls
Consider a first code action `x = read_stock("A")`, followed by `print(x + 2)`. If every code call starts a new Python process, the second action may raise `NameError`. A persistent session retains `x` from the first action. However, unless the variable name or relevant output was communicated to the model, it may not know what variable to use next.

| Layer | What remains after turn 1 | What clearing it does |
|---|---|---|
| Conversation | Model requests and tool feedback | Model loses some history |
| Python session | Variable `x` and functions | Variables may disappear |
| Environment | Actual inventory or files | External state is not reset by clearing context |

Memory, session and environment should therefore not be treated as one storage space.

#### Three kinds of state
| State | Lifetime |
|---|---|
| Conversation context | Updated each turn; can be summarized or truncated |
| Runtime/session state | Worker variables, functions and connections; restart may lose them |
| Environment state | External files, database or device; independent of session |

An episode is a task run; a session supports it and manages state and resources. Removing conversation history does not delete Python variables; restarting a worker does not undo a database write. Runnable Python:

```python
messages = ["Saved x"]
worker = {"x": 7}
database = {"saved": 7}
messages.clear()
assert worker["x"] == database["saved"] == 7
worker.clear()
assert "x" not in worker and database["saved"] == 7
```

#### The code-execution trust boundary
Model-generated code is untrusted input. A sandbox uses system-level isolation to restrict files, networks, CPU, memory, processes and secrets. A proxy forwards only controlled RPC requests to a trusted host, which validates arguments and permissions before using the backend. Merely banning Python imports or simulating a proxy with a dictionary is not a secure sandbox.

```mermaid
flowchart LR
A[Agent loop] --> B[Isolated worker]
B --> C[RPC proxy]
C --> D[Trusted host]
D --> E[Backend]
```

Initialization establishes sessions, tools and connections; execution controls time, quotas, calls and errors; termination cancels unfinished work and releases resources. After a worker crash, recheck external state and identify which variables were lost and which operations may already have occurred. References: [C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) [C4](https://vercel.com/academy/build-ai-agent-harness).

<a id="agents-chapter-08"></a>

### 8. Context engineering and memory

#### How is a context constructed?
Suppose an agent has made ten tool calls but now only needs to check warehouse B. Every inference need not resend all ten complete outputs. The harness can retain the original logs and construct a concise context: rules, user goal, latest B inventory, remaining objectives and relevant tool descriptions. This changes neither the LLM weights nor the original external logs.

```mermaid
flowchart LR
A[Rules and task] --> E[Context builder]
B[Recent observations] --> E
C[Relevant memory] --> E
D[Tool schemas] --> E
E --> F[LLM]
```

Context engineering determines what the model sees on each request. Prompts express a subset of that information, such as rules and goals. Context construction can be represented as:

$$c_k=\operatorname{BuildContext}(\ell,h_k,m_k,\mathcal T).$$

Here $m_k$ denotes retrieved memory and $\mathcal T$ the available tools. Working memory holds task variables and progress, short-term memory holds recent feedback, long-term memory retains cross-task knowledge, episodic memory retains past experiences, and procedural memory retains reusable methods. These categories can overlap; they are not fixed storage regions inside the model.

#### Managing long-horizon context
Retain rules, task, useful tool descriptions, recent observations and critical errors. Store original logs separately; summaries are compressed views. Example: warehouse A has zero items, B has three, order placement was denied, and approval is absent. The summary must retain “not ordered” and “permission denied” rather than falsely stating that ordering is complete. Prefer recent trusted observations to stale memory; external text cannot override permissions.

**Check.** If Python variable `x` persists but the summary removes its name, can the model necessarily use it again? References: [C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C4](https://vercel.com/academy/build-ai-agent-harness).

<a id="agents-chapter-09"></a>

### 9. Workflows, planning, skills and multi-agent systems

#### One task, four execution architectures
Return to “analyze sales data and produce a report.” A fixed workflow prescribes reading, cleaning, statistics and reporting. A ReAct agent decides whether to clean after inspecting data. Plan-and-execute first produces a plan, executes subgoals and revises them based on feedback. A multi-agent system distributes data, analysis and reporting work among roles and coordinates their outputs.

| Architecture | Execution pattern |
|---|---|
| Workflow | `read → clean → analyze → report` |
| ReAct | Inspect data, then select the next step |
| Plan-and-execute | Plan, execute subgoals, check, replan if needed |
| Multi-agent | Assign subtasks, combine and verify results |

The difference lies in who controls execution order, not in the neural-network architecture. A practical system may embed ReAct or plan-and-execute inside a fixed safety workflow.

| Execution mechanism | Who selects the next step? | Use case |
|---|---|---|
| Fixed workflow | Program and predefined branches | Standardized procedures |
| ReAct | Model using latest feedback | Uncertain execution path |
| Plan-and-execute | Planner and executor, with replanning | Long-horizon tasks |
| Multi-agent | Multiple roles and coordination rules | Specialized responsibilities |

Planning does not require a separate neural network; one model may do it. A plan is a hypothesis about future behavior, not evidence of execution. A stock-query timeout is not zero stock; decide whether safe retry, an alternative tool or termination is appropriate. Multiple agents introduce independent contexts and permissions but also communication and consistency costs. They are not inherently better than one agent.

```mermaid
flowchart LR
A[Task] --> B[Plan]
B --> C[Execute subgoal]
C --> D[Check result]
D -->|revise| B
D -->|complete| E[Finish]
```

A tool is a directly callable capability; a skill is reusable task knowledge or a procedure, possibly text guidance, a controlled program, or a learned policy. A text skill does not execute actions automatically; a program skill may compose deterministic tools. Both need invocation conditions and outputs, while a learned policy also needs execution budgets and termination conditions.

**Runnable Python.** Wrap retrieval and comparison as a program skill:

```python
stock = {"A": 3, "B": 0}
def has_enough(item, quantity):
    if item not in stock or quantity <= 0:
        return {"ok": False, "error": "bad_input"}
    return {"ok": True, "enough": stock[item] >= quantity}
assert has_enough("A", 2)["enough"]
```

References: [C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) [C4](https://vercel.com/academy/build-ai-agent-harness).

<a id="agents-chapter-10"></a>

### 10. Agent frameworks and agentic RAG

#### Map the framework back to the harness you already know
Think of smolagents' CodeAgent as a ready-made agent loop with a code executor. LangGraph represents the same loop as an explicit state graph: an LLM node decides from the current state, and a conditional edge determines whether the next node executes tools. LlamaIndex emphasizes knowledge retrievers and data tools. These are not different model-training algorithms.

For “compare two papers,” ordinary RAG may retrieve once. Agentic RAG may search for paper A, then B, and retrieve more evidence after finding incompatible experimental settings. Retrieval results are not training labels; they are additional context for this inference.

Agent frameworks package the runtime mechanisms above; they are not new model-training algorithms. Understanding Chapter 6 first reveals which responsibilities the framework implements for you.

| Framework | Main abstractions | Typical use |
|---|---|---|
| smolagents | CodeAgent, tools, executors | Code agents, lightweight experiments |
| LangGraph | State, node, edge, checkpoint | Explicit control flow and stateful workflows |
| LlamaIndex | Index, retriever, query engine, workflow | Knowledge-intensive agents |

For example, smolagents can register typed and documented functions with `@tool`, while `CodeAgent` organizes model requests and code execution. See official documentation for model parameters and dependency versions; do not execute arbitrary generated code without suitable security configuration.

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

#### RAG and agentic RAG
Ordinary RAG retrieves documents through a prescribed pipeline, $d=\operatorname{Retrieve}(q)$, then generates $y\sim p_\theta(\cdot\mid q,d)$. Agentic RAG exposes retrieval as a tool: the model decides whether to search, rewrite queries, read documents and continue retrieving. Multi-turn retrieval can cover complex questions, but increases latency; sources, dates and relevance still require independent verification.

```mermaid
flowchart LR
A[Question] --> B[Agent]
B --> C[Retriever]
C --> D[Documents]
D --> B
B --> E[Answer]
```

References: [C7](https://huggingface.co/docs/smolagents) [C8](https://huggingface.co/learn/agents-course/unit2/langgraph/introduction) [C9](https://huggingface.co/learn/agents-course/unit2/llama-index/introduction) [C16](https://huggingface.co/learn/agents-course/unit0/introduction).

<a id="agents-chapter-11"></a>

### 11. Agent traces, observability and evaluation

A trace records a task execution: task, model and prompt versions, call IDs, actions, genuine feedback, termination reason, timing and resources. Logging records events; tracing connects execution paths; monitoring measures long-term behavior; evaluation independently checks outcomes. Raw records must also respect privacy and access constraints.

```json
{"task":"verify stock", "seed":7,
 "steps":[{"action":"read_stock(A)","observation":3},
          {"action":"read_stock(B)","observation":4}],
 "answer":true,"success":true,"termination":"finish"}
```

Across $N$ tasks, success rate and average tool calls are:

$$\hat p=\frac{1}{N}\sum_{i=1}^N S_i,\qquad
\bar n=\frac{1}{N}\sum_{i=1}^N n_i.$$

If the model claims three successes in four runs but the checker confirms only two, true success is 50% and one claim is false. Also measure reliability, invalid-request rejection, recovery, token usage and wall-clock latency. Unit tests verify tools; integration tests verify the execution chain; end-to-end tests verify tasks. Separate training, validation and test data to avoid task leakage.

**Stage checkpoint.** Students can implement a minimal tool loop, distinguish three kinds of state, explain templates, tool security and success verification, and export genuine traces. They are now ready for training. The HF Agents Course's evaluation and observability material provides further reading: [C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C16](https://huggingface.co/learn/agents-course/unit0/introduction).

#### Does equal success imply equal capability?
The following values are hypothetical. Both agents attain 80% success, but the second requires fewer tools and tokens and finishes faster on average. Evaluation should compare correctness, reliability and efficiency rather than a single number.

| Metric | Agent A | Agent B |
|---|---:|---:|
| Success rate | 80% | 80% |
| Mean tool calls | 15 | 5 |
| Mean duration | 30 s | 10 s |
| Mean generated tokens | 8,000 | 2,500 |

<a id="agents-part-ii"></a>

## Part II. General Agent Training

<a id="agents-chapter-12"></a>

### 12. Agent sequential decision formulation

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

If all trajectories succeed or fail, group-relative advantages are zero. Unlike typical PPO with a separate critic, GRPO estimates relative advantages through group comparison and does not require a separately trained value network.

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

<a id="agents-part-iii"></a>

## Part III. Embodied Agent Engineering

<a id="agents-chapter-21"></a>

### 21. From general agents to embodied agents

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

<a id="agents-part-iv"></a>

## Part IV. Embodied Agent Post-training

<a id="agents-chapter-32"></a>

### 32. The embodied agent training pipeline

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

<a id="agents-part-v"></a>

## Part V. Inference and Deployment

<a id="agents-chapter-42"></a>

### 42. Agent inference latency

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

<a id="agents-references-general"></a>

### General agents and training

- [C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) HF Agents Course: fundamentals.
- [C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) Decoding AI: coding agent course.
- [C3](https://github.com/decodingai-magazine/building-a-coding-agent-from-scratch-course) Decoding AI course source.
- [C4](https://vercel.com/academy/build-ai-agent-harness) Vercel: agent harness course.
- [C5](https://huggingface.co/learn/training-agents-course/unit0/introduction) HF Training Agents Course.
- [C6](https://huggingface.co/docs/transformers/chat_templating) Transformers: chat templates.
- [C7](https://huggingface.co/docs/smolagents) smolagents docs.
- [C8](https://huggingface.co/learn/agents-course/unit2/langgraph/introduction) LangGraph course.
- [C9](https://huggingface.co/learn/agents-course/unit2/llama-index/introduction) LlamaIndex course.
- [C10](https://huggingface.co/docs/trl/sft_trainer) TRL: SFTTrainer.
- [C11](https://huggingface.co/docs/peft/conceptual_guides/lora) PEFT: LoRA.
- [C12](https://huggingface.co/docs/trl/main/distillation_trainer) TRL: distillation.
- [C13](https://huggingface.co/docs/trl/grpo_trainer) TRL: GRPO.
- [C14](https://huggingface.co/docs/trl/openenv) TRL: OpenEnv.
- [C15](https://huggingface.co/docs/trl/async_grpo_trainer) TRL: async GRPO.
- [C16](https://huggingface.co/learn/agents-course/unit0/introduction) HF Agents Course: overview.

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
- [H12](https://github.com/HexaFuture/HexaShell) HexaShell: project and HexaModel updates.

<a id="agents-references-fast-rua"></a>

### Embodied training and deployment: Fast-RUA

- [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) Fast-RUA: overview.
- [F2](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/libero/01_rules.md) Fast-RUA: LIBERO rules.
- [F3](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/libero/03_api.md) Fast-RUA: LIBERO API.
- [F4](https://github.com/roboterax/Fast-RUA/blob/main/harness/src/rua_harness/kernel/sandbox.py) Fast-RUA: sandbox.
- [F5](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/motion) Fast-RUA: motion.
- [F6](https://github.com/roboterax/Fast-RUA/blob/main/harness/prompts/robotwin/03_api.md) Fast-RUA: RoboTwin API.
- [F7](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/benches) Fast-RUA: simulation adapters.
- [F8](https://github.com/roboterax/Fast-RUA/blob/main/sft/README.md) Fast-RUA: SFT documentation.
- [F9](https://github.com/roboterax/Fast-RUA/blob/main/sft/scripts/export_episodes_to_sft.py) Fast-RUA: data export script.
- [F10](https://github.com/roboterax/Fast-RUA/blob/main/rl/README.md) Fast-RUA: RL documentation.
- [F11](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/agent_loop) Fast-RUA: agent loop.
- [F12](https://github.com/roboterax/Fast-RUA/tree/main/src/fast_rua/sim) Fast-RUA: simulation and communication.
- [F13](https://github.com/roboterax/Fast-RUA/blob/main/serving/README.md) Fast-RUA: serving.
- [F14](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot.md) Fast-RUA: FR3 deployment.
- [F15](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/real/franka) Fast-RUA: FR3 adapter.
- [F16](https://arxiv.org/html/2612.06021v1) Fast-RUA: paper.
- [F17](https://roboterax.github.io/Fast-RUA/) Fast-RUA: project page.
