---
subtitle: "From general agents to trainable robot-use agents"
date: "2026-12-11"
---

# Embodied AI Agents, Part I: General Agent Engineering

**From general agents to trainable robot-use agents**

**2026-12-11 · Fifth edition, modular revision**

[Course repository](https://github.com/zengxiong111/Foundation_of_Embodied_AI) · [中文](Embodied_AI_Agents_Part_01_ZH.md) · [PDF](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_Part_01_EN.pdf) · [Original notes](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_EN.pdf)

Original authors: Xiong Zeng and contributors · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Adapted from the fifth edition (2026-12-10), retaining chapter numbers and adding brief conceptual bridges.

[Embodied Agents course map](https://github.com/zengxiong111/Foundation_of_Embodied_AI/blob/main/syllabus/COURSE_MAP_EN.md#embodied-agents) · [Next lecture 21](Embodied_AI_Agents_Part_02_EN.md)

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
- [Source references and further reading](#agents-references)
  - [General agents and training](#agents-references-general)

| Item | Details |
|---|---|
| Topic | General Agent Engineering |
| Lecture | 20 |
| Chapters | 1–11 |
| Revision date | 2026-12-11 |
| License | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · Xiong Zeng and contributors |

<a id="agents-part-i"></a>
## Part I. General Agent Engineering

<a id="agents-chapter-01"></a>
### 1. From LLMs to agents

Begin with digital tasks: the model decides what to do next, tools provide controlled execution, and the harness connects them into a verifiable loop.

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
An LLM predicts subsequent tokens from text; a VLM can also receive visual inputs. A generated call such as `read_file("a.csv")` does not itself open a file. A trusted program must interpret and execute the request before external state can change. An agent is a task system organized around a model, tools, and execution infrastructure. We use the following working definitions; frameworks may use different terminology.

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

The preceding chapter explained how messages become tokens. This chapter explains which outputs represent actions and how an action request becomes a real result.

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

As you read the implementation, map each block of code to the model request, tool execution, feedback recording and stopping test introduced in Chapter 5.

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

<a id="agents-references"></a>
## Source references and further reading

<a id="agents-references-general"></a>

### General agents and training

- [C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) HF Agents Course: fundamentals.
- [C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) Decoding AI: coding agent course.
- [C3](https://github.com/decodingai-magazine/building-a-coding-agent-from-scratch-course) Decoding AI course source.
- [C4](https://vercel.com/academy/build-ai-agent-harness) Vercel: agent harness course.
- [C6](https://huggingface.co/docs/transformers/chat_templating) Transformers: chat templates.
- [C7](https://huggingface.co/docs/smolagents) smolagents docs.
- [C8](https://huggingface.co/learn/agents-course/unit2/langgraph/introduction) LangGraph course.
- [C9](https://huggingface.co/learn/agents-course/unit2/llama-index/introduction) LlamaIndex course.
- [C10](https://huggingface.co/docs/trl/sft_trainer) TRL: SFTTrainer.
- [C16](https://huggingface.co/learn/agents-course/unit0/introduction) HF Agents Course: overview.
