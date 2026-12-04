# General Chat Agent (with a reasoning trace)

A small agentic AI app built with **LangGraph** and **NVIDIA AI endpoints**, following the
"General Chat Application" design from NVIDIA's *Building Agentic AI Applications with LLMs* course.

The agent works in a loop:

```
question ─► 🧠 analyze ─► agent ─► tools ─┐
                            ▲             │
                            └─────────────┘
                      (no more tool calls) ─► ✅ final answer
```

1. **Analyze**: the LLM writes a goal and a step-by-step plan (structured output with Pydantic).
2. **Agent**: the LLM chooses its next step. Its prompt holds the plan and the **reasoning trace so far**
   (what it did and what it found), so it keeps track of its progress toward the solution.
3. **Tools** (the toolset):
   - 📄 `list_documents`, `search_documents`, `read_document`: read your files in `docs/`.
     `search_documents` is RAG: chunks + NVIDIA embeddings + an in-memory vector store.
   - 🌐 `web_search`, `read_webpage`: research on the web (DuckDuckGo, no key needed).
   - 🧮 `calculator`: exact arithmetic, so the LLM doesn't guess numbers.
   - 🙋 `ask_user`: human in the loop. LangGraph's `interrupt()` pauses the graph until you answer.
4. It loops until it has an answer. The full trace is shown live and saved to `traces/`.

The trace also has 💭 lines: the model's own reasoning at each step. NVIDIA's Nemotron models send it
along with their reply, for example *"Read the policy… Paris is Tier 1, max €190 per night…"*.

## Models

Set these in `.env`. Both are free on build.nvidia.com:

| | Model | Notes |
|---|---|---|
| Chat (default) | `nvidia/nemotron-3.5-lightning-30b-a3b` | Fast (~25–60 s per question), good plans |
| Chat (smarter) | `nvidia/nemotron-3-ultra-550b-a55b` | Slower, uses tools more carefully |
| Embeddings | `nvidia/nemotron-3.5-embed-1b` | Used by `search_documents` |

NVIDIA retires models often. If you get `[410] Gone ... reached its end of life`, pick a current
model from https://build.nvidia.com/models and change it in `.env`.

## Setup

```powershell
# 1. Python 3.11 environment (already created in .venv)
.venv\Scripts\python -m pip install -r requirements.txt

# 2. Put your NVIDIA key in .env:  NVIDIA_API_KEY=nvapi-...
#    (free at https://build.nvidia.com: open any model, then "Get API Key")
```

## Run

```powershell
.venv\Scripts\python chat.py            # terminal chat
.venv\Scripts\streamlit run app.py      # web chat in the browser
```

## Things to try

- *"I'm going to a 3-day conference in Paris (2 nights). Under our travel policy, what's the most I can
  spend on hotel and meals, and do I need approval if the flight costs €250?"*
  This uses documents and the calculator.
- *"Help me budget a business trip under our travel policy."*
  It asks you for the city and the number of days, then does the math.
- *"Find a current price for a flight from Tunis to Paris and tell me if the whole trip stays under the approval limit."*
  This combines documents, web research and the calculator.
- Put your own PDFs in `docs/` and ask questions about them.

## Files

| File | What it is |
|------|------------|
| `agent.py` | The LangGraph graph: state, nodes (analyze / agent / tools), the loop, `stream_turn()` |
| `tools.py` | The toolset: documents (RAG), web, calculator, ask_user |
| `chat.py` | Terminal UI (rich) |
| `app.py` | Web UI (Streamlit) |
| `docs/` | Documents the agent can read (a sample travel policy is included) |
| `traces/` | Saved reasoning traces from chat sessions |
