"""A general chat agent that keeps an explicit reasoning trace.

    question ─► analyze ─► agent ─► tools ─┐
                             ▲             │
                             └─────────────┘
                       (no more tool calls) ─► final answer

analyze : writes a goal and a step-by-step plan for the question (structured output)
agent   : the LLM picks the next step. Its prompt holds the plan and the trace so far,
          so it can see its progress toward the solution
tools   : runs the tools it picked: documents, web, calculator, or asking the user

The trace is the list of everything the agent planned, did and observed for the
current question. The agent reads it back each step, and the UIs show it to you.
"""
from __future__ import annotations

import os
import re
from datetime import date

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from tools import TOOL_LABELS, TOOLS, doc_files

load_dotenv()

DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
MAX_TOOL_ROUNDS = 8  # safety net so the agent can't loop forever


class Plan(BaseModel):
    """A short plan for answering the user's latest message."""

    goal: str = Field(description="What the user wants, in one sentence.")
    steps: list[str] = Field(description="2 to 5 steps, each one full short sentence. Just one step if it's small talk.")


class State(MessagesState):
    goal: str
    plan: list[str]
    trace: list[str]  # the reasoning trace for the current question
    rounds: int  # how many times tools have run for the current question


ANALYZE_PROMPT = """You are the planning step of an AI assistant. Today is {today}.
Read the conversation and write a short plan for answering the user's LATEST message.
The assistant can use these tools: {tools}.
The user's documents (in their docs folder): {docs}.
- Anything about the user's own files, rules or policies ("our policy", "my notes"...) -> plan to
  read the documents FIRST. Never plan to ask the user for something a document may contain.
- Current or outside facts (prices, news, anything you're unsure of) -> plan a web search.
- Any arithmetic -> plan to use the calculator.
- If the request depends on something only the user knows (dates, city, budget...) and they
  haven't said it yet, plan to ask them with the ask_user tool.
- Small talk -> a single step: "Answer directly"."""

AGENT_PROMPT = """You are a helpful general assistant that solves problems step by step. Today is {today}.

GOAL: {goal}

PLAN:
{plan}

PROGRESS SO FAR (your reasoning trace for this question):
{progress}

THE USER'S DOCUMENTS: {docs}

How to work:
- Follow the plan, but change it if what you learn makes a step useless.
- Use search_documents / read_document for anything about the user's documents. Name the file you used.
  Check the documents before asking the user for any rule, limit or number they may contain.
- Use web_search / read_webpage for current or outside facts. Name the website you used.
- Use calculator for every calculation, even easy ones. Every computed number in your final answer
  must come from a calculator result in the trace. You can put a whole sum in one expression.
- If you need information only the user knows, call the ask_user tool with ONE clear question.
  NEVER finish your turn by asking the user something: call ask_user instead, then continue with their answer.
- Don't repeat a tool call that is already in the trace.
- When you have what you need, reply with the final answer and no tool call.
  Keep it short and clear, show the key numbers, and list your sources."""


def _is_empty(reply) -> bool:
    return not reply.tool_calls and not str(reply.content).strip()


def _short(text, limit: int = 160) -> str:
    one_line = " ".join(str(text).split())
    return one_line if len(one_line) <= limit else one_line[: limit - 1] + "…"


def build_graph(llm=None):
    """Build the compiled LangGraph app. Pass `llm` to use a different chat model (handy for tests)."""
    if llm is None:
        if not os.getenv("NVIDIA_API_KEY", "").startswith("nvapi-"):
            raise RuntimeError("NVIDIA_API_KEY is missing: open the .env file and paste your nvapi-... key.")
        from langchain_nvidia_ai_endpoints import ChatNVIDIA

        llm = ChatNVIDIA(model=os.getenv("CHAT_MODEL", DEFAULT_MODEL), temperature=0.2, max_tokens=2000)

    planner = llm.with_structured_output(Plan)
    llm_with_tools = llm.bind_tools(TOOLS)
    tools_by_name = {t.name: t for t in TOOLS}
    tool_names = ", ".join(tools_by_name)

    def doc_names():  # read each time, so files you drop into docs/ show up right away
        return ", ".join(p.name for p in doc_files()) or "none"

    # ---- node 1: analyze the question and write a plan ----
    def analyze(state: State):
        try:
            prompt = ANALYZE_PROMPT.format(tools=tool_names, docs=doc_names(), today=date.today())
            plan = planner.invoke([SystemMessage(prompt), *state["messages"]])
            steps = [re.sub(r"^\s*\d+[.)]\s*", "", s).strip() for s in (plan.steps if plan else [])]
            steps = [s for s in steps if len(s) > 3][:6]  # drop junk like ", " and keep it short
            if not plan or not steps:
                raise ValueError("empty plan")
            goal = plan.goal
        except Exception:  # the plan only guides the agent, so a planning failure must not break the chat
            goal, steps = _short(state["messages"][-1].content), ["Work out the answer step by step"]
        numbered = "\n".join(f"   {i}. {step}" for i, step in enumerate(steps, 1))
        return {"goal": goal, "plan": steps, "rounds": 0, "trace": [f"🧠 Analyzing · goal: {goal}\n{numbered}"]}

    # ---- node 2: the LLM decides what to do next ----
    def agent(state: State):
        plan = "\n".join(f"{i}. {step}" for i, step in enumerate(state["plan"], 1))
        progress = "\n".join(state["trace"][1:]) or "(nothing done yet)"
        system = AGENT_PROMPT.format(
            goal=state["goal"], plan=plan, progress=progress, docs=doc_names(), today=date.today()
        )
        model = llm_with_tools
        if state["rounds"] >= MAX_TOOL_ROUNDS:
            model = llm
            system += "\n\nYou have used all your tool calls. Give your best final answer now."

        messages = [SystemMessage(system), *state["messages"]]
        reply = model.invoke(messages)
        # Smaller models sometimes send back an empty message: nudge once, then make it answer.
        if _is_empty(reply):
            reply = model.invoke([*messages, HumanMessage("(Your last reply was empty. Call a tool, or write your final answer now.)")])
        if _is_empty(reply):
            reply = llm.invoke([*messages, HumanMessage("(Write your final answer now, using what is in the trace.)")])
        if _is_empty(reply):
            reply = AIMessage("Sorry, I couldn't put an answer together. Please try asking again.")

        trace = list(state["trace"])
        # Reasoning models also send their private "thinking". It's a reasoning trace too, so show it.
        thought = reply.additional_kwargs.get("reasoning_content") or (reply.content if reply.tool_calls else "")
        if thought:
            trace.append(f"💭 {_short(thought, 300)}")
        if reply.tool_calls:
            for call in reply.tool_calls:
                args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
                label = TOOL_LABELS.get(call["name"], "🔧 Using a tool")
                trace.append(f"{label} · {call['name']}({_short(args, 120)})")
        else:
            trace.append("✅ Writing the final answer")
        return {"messages": [reply], "trace": trace}

    # ---- node 3: run the tools the LLM asked for ----
    def tools(state: State):
        results, trace = [], list(state["trace"])
        for call in state["messages"][-1].tool_calls:
            tool = tools_by_name.get(call["name"])
            try:
                output = tool.invoke(call["args"]) if tool else f"There is no tool called {call['name']}."
            except GraphBubbleUp:  # ask_user pauses the graph with an interrupt: let it through
                raise
            except Exception as err:  # a broken tool becomes a message the LLM can react to
                output = f"Tool error: {err}"
            results.append(ToolMessage(content=str(output), tool_call_id=call["id"], name=call["name"]))
            trace.append(f"   ↳ {_short(output)}")
        return {"messages": results, "trace": trace, "rounds": state["rounds"] + 1}

    def next_step(state: State):
        return "tools" if state["messages"][-1].tool_calls else END

    graph = StateGraph(State)
    graph.add_node("analyze", analyze)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_edge(START, "analyze")
    graph.add_edge("analyze", "agent")
    graph.add_conditional_edges("agent", next_step, ["tools", END])
    graph.add_edge("tools", "agent")
    # The checkpointer remembers the conversation per thread_id, and lets ask_user pause and resume.
    return graph.compile(checkpointer=InMemorySaver())


def stream_turn(graph, payload, config):
    """Run the agent until it finishes or pauses.

    payload is {"messages": [...]} for a new question, or Command(resume=answer) to give
    the agent the user's reply to its ask_user question.
    Yields ("trace", line) while it works, then ("ask", question) or ("answer", text).
    """
    # On resume, the earlier part of the trace has already been shown.
    shown = len(graph.get_state(config).values.get("trace", [])) if isinstance(payload, Command) else 0
    for update in graph.stream(payload, config, stream_mode="updates"):
        for node, data in update.items():
            if node == "__interrupt__":
                yield "ask", data[0].value["question"]
                return
            trace = (data or {}).get("trace", [])
            for line in trace[shown:]:
                yield "trace", line
            shown = max(shown, len(trace))
    final = graph.get_state(config).values["messages"][-1]
    yield "answer", final.content if isinstance(final.content, str) else str(final.content)
