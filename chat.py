"""Chat with the agent in your terminal and watch its reasoning trace live.

    .venv\\Scripts\\python chat.py
"""
import sys
import uuid
from datetime import datetime
from pathlib import Path

from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from agent import build_graph, stream_turn

sys.stdout.reconfigure(encoding="utf-8")  # so emoji print fine in Windows terminals
console = Console()
TRACES_DIR = Path(__file__).parent / "traces"


def new_config():
    return {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 60}


def main():
    try:
        graph = build_graph()
    except RuntimeError as err:
        console.print(f"[red]{err}[/]")
        return

    config = new_config()
    TRACES_DIR.mkdir(exist_ok=True)
    log_file = TRACES_DIR / f"session-{datetime.now():%Y%m%d-%H%M%S}.md"
    console.print(Panel(
        "Ask me anything. I plan first, then read your documents (docs/ folder), "
        "search the web and ask you when I need to.\nType [bold]exit[/] to quit.",
        title="🤖 General Chat Application", border_style="green",
    ))

    while True:
        question = console.input("\n[bold green]You ›[/] ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        trace, answer = [], None
        payload = {"messages": [("user", question)]}
        try:
            while answer is None:
                asked = None
                with console.status("[dim]working…[/]"):
                    for kind, text in stream_turn(graph, payload, config):
                        if kind == "trace":
                            trace.append(text)
                            console.print(text, style="dim", markup=False, highlight=False)
                        elif kind == "ask":
                            asked = text
                        else:
                            answer = text
                if asked:  # the agent paused to ask us something: answer, then resume it
                    reply = console.input(f"[bold yellow]🙋 Agent asks:[/] {asked}\n[bold green]You ›[/] ")
                    payload = Command(resume=reply)
        except Exception as err:
            console.print(f"[red]Something went wrong: {err}[/]\n[dim]Starting a fresh conversation.[/]")
            config = new_config()
            continue

        console.print(Panel(Markdown(answer or "(no answer)"), title="🤖 Answer", border_style="green"))
        with log_file.open("a", encoding="utf-8") as f:
            f.write(f"## You: {question}\n\n```text\n" + "\n".join(trace) + f"\n```\n\n**Answer:**\n\n{answer}\n\n---\n\n")
        console.print(f"[dim]trace saved to traces/{log_file.name}[/]")


if __name__ == "__main__":
    main()
