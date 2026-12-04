"""The agent's toolset: read documents, research the web, calculate, ask the user."""
from __future__ import annotations

import ast
import operator
import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.tools import tool
from langgraph.types import interrupt

DOCS_DIR = Path(__file__).parent / "docs"
DOC_TYPES = {".pdf", ".md", ".txt"}
MAX_CHARS = 8000  # how much of a document / web page the LLM gets to read at once

# How each tool shows up in the reasoning trace (the "Analyzing / Reading documents" bubbles).
TOOL_LABELS = {
    "list_documents": "📄 Reading documents",
    "search_documents": "📄 Reading documents",
    "read_document": "📄 Reading documents",
    "web_search": "🌐 Researching the web",
    "read_webpage": "🌐 Researching the web",
    "calculator": "🧮 Calculating",
    "ask_user": "🙋 Asking you",
}


# ---------- documents (the "LLM Data Retriever") ----------

def doc_files() -> list[Path]:
    if not DOCS_DIR.exists():
        return []
    return sorted(p for p in DOCS_DIR.iterdir() if p.suffix.lower() in DOC_TYPES)


def _load_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


_store = None


def _vector_store():
    """Chunk every document, embed the chunks with an NVIDIA model, keep them in memory.
    Built on first use, so plain chatting never pays for it."""
    global _store
    if _store is None:
        from langchain_core.vectorstores import InMemoryVectorStore
        from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        chunks = [
            Document(page_content=piece, metadata={"source": path.name})
            for path in doc_files()
            for piece in splitter.split_text(_load_text(path))
        ]
        embedder = NVIDIAEmbeddings(
            model=os.getenv("EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b"), truncate="END"
        )
        _store = InMemoryVectorStore(embedder)
        if chunks:
            _store.add_documents(chunks)
    return _store


@tool
def list_documents() -> str:
    """List the documents in the user's docs folder."""
    files = doc_files()
    if not files:
        return "The docs folder is empty."
    return "\n".join(f"- {p.name} ({p.stat().st_size // 1024 + 1} KB)" for p in files)


@tool
def search_documents(query: str) -> str:
    """Semantic search over the user's documents. Returns the most relevant passages, each tagged with its file name."""
    if not doc_files():
        return "The docs folder is empty."
    hits = _vector_store().similarity_search(query, k=4)
    return "\n\n".join(f"[{d.metadata['source']}]\n{d.page_content}" for d in hits) or "No match."


@tool
def read_document(filename: str) -> str:
    """Read a whole document from the docs folder. Use list_documents to get the exact file names."""
    path = (DOCS_DIR / filename).resolve()
    if path.parent != DOCS_DIR.resolve() or not path.is_file():
        names = ", ".join(p.name for p in doc_files()) or "none"
        return f"No document called {filename!r}. Available: {names}"
    text = _load_text(path)
    return text[:MAX_CHARS] + ("\n...[cut off]" if len(text) > MAX_CHARS else "")


# ---------- web research ----------

@tool
def web_search(query: str) -> str:
    """Search the web (DuckDuckGo). Returns titles, URLs and short snippets. Use it for current or outside facts."""
    from ddgs import DDGS

    results = DDGS().text(query, max_results=5)
    if not results:
        return "No results."
    return "\n\n".join(f"{r['title']}\n{r['href']}\n{r['body']}" for r in results)


@tool
def read_webpage(url: str) -> str:
    """Download a web page (for example a URL from web_search) and return its main text."""
    import requests
    from bs4 import BeautifulSoup

    if not url.startswith(("http://", "https://")):
        return "Only http(s) URLs can be read."
    resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0 (research-agent demo)"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form"]):
        tag.decompose()
    text = " ".join(soup.get_text(" ").split())
    return text[:MAX_CHARS] or "The page has no readable text."


# ---------- analysis ----------

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _safe_eval(node):
    """Evaluate arithmetic only: numbers, + - * / // % ** and parentheses. No names, no calls."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _safe_eval(node.left), _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("only numbers and + - * / // % ** ( ) are allowed")


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression such as '2 * 190 + 0.75 * 55'. Always use this instead of doing math yourself."""
    result = _safe_eval(ast.parse(expression.replace(",", ""), mode="eval"))
    return str(round(result, 4) if isinstance(result, float) else result)


# ---------- human in the loop ----------

@tool
def ask_user(question: str) -> str:
    """Ask the user one clear question when you need information only they know (dates, city, budget, preferences...). Returns their answer."""
    # interrupt() pauses the whole graph here. The chat UI shows the question,
    # and the user's reply comes back as the return value when the graph resumes.
    return interrupt({"question": question})


TOOLS = [list_documents, search_documents, read_document, web_search, read_webpage, calculator, ask_user]
