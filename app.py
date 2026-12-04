"""Web chat UI for the agent.

    .venv\\Scripts\\streamlit run app.py
"""
import uuid

import streamlit as st
from langgraph.types import Command

from agent import build_graph, stream_turn
from tools import doc_files

st.set_page_config(page_title="General Chat Agent", page_icon="🤖")
st.title("🤖 General Chat Application")
st.caption("It plans, reads your documents, researches the web and asks you when it needs to. "
           "Open a reasoning trace to see how it got to the answer.")


@st.cache_resource
def get_graph():
    return build_graph()


try:
    graph = get_graph()
except RuntimeError as err:
    st.error(str(err))
    st.stop()

ss = st.session_state
if "thread_id" not in ss:
    ss.thread_id, ss.history, ss.waiting = str(uuid.uuid4()), [], False
config = {"configurable": {"thread_id": ss.thread_id}, "recursion_limit": 60}

with st.sidebar:
    st.subheader("📄 Documents")
    for path in doc_files():
        st.write(f"- {path.name}")
    if not doc_files():
        st.write("Put PDF, .md or .txt files in the docs/ folder.")
    if st.button("New chat"):
        del ss.thread_id
        st.rerun()

for msg in ss.history:
    with st.chat_message(msg["role"]):
        if msg.get("trace"):
            with st.expander("Reasoning trace"):
                st.code("\n".join(msg["trace"]), language=None)
        st.markdown(msg["content"])

# Keep the placeholder fixed: changing it makes Streamlit treat the box as a new widget and drop the message.
if prompt := st.chat_input("Type your message…"):
    ss.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # If the agent was waiting on an ask_user question, this message is the answer: resume it.
    payload = Command(resume=prompt) if ss.waiting else {"messages": [("user", prompt)]}
    with st.chat_message("assistant"):
        trace, kind, text = [], "answer", ""
        with st.status("🧠 Analyzing…", expanded=True) as status:
            try:
                for kind, text in stream_turn(graph, payload, config):
                    if kind == "trace":
                        trace.append(text)
                        st.text(text)
                        if " · " in text:  # e.g. "📄 Reading documents · search_documents(...)"
                            status.update(label=text.split(" · ")[0] + "…")
                status.update(label="Reasoning trace", state="complete", expanded=False)
            except Exception as err:
                status.update(label="Error", state="error")
                kind, text = "answer", f"⚠️ Something went wrong: {err}. Starting a new chat."
                ss.thread_id = str(uuid.uuid4())
        ss.waiting = kind == "ask"
        reply = f"🙋 **I need your input:** {text}" if ss.waiting else text
        st.markdown(reply)
    ss.history.append({"role": "assistant", "content": reply, "trace": trace})
