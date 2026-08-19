import streamlit as st
import subprocess
import sys

st.set_page_config(page_title="LocalMind — AI Chatbot Suite", page_icon="🧠", layout="centered")

st.title("🧠 LocalMind — AI Chatbot Suite")
st.markdown("Choose a chatbot mode to launch in a new browser tab.")

st.divider()

apps = [
    {
        "name": "💬 Basic Chatbot",
        "file": "streamlit_frontend.py",
        "port": 8501,
        "desc": "Simple conversational chatbot with in-memory history.",
    },
    {
        "name": "⚡ Streaming Chatbot",
        "file": "streamlit_frontend_streaming.py",
        "port": 8502,
        "desc": "Same as basic but responses stream token by token.",
    },
    {
        "name": "🗄️ Database Chatbot",
        "file": "streamlit_frontend_database.py",
        "port": 8503,
        "desc": "Persistent chat history saved to SQLite. Multiple threads supported.",
    },
    {
        "name": "🔧 Tool Chatbot",
        "file": "streamlit_frontend_tool.py",
        "port": 8504,
        "desc": "Chatbot with DuckDuckGo search, stock price lookup, and calculator.",
    },
    {
        "name": "📄 RAG Chatbot (PDF)",
        "file": "streamlit_rag_frontend.py",
        "port": 8505,
        "desc": "Upload a PDF and chat with it. Also has search, stock, and calculator tools.",
    },
]

for app in apps:
    with st.container(border=True):
        col1, col2 = st.columns([3, 1])
        with col1:
            st.subheader(app["name"])
            st.caption(app["desc"])
            st.code(f'python -m streamlit run {app["file"]} --server.port {app["port"]}', language="bash")
        with col2:
            st.write("")
            st.write("")
            if st.button("Launch ▶", key=app["file"], use_container_width=True):
                subprocess.Popen(
                    [sys.executable, "-m", "streamlit", "run", app["file"],
                     "--server.port", str(app["port"]),
                     "--server.headless", "true"],
                    cwd=None
                )
                st.success(f"Launched on http://localhost:{app['port']}")
                st.markdown(f"[Open → http://localhost:{app['port']}](http://localhost:{app['port']})")

st.divider()
st.caption("All apps use Gemini 3.6 Flash via the Google Generative AI API.")
