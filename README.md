# LocalMind — Local AI Chatbot Suite

A collection of AI chatbot applications built with **LangGraph**, **LangChain**, and **Streamlit**, running fully locally using **Ollama** — no API keys or internet connection required after setup.

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Ollama Setup](#ollama-setup)
- [Running the Apps](#running-the-apps)
- [App Descriptions](#app-descriptions)
  - [1. Basic Chatbot](#1-basic-chatbot)
  - [2. Streaming Chatbot](#2-streaming-chatbot)
  - [3. Database Chatbot](#3-database-chatbot)
  - [4. Tool Chatbot](#4-tool-chatbot)
  - [5. RAG Chatbot (PDF)](#5-rag-chatbot-pdf)
- [Backend Descriptions](#backend-descriptions)
- [How LangGraph Works](#how-langgraph-works)
- [Data Storage](#data-storage)
- [Models Used](#models-used)
- [Troubleshooting](#troubleshooting)

---

## Overview

This project demonstrates five different chatbot patterns using LangGraph's stateful graph execution framework:

| App | Features |
|-----|----------|
| Basic Chatbot | Simple Q&A with in-memory history |
| Streaming Chatbot | Token-by-token streaming responses |
| Database Chatbot | Persistent multi-thread history in SQLite |
| Tool Chatbot | Web search + stock prices + calculator |
| RAG Chatbot | Upload a PDF and chat with its contents |

All apps run **100% locally** using Ollama. No OpenAI, Gemini, or any other cloud API is needed.

---

## Project Structure

```
chatbot-in-langgraph-main/
│
├── launcher.py                      # Central launcher — start any app from one UI
│
├── Backend Files (LangGraph logic)
│   ├── langgraph_backend.py         # Basic chatbot backend
│   ├── langgraph_database_backend.py# Database-persistent chatbot backend
│   ├── langgraph_tool_backend.py    # Tool-enabled chatbot backend
│   ├── langgraph_mcp_backend.py     # MCP (Model Context Protocol) backend
│   └── langraph_rag_backend.py      # RAG (PDF) chatbot backend
│
├── Frontend Files (Streamlit UI)
│   ├── streamlit_frontend.py        # Basic chatbot UI
│   ├── streamlit_frontend_streaming.py  # Streaming chatbot UI
│   ├── streamlit_frontend_database.py   # Database chatbot UI
│   ├── streamlit_frontend_tool.py       # Tool chatbot UI
│   └── streamlit_rag_frontend.py        # RAG chatbot UI
│
├── chatbot.db                       # SQLite database (auto-created, stores chat history)
├── .env                             # Environment variables (no keys needed for local setup)
└── requirements.txt                 # Python dependencies
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     Streamlit UI                         │
│  (User types message → sends to backend → shows reply)   │
└───────────────────────────┬─────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────┐
│                   LangGraph Backend                       │
│                                                          │
│   START → [chat_node] → (tools?) → [tool_node] → END    │
│                                                          │
│   StateGraph manages:                                    │
│   - Message history (add_messages)                       │
│   - Conditional routing (use tools or respond directly)  │
│   - Checkpointing (save/restore state per thread)        │
└───────────────────────────┬─────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────┐
│                    Ollama (Local LLM)                     │
│                                                          │
│   gemma2:27b     → chat_node (conversation)              │
│   llama3.1:8b    → tool_node (when tools are needed)     │
│   nomic-embed-text → embeddings (RAG only)               │
└─────────────────────────────────────────────────────────┘
```

---

## Prerequisites

- **Python 3.10+**
- **64GB RAM** recommended (for `gemma2:27b`)
- **Ollama** installed on your machine
- **Git** (optional, for cloning)

---

## Installation

### Step 1 — Clone or download the project

```bash
git clone https://github.com/your-username/chatbot-in-langgraph.git
cd chatbot-in-langgraph
```

### Step 2 — Install Python dependencies

```bash
python -m pip install langchain langgraph langchain-openai langchain-core streamlit python-dotenv langchain-text-splitters langgraph-checkpoint-sqlite langchain-google-genai langchain-community faiss-cpu pypdf ddgs langchain-ollama
```

### Step 3 — Install Ollama

Download the installer from [https://ollama.com/download](https://ollama.com/download) and run it.

---

## Ollama Setup

After installing Ollama, pull the required models. Open a terminal and run:

```bash
# Main chat model (27B — excellent quality, needs 16GB+ RAM)
ollama pull gemma2:27b

# Tool-capable model (used for search, calculator, stock tools)
ollama pull llama3.1:8b

# Embedding model (used only by the RAG chatbot)
ollama pull nomic-embed-text
```

> **Note:** `gemma2:27b` is about 16GB download. `llama3.1:8b` is about 4.7GB. `nomic-embed-text` is only 274MB.

Verify models are downloaded:
```bash
ollama list
```

Ollama runs as a background service automatically after install. If it is not running:
```bash
ollama serve
```

---

## Running the Apps

### Option A — Use the Launcher (Recommended)

The launcher lets you start any app with a single click from one dashboard:

```bash
python -m streamlit run launcher.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser. Click **Launch ▶** next to any app.

### Option B — Run apps individually

```bash
# Basic chatbot
python -m streamlit run streamlit_frontend.py

# Streaming chatbot
python -m streamlit run streamlit_frontend_streaming.py

# Database chatbot (persistent history)
python -m streamlit run streamlit_frontend_database.py

# Tool chatbot (search, calculator, stocks)
python -m streamlit run streamlit_frontend_tool.py

# RAG chatbot (PDF upload)
python -m streamlit run streamlit_rag_frontend.py
```

Each app runs on a different port so you can run all of them at the same time:

| App | Default Port |
|-----|-------------|
| launcher.py | 8501 |
| streamlit_frontend.py | 8501 |
| streamlit_frontend_streaming.py | 8502 |
| streamlit_frontend_database.py | 8503 |
| streamlit_frontend_tool.py | 8504 |
| streamlit_rag_frontend.py | 8505 |

---

## App Descriptions

### 1. Basic Chatbot

**File:** `streamlit_frontend.py` + `langgraph_backend.py`

The simplest chatbot. You type a message, it sends to `gemma2:27b` via Ollama, and displays the full response at once.

**Features:**
- Single conversation thread (thread-id: `thread-1`)
- In-memory chat history (resets when you restart the app)
- Uses `InMemorySaver` as the checkpointer

**How it works:**
1. User types a message
2. Message is sent to `chatbot.invoke()`
3. LangGraph runs through `START → chat_node → END`
4. `chat_node` calls `llm.invoke(messages)` with full history
5. Response is displayed

---

### 2. Streaming Chatbot

**File:** `streamlit_frontend_streaming.py` + `langgraph_backend.py`

Same as the basic chatbot but responses appear **token by token** as the model generates them, instead of waiting for the full response.

**Features:**
- Real-time streaming output using `chatbot.stream()` with `stream_mode='messages'`
- Uses `st.write_stream()` to display tokens as they arrive
- Better user experience for long responses

**How it works:**
1. User types a message
2. `chatbot.stream()` is called with `stream_mode='messages'`
3. Each chunk from the model is yielded and displayed immediately
4. `extract_text()` handles both plain string and structured content formats

---

### 3. Database Chatbot

**File:** `streamlit_frontend_database.py` + `langgraph_database_backend.py`

A chatbot with **persistent conversation history** stored in a SQLite database. Conversations survive app restarts and you can manage multiple threads.

**Features:**
- Multiple conversation threads (each gets a unique UUID)
- Conversations saved to `chatbot.db` — survive app restarts
- Sidebar shows all past conversations
- Click any past conversation to reload it
- "New Chat" button starts a fresh thread
- Uses `SqliteSaver` as the checkpointer

**How it works:**
1. Each chat session has a unique `thread_id` (UUID)
2. All messages are saved to SQLite via `SqliteSaver`
3. On reload, `retrieve_all_threads()` fetches all thread IDs from the DB
4. Clicking a thread calls `chatbot.get_state()` to restore the full message history

---

### 4. Tool Chatbot

**File:** `streamlit_frontend_tool.py` + `langgraph_tool_backend.py`

A chatbot that can use external **tools** to answer questions that require real-world data.

**Features:**
- Multiple conversation threads with SQLite persistence
- **DuckDuckGo Web Search** — searches the internet for current information
- **Stock Price Lookup** — fetches real-time stock prices via Alpha Vantage API
- **Calculator** — performs arithmetic operations (add, sub, mul, div)
- Shows a `🔧 Using tool...` status indicator when a tool is running
- Tool results are shown as collapsible status boxes

**Available Tools:**

| Tool | What it does | Example query |
|------|-------------|---------------|
| `DuckDuckGoSearchRun` | Searches the web | "What is the latest news about AI?" |
| `get_stock_price` | Fetches stock price | "What is the price of AAPL?" |
| `calculator` | Math operations | "What is 1234 multiplied by 5678?" |

**How it works:**
1. LLM receives the user message
2. LangGraph uses `tools_condition` to decide: respond directly OR call a tool
3. If a tool is needed → routes to `tool_node` → executes the tool → returns result to LLM
4. LLM uses the tool result to form the final response
5. The graph loops: `chat_node → tools → chat_node → END`

---

### 5. RAG Chatbot (PDF)

**File:** `streamlit_rag_frontend.py` + `langraph_rag_backend.py`

The most advanced chatbot. Upload a PDF and ask questions about its contents. Also includes all the tools from the Tool Chatbot.

**Features:**
- **PDF Upload** — upload any text-based PDF
- **RAG (Retrieval-Augmented Generation)** — extracts text, chunks it, creates vector embeddings, and stores in FAISS
- Answers questions grounded in the PDF content
- Multiple conversation threads with SQLite persistence
- Includes all tools: web search, stock price, calculator
- Shows indexing status while processing the PDF
- Displays document metadata (filename, pages, chunks)

**How RAG works (step by step):**

```
PDF Upload
    │
    ▼
PyPDFLoader extracts text from all pages
    │
    ▼
RecursiveCharacterTextSplitter splits into chunks
(chunk_size=1000, overlap=200 characters)
    │
    ▼
OllamaEmbeddings (nomic-embed-text) converts
each chunk into a vector (numerical representation)
    │
    ▼
FAISS vector store indexes all vectors in memory
    │
    ▼
User asks a question
    │
    ▼
rag_tool converts the question to a vector,
finds the 4 most similar chunks (k=4)
    │
    ▼
Retrieved chunks are passed to gemma2:27b
as context to generate a grounded answer
```

**Tools in RAG chatbot:**

| Tool | What it does |
|------|-------------|
| `rag_tool` | Retrieves relevant sections from uploaded PDF |
| `DuckDuckGoSearchRun` | Searches the web |
| `get_stock_price` | Fetches stock prices |
| `calculator` | Arithmetic operations |

> **Important:** The PDF index is stored in memory only. If you restart the app, you need to re-upload the PDF. Chat history in SQLite persists across restarts.

> **Note:** Only text-based PDFs work. Scanned/image PDFs will fail because there is no extractable text.

---

## Backend Descriptions

### `langgraph_backend.py`

The simplest backend. Defines a single-node LangGraph graph:

```python
START → chat_node → END
```

- Uses `InMemorySaver` — history lives only while the app is running
- Model: `gemma2:27b`

---

### `langgraph_database_backend.py`

Same as the basic backend but uses `SqliteSaver` for persistence:

```python
START → chat_node → END
```

- Saves every message to `chatbot.db`
- `retrieve_all_threads()` lists all conversation IDs from the database
- Model: `gemma2:27b`

---

### `langgraph_tool_backend.py`

Adds tool support with conditional routing:

```python
START → chat_node → (if tools needed) → tool_node → chat_node → END
                  → (if no tools)     → END
```

- `llm.bind_tools(tools)` tells the model which tools are available
- `tools_condition` checks if the model's response includes a tool call
- `ToolNode` executes the tool and returns the result
- Model: `llama3.1:8b` (gemma2 does not support tool calling)

---

### `langraph_rag_backend.py`

The most complex backend. Combines RAG retrieval with tool calling:

```python
START → chat_node → (if tools/rag needed) → tool_node → chat_node → END
                  → (if direct response)  → END
```

Key components:
- `ingest_pdf()` — loads, splits, embeds, and indexes a PDF into FAISS
- `_THREAD_RETRIEVERS` — dictionary storing one FAISS retriever per thread
- `rag_tool` — LangChain tool that queries the FAISS index
- `OllamaEmbeddings(model="nomic-embed-text")` — local embedding model
- Model: `gemma2:27b` (with `llama3.1:8b` for tool-calling version)

---

## How LangGraph Works

LangGraph is a framework for building stateful multi-step AI agents using a **directed graph** structure.

### Key Concepts

**StateGraph** — defines the workflow as a graph of nodes and edges:
```python
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)   # add a processing step
graph.add_edge(START, "chat_node")       # connect nodes
graph.add_edge("chat_node", END)         # define exit
chatbot = graph.compile(checkpointer=checkpointer)
```

**State** — a typed dictionary passed between nodes:
```python
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
```
The `add_messages` reducer automatically appends new messages to the list instead of replacing them.

**Checkpointer** — saves the graph state after each step:
- `InMemorySaver` — fast, temporary, lost on restart
- `SqliteSaver` — persistent, survives restarts, stored in `chatbot.db`

**Thread ID** — each conversation gets a unique `thread_id`. The checkpointer uses it to save and restore the correct conversation state:
```python
config = {"configurable": {"thread_id": "my-unique-thread"}}
chatbot.invoke(input, config=config)
```

**Conditional Edges** — route to different nodes based on logic:
```python
graph.add_conditional_edges("chat_node", tools_condition)
# tools_condition returns "tools" if model called a tool, or END if not
```

---

## Data Storage

| Data | Storage | Location | Persists? |
|------|---------|----------|-----------|
| Chat messages (basic) | RAM | `InMemorySaver` | No |
| Chat messages (database/tool/RAG) | SQLite | `chatbot.db` | Yes |
| PDF text chunks + FAISS vectors | RAM | `_THREAD_RETRIEVERS` dict | No |
| PDF metadata (filename, pages) | RAM | `_THREAD_METADATA` dict | No |

To view the SQLite database, use:
- **DB Browser for SQLite** — [https://sqlitebrowser.org](https://sqlitebrowser.org)
- **VS Code extension** — "SQLite Viewer" by Florian Klampfer
- **Python script:**
  ```python
  import sqlite3
  conn = sqlite3.connect("chatbot.db")
  cursor = conn.cursor()
  cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
  print(cursor.fetchall())
  ```

---

## Models Used

| Model | Purpose | Size | Pull Command |
|-------|---------|------|-------------|
| `gemma2:27b` | Main chat model | ~16GB | `ollama pull gemma2:27b` |
| `llama3.1:8b` | Tool-calling model | ~4.7GB | `ollama pull llama3.1:8b` |
| `nomic-embed-text` | PDF embeddings (RAG) | ~274MB | `ollama pull nomic-embed-text` |

### Why two chat models?

- `gemma2:27b` is an excellent conversational model but **does not support tool calling**
- `llama3.1:8b` supports tool calling (function calling) which is required for the Tool and RAG backends
- The basic and database backends use `gemma2:27b` since they do not need tools

---

## Troubleshooting

### `ollama: command not found`
Ollama is not installed or not in your PATH. Download from [https://ollama.com/download](https://ollama.com/download) and restart your terminal.

### `connection refused` / `cannot connect to Ollama`
Ollama is not running. Start it with:
```bash
ollama serve
```

### `gemma2:27b does not support tools`
This is expected. Only the basic and database backends use `gemma2:27b`. The tool and RAG backends use `llama3.1:8b` which supports tool calling.

### `This server does not support embeddings`
You are using a chat model for embeddings. Make sure `nomic-embed-text` is pulled:
```bash
ollama pull nomic-embed-text
```

### `streamlit: command not found`
Run Streamlit via Python:
```bash
python -m streamlit run launcher.py
```

### PDF upload fails with `IndexError: list index out of range`
The PDF has no extractable text — it is likely a scanned document. Only text-based PDFs are supported.

### PDF upload fails with `Could not extract any text`
Same as above — the PDF is image-based. Convert it to text-based PDF first using OCR software.

### Slow responses
- `gemma2:27b` is a large model. On CPU it can take 30-60 seconds per response.
- If you have an Nvidia GPU, Ollama will use it automatically for much faster responses.
- For faster responses, switch to `llama3.1:8b` or `gemma2:2b` in the backend files.

---

## Tech Stack

| Technology | Purpose |
|-----------|---------|
| [LangGraph](https://github.com/langchain-ai/langgraph) | Stateful agent framework |
| [LangChain](https://github.com/langchain-ai/langchain) | LLM abstractions and tools |
| [Streamlit](https://streamlit.io) | Web UI framework |
| [Ollama](https://ollama.com) | Local LLM runtime |
| [FAISS](https://github.com/facebookresearch/faiss) | Vector similarity search |
| [SQLite](https://www.sqlite.org) | Conversation persistence |
| [DuckDuckGo Search](https://pypi.org/project/ddgs/) | Web search tool |
| [Alpha Vantage](https://www.alphavantage.co) | Stock price API |
