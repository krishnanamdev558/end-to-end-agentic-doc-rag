# End-to-End Agentic RAG Document Search

An end-to-end Retrieval-Augmented Generation (RAG) document search application built with **LangGraph**, **LangChain**, **Groq**, **FastEmbed**, **FAISS**, and **Streamlit**. The system ingests web articles and local documents into a FAISS vector store and uses a LangGraph-orchestrated **ReAct agent** capable of querying both the indexed corpus and Wikipedia to answer user questions.

---

## Features

- **Agentic RAG Workflow (LangGraph)**: Orchestrates retrieval and response generation as a compiled `StateGraph` backed by a Pydantic `RAGState`.
- **ReAct Agent with Dual Tools**:
  - `retriever`: Searches the indexed FAISS vector store for relevant document chunks.
  - `wikipedia`: Queries English Wikipedia (`top_k_results=3`) for general knowledge when needed.
- **Document Ingestion Pipeline**: Supports loading web pages (`WebBaseLoader`), PDF directories (`PyPDFDirectoryLoader`), and plain text files (`TextLoader`), split with `RecursiveCharacterTextSplitter`.
- **FAISS Vector Store**: Embeds document chunks locally with FastEmbed's ONNX runtime and serves similarity retrieval via `FAISS`.
- **Two Interfaces**:
  - **Streamlit Web UI (`streamlit_app.py`)**: Interactive search interface with cached system initialization, expandable source document previews, response latency tracking, and recent search history (last 3 queries).
  - **CLI & Interactive Mode (`main.py`)**: Runs a set of built-in example questions and provides an optional interactive terminal Q&A loop.
- **Swappable Node Implementations**: Includes both an agentic ReAct responder (`src/node/reactnode.py`, active by default) and a standard context-prompted responder (`src/node/nodes.py`).

---

## Architecture

### Data Ingestion & Workflow

```mermaid
flowchart LR
    A["Sources (URLs / data/ PDFs)"] --> B["DocumentProcessor\n(Load & Split: 500/50)"]
    B --> C["VectorStore\n(FastEmbed ONNX + FAISS)"]
    C --> D["Retriever"]

    Q["User Question"] --> R["Graph Node: retriever\n(retrieve_docs)"]
    R --> G["Graph Node: responder\n(ReAct Agent)"]
    G <-->|"Tool Call"| T1["retriever tool"]
    G <-->|"Tool Call"| T2["wikipedia tool"]
    T1 -.-> D
    G --> E["Final Answer (RAGState)"]
```

### Graph Execution (`src/graph_builder/graph_builder.py`)

1. **`retriever` node**: Invokes the FAISS retriever with `state.question` and populates `RAGState.retrieved_docs`.
2. **`responder` node**: Runs a LangGraph prebuilt ReAct agent (`create_react_agent`) using Groq's `llama-3.3-70b-versatile` model with the `retriever` and `wikipedia` tools to synthesize `RAGState.answer`.

---

## Project Structure

```text
.
├── main.py                                  # CLI entry point (example queries + interactive mode)
├── streamlit_app.py                         # Streamlit web application
├── requirements.txt                         # Python dependencies
├── data/
│   ├── attention.pdf                        # Sample PDF document ("Attention Is All You Need")
│   └── url.txt                              # Reference list of default blog URLs
└── src/
    ├── config/
    │   └── config.py                        # Environment loading, LLM init, chunking & URL defaults
    ├── document_ingestion/
    │   └── document_processor.py            # Web, PDF, and TXT loaders + text splitter
    ├── vectorstore/
    │   └── vectorstore.py                   # FAISS vector store & retriever wrapper
    ├── state/
    │   └── rag_state.py                     # Pydantic RAGState (question, retrieved_docs, answer)
    ├── node/
    │   ├── reactnode.py                     # Active RAGNodes with ReAct agent (retriever + wikipedia)
    │   └── nodes.py                         # Basic RAGNodes (direct LLM prompt without tools)
    └── graph_builder/
        └── graph_builder.py                 # LangGraph StateGraph builder & runner
```

---

## Tech Stack

- **Orchestration**: `langgraph`, `langchain`, `langchain-community`, `langchain-groq`
- **LLM & Embeddings**: `langchain-groq` (`llama-3.3-70b-versatile`) and `fastembed` (local ONNX embeddings)
- **Vector Store**: `faiss-cpu`
- **Web Scraping & Tools**: `beautifulsoup4`, `requests`, `wikipedia`
- **UI & Config**: `streamlit`, `pydantic`, `python-dotenv`

---

## Getting Started

### 1. Prerequisites

- Python 3.9+
- A Groq API key

### 2. Installation

Clone the repository and navigate to the project directory, then create a virtual environment and install dependencies:

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Environment Configuration

Create a `.env` file in the project root directory with your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

The first run downloads the local `BAAI/bge-small-en-v1.5` embedding model.

---

## Usage

### Streamlit Web Application

Launch the web UI:

```bash
streamlit run streamlit_app.py
```

1. On startup, the app initializes the LLM, processes the configured URLs (and PDFs in `data/`), builds the FAISS index, and compiles the LangGraph workflow (cached via `@st.cache_resource`).
2. Enter a question in the search bar and click **Search**.
3. View the generated answer, expand **Source Documents** to inspect retrieved chunks, check response time, and review your last 3 searches under **Recent Searches**.

### CLI / Interactive Mode

Run the command-line script:

```bash
python main.py
```

This will:
1. Initialize the `AgenticRAG` pipeline.
2. Execute three built-in example questions covering autonomous agents and video diffusion models.
3. Prompt you to enter an interactive Q&A loop (`y/n`), where you can ask custom questions or type `quit` / `exit` / `q` to exit.

---

## Configuration

Core settings are defined in `src/config/config.py`:

| Setting | Default Value | Description |
| :--- | :--- | :--- |
| `LLM_MODEL` | `"llama-3.3-70b-versatile"` | Chat model initialized via LangChain's `ChatGroq` integration |
| `CHUNK_SIZE` | `500` | Character size per chunk in `RecursiveCharacterTextSplitter` |
| `CHUNK_OVERLAP` | `50` | Character overlap between consecutive chunks |
| `DEFAULT_URLS` | Lilian Weng's blog posts (`2023-06-23-agent`, `2024-04-12-diffusion-video`) | Default web articles ingested on startup |

### Notes on Data Loading

- **Local PDFs**: `DocumentProcessor.load_documents` loads any PDFs present in the `data/` directory (e.g., `data/attention.pdf`) alongside the configured URLs.
- **URLs File**: `main.py` checks for `data/urls.txt` and falls back to `Config.DEFAULT_URLS` if not found (the repository includes `data/url.txt` for reference).
- **Switching Responder Modes**: `src/graph_builder/graph_builder.py` imports `RAGNodes` from `src.node.reactnode`. To use simple context-only generation without the ReAct agent and Wikipedia tool, change that import to `src.node.nodes`.
