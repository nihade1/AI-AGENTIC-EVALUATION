# 🤖 Agentic RAG on AWS Documentation (LangGraph + Ollama)

An **Agentic RAG** (Retrieval-Augmented Generation) system that answers questions about
**AWS** services (Amazon S3, Elastic Load Balancing, Amazon RDS) from the official
documentation, running **100% locally** thanks to Ollama.

Built for an end-of-module evaluation (Master IIBDCC – SMA & IAD). The agent is implemented
**with LangGraph** (not LangChain's `create_agent`), so the reasoning loop is fully
hand-built: decision making, retrieval, relevance grading, and query rewriting.

> ⚠️ The source documents are in English, so **questions must be asked in English**.

---

## 🧠 Agent Architecture

The agent is a **LangGraph graph**. For each question, it decides whether to use its tools,
retrieves the relevant passages, **grades their relevance**, then generates the answer (or
rewrites the question and tries again).

![Agent graph](graph.png)

```
START → agent → (tool?) → retrieve → (relevant?) → generate → END
          │                              │
        (no) → END                    (no) → rewrite → (back to agent)
```

| Element | Role |
|---|---|
| **State** | Working memory passed between steps (messages + rewrite counter) |
| **`agent` node** | The LLM decides: answer directly or call a tool |
| **`retrieve` node** | Runs the search tool against the vector store |
| **`documents_pertinents` decision** | The LLM judges whether the passages are relevant → `generate` or `rewrite` |
| **`generate` node** | Writes the final answer from the passages, citing sources |
| **`rewrite` node** | Reformulates the question and loops back (max 2 times) |
| **Memory** | `MemorySaver` (checkpointer): the agent remembers the conversation |

---

## 📁 Project Structure

```
Ai-Agentic-Evaluation/
├── data/                  # Source documents (official AWS PDFs: S3, ELB, RDS)
├── chroma_db/             # Generated vector store (not versioned)
├── config.py              # Central configuration (models, paths, settings)
├── ingestion.py           # Preprocessing: PDF → chunks → embeddings → Chroma
├── retriever.py           # Opens the vector store (shared helper)
├── tools.py               # Agent tools (doc search + topic listing)
├── graph.py               # The Agentic RAG agent (LangGraph)
├── rag_simple.py          # Simple RAG version (baseline, no agent)
├── visualize.py           # Generates the graph image (graph.png)
├── evaluation.py          # Evaluation over 20 questions (10 simple + 10 complex)
├── app.py                 # Gradio web interface (chat + evaluation)
├── test_setup.py          # Installation check
├── test_search.py         # Quick retrieval test
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

**Prerequisites:** [Python](https://www.python.org/) 3.10+ and [Ollama](https://ollama.com/) installed.

```bash
# 1. Clone the project
git clone <repository-url>
cd Ai-Agentic-Evaluation

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows (PowerShell)
# source .venv/bin/activate         # Linux / macOS

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Download the Ollama models
ollama pull llama3.2:3b             # the LLM (answers)
ollama pull nomic-embed-text        # the embedding model (search)
```

---

## 🚀 Usage

```bash
# 1. (Once) Build the vector store from the PDFs
python ingestion.py

# 2. Launch the web interface (chat + evaluation)
python app.py
#    then open http://127.0.0.1:7860

# Other useful scripts:
python graph.py            # test the agent from the command line
python visualize.py        # regenerate the graph image
python evaluation.py       # run the full evaluation (20 questions)
python evaluation.py 1     # quick test (1 simple + 1 complex question)
```

---

## 📊 Evaluation

The system was evaluated on **10 simple + 10 complex questions**. For each question we
measure the **response time**, the **retrieved documents** (relevance), and the **generated
answer** (quality). Detailed results are in `resultats_evaluation.md` / `.csv`.

| Metric | Result |
|---|---|
| Average time (simple questions) | ~71 s |
| Average time (complex questions) | ~103 s |
| Document relevance | Good (the correct guide is retrieved for each question) |

---

## 🛠️ Tech Stack

- **LangGraph** — agent orchestration (graph, state, memory)
- **LangChain** — RAG building blocks (documents, tools, prompts)
- **Ollama** — local model execution (`llama3.2:3b`, `nomic-embed-text`)
- **Chroma** — vector database
- **Gradio** — web interface
- **pypdf** — PDF parsing

---

## ⚠️ Limitations & Future Improvements

- The local model `llama3.2:3b` (chosen for speed on CPU) synthesizes less well than a larger
  model; some answers remain shallow. Switching to `llama3.1:8b` improves quality (at the cost
  of speed).
- Retrieval could be refined (increase `TOP_K`, add passage re-ranking) to better capture very
  specific content (step-by-step procedures).
- The corpus is intentionally reduced (first pages of the large guides) to limit vectorization
  time; it could be extended.
