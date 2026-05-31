<<<<<<< HEAD
# 📚 Multi-Document RAG Chatbot

> A production-ready Conversational AI system powered by **LangChain**, **FAISS**, and **Streamlit** that lets you chat with your PDF, DOCX, and TXT documents.

---

## ✨ Features

| Feature | Details |
|---|---|
| 📄 Multi-format support | PDF (pdfplumber + PyPDF2 fallback), DOCX, TXT |
| 🧠 Semantic embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| 🗂️ Vector storage | FAISS (local, persistent, incremental) |
| 🤖 LLM providers | OpenAI · Mistral · Ollama (local) |
| 💬 Conversational memory | `ConversationBufferWindowMemory` per session |
| 📎 Source citations | Page-level citations for every answer |
| 📥 Chat export | Download history as CSV or TXT |
| 🔄 Dynamic model switching | Change provider/model from the UI |
| 🎨 Dark modern UI | Custom Streamlit CSS theme |
| 🛡️ Production error handling | Retries, fallbacks, logging to rotating file |

---

## 🏗️ Architecture

```
User Uploads Documents
        │
        ▼
DocumentLoader (PDF / DOCX / TXT)
        │
        ▼
RecursiveCharacterTextSplitter
  (chunk_size=1000, overlap=200)
        │
        ▼
HuggingFaceEmbeddings
  (all-MiniLM-L6-v2)
        │
        ▼
FAISS Vector Index  ◄──── persisted to faiss_index/
        │
        ▼
MMR Retriever (top-5 diverse chunks)
        │
        ▼
ConversationalRetrievalChain
  ├── Condense question prompt
  ├── QA prompt (anti-hallucination)
  └── ConversationBufferWindowMemory
        │
        ▼
LLM (OpenAI / Mistral / Ollama)
        │
        ▼
Answer + Source Citations → Streamlit UI
```

---

## 📁 Project Structure

```
rag-chatbot/
├── app.py                  # Streamlit entry point
├── config.py               # All constants & env-driven settings
├── requirements.txt
├── .env.example
├── README.md
│
├── utils/
│   ├── __init__.py
│   ├── logger.py           # Rotating-file + console logger
│   ├── document_loader.py  # PDF / DOCX / TXT loaders
│   ├── text_splitter.py    # RecursiveCharacterTextSplitter wrapper
│   ├── embeddings.py       # HuggingFace model (cached singleton)
│   ├── vector_store.py     # FAISS create / save / load / merge
│   ├── retriever.py        # Similarity / MMR / MultiQuery retrievers
│   ├── llm_handler.py      # OpenAI / Mistral / Ollama factory
│   ├── memory.py           # ConversationBufferWindowMemory helpers
│   ├── prompt_template.py  # QA + condense + summarise prompts
│   ├── rag_chain.py        # ConversationalRetrievalChain assembler
│   └── helpers.py          # Citations, export, misc utilities
│
├── data/                   # (optional) pre-placed documents
├── faiss_index/            # Persisted FAISS index files
├── logs/                   # Rotating log files
└── assets/                 # Screenshots, icons
```

---

## 🚀 Quick Start

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/your-org/rag-chatbot.git
cd rag-chatbot
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** The first run downloads the `all-MiniLM-L6-v2` model (~90 MB) from HuggingFace.

### 3. Configure environment variables

```bash
cp .env.example .env
# Edit .env and add your API keys
```

### 4. Run the app

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 🔑 Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `OPENAI_API_KEY` | If using OpenAI | — | OpenAI secret key (`sk-…`) |
| `MISTRAL_API_KEY` | If using Mistral | — | Mistral API key |
| `OLLAMA_BASE_URL` | If using Ollama | `http://localhost:11434` | Local Ollama server |
| `LOG_LEVEL` | No | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |

---

## 🤖 Supported LLM Models

### OpenAI
- `gpt-3.5-turbo` (recommended — fast & cheap)
- `gpt-4o-mini`
- `gpt-4o`
- `gpt-4-turbo`

### Mistral
- `mistral-small-latest`
- `mistral-medium-latest`
- `mistral-large-latest`

### Ollama (local, free)
Pull a model first: `ollama pull llama3`
- `llama3`, `mistral`, `gemma2`, `phi3`, `codellama`

---

## 💡 Usage Tips

1. **Upload multiple documents** — the system merges them into a single FAISS index.
2. **Ask follow-up questions** — conversational memory tracks the last 10 turns.
3. **Toggle "Show source citations"** in the sidebar to see which page each answer came from.
4. **Export chat history** — download as CSV or TXT from the sidebar.
5. **Switch models mid-session** — the chain rebuilds automatically.

---

## 🔧 Configuration (`config.py`)

| Setting | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | `1000` | Characters per text chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `RETRIEVER_K` | `5` | Top-k documents to retrieve |
| `MAX_HISTORY_TURNS` | `10` | Memory window size |
| `LLM_TEMPERATURE` | `0.2` | LLM sampling temperature |
| `LLM_MAX_TOKENS` | `1024` | Maximum response tokens |

---

## 📸 Screenshots

> Place screenshots in `assets/` and update the paths below.

| Upload & Index | Chat Interface |
|---|---|
| *(assets/screenshot_sidebar.png)* | *(assets/screenshot_chat.png)* |

---

## 🛣️ Future Enhancements

- [ ] Hybrid BM25 + dense retrieval
- [ ] PDF metadata extraction panel
- [ ] Per-document summarisation tab
- [ ] LangSmith tracing integration
- [ ] Multi-user session support (Redis-backed memory)
- [ ] Docker / docker-compose setup
- [ ] Unit test suite (pytest)

---

## 📄 License

MIT — see `LICENSE` for details.
=======
# Rag-bot
>>>>>>> 00fd4ef1874bf6c04969e781a8319feab977e4d3
