"""
config.py
=========
Single source of truth for every setting in RAG DocChat AI.

To customise the app:
  - Add/remove models  -> edit PROVIDER_MODELS
  - Change chunk size  -> edit CHUNK_SIZE / CHUNK_OVERLAP
  - Change default LLM -> edit DEFAULT_PROVIDER / DEFAULT_MODEL
  - Change embed model -> edit EMBEDDING_MODEL
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Directory paths ───────────────────────────────────────────
BASE_DIR        = Path(__file__).resolve().parent
UPLOAD_DIR      = BASE_DIR / "uploads"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
CHAT_HIST_DIR   = BASE_DIR / "chat_history"
STYLES_DIR      = BASE_DIR / "styles"

for _d in [UPLOAD_DIR, VECTORSTORE_DIR, CHAT_HIST_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ── FAISS index path ──────────────────────────────────────────
FAISS_INDEX_PATH = str(VECTORSTORE_DIR / "rag_index")

# ── File upload ───────────────────────────────────────────────
SUPPORTED_EXTENSIONS = [".pdf", ".docx", ".doc", ".txt"]
MAX_FILE_SIZE_MB     = int(os.getenv("MAX_FILE_SIZE_MB", "50"))
MAX_FILE_SIZE_BYTES  = MAX_FILE_SIZE_MB * 1024 * 1024

# ── Text splitting ────────────────────────────────────────────
CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE",    "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# ── Embeddings ────────────────────────────────────────────────
EMBEDDING_MODEL  = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")

# ── Retrieval ─────────────────────────────────────────────────
RETRIEVER_K = int(os.getenv("RETRIEVER_K", "4"))

# ── Ollama ────────────────────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# ── API keys ──────────────────────────────────────────────────
GROQ_API_KEY       = os.getenv("GROQ_API_KEY",       "")
SAMBANOVA_API_KEY  = os.getenv("SAMBANOVA_API_KEY",  "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

# ── LLM provider -> model map ─────────────────────────────────
PROVIDER_MODELS = {
    "Groq (Free)": [
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile",
        "mixtral-8x7b-32768",
        "gemma2-9b-it",
    ],
    "SambaNova (Free)": [
        "Meta-Llama-3.3-70B-Instruct",
        "Meta-Llama-3.1-8B-Instruct",
        "Qwen2.5-72B-Instruct",
        "DeepSeek-R1",
    ],
    "OpenRouter": [
        "deepseek/deepseek-chat",
        "deepseek/deepseek-r1",
        "meta-llama/llama-3.1-8b-instruct:free",
        "mistralai/mistral-7b-instruct:free",
    ],
    "Ollama (Local)": [
        "llama3.2",
        "llama3.1",
        "mistral",
        "phi3",
        "gemma2",
    ],
}

DEFAULT_PROVIDER = "Groq (Free)"
DEFAULT_MODEL    = "llama-3.1-8b-instant"

PROVIDER_INFO = {
    "Groq (Free)"     : "🔑 Free key -> console.groq.com/keys",
    "SambaNova (Free)": "🔑 Free key -> cloud.sambanova.ai",
    "OpenRouter"      : "🔑 Free key -> openrouter.ai/keys",
    "Ollama (Local)"  : "💻 Run: ollama serve | ollama pull llama3.2",
}

# ── Logging ───────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")