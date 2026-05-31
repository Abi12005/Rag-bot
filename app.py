"""
app.py — RAG DocChat AI  |  Production Build
=============================================
Self-contained single file.
Run: streamlit run app.py
"""

# ── Standard library ──────────────────────────────────────────
import os, time, logging, json, re, tempfile
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Tuple

# ── Third-party ───────────────────────────────────────────────
import streamlit as st
from dotenv import load_dotenv

# ── LangChain (top-level — always available after pip install) ─
from langchain_core.documents import Document
from langchain_core.messages  import SystemMessage, HumanMessage, AIMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

load_dotenv()

# ══════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════
BASE_DIR        = Path(__file__).resolve().parent
UPLOAD_DIR      = BASE_DIR / "uploads"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
CHAT_HIST_DIR   = BASE_DIR / "chat_history"
STYLES_DIR      = BASE_DIR / "styles"

for _d in [UPLOAD_DIR, VECTORSTORE_DIR, CHAT_HIST_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

FAISS_INDEX_PATH     = str(VECTORSTORE_DIR / "rag_index")
SUPPORTED_EXTENSIONS = [".pdf", ".docx", ".doc", ".txt"]
MAX_FILE_SIZE_MB     = int(os.getenv("MAX_FILE_SIZE_MB", "50"))
MAX_FILE_SIZE_BYTES  = MAX_FILE_SIZE_MB * 1024 * 1024
CHUNK_SIZE           = int(os.getenv("CHUNK_SIZE",    "1000"))
CHUNK_OVERLAP        = int(os.getenv("CHUNK_OVERLAP", "200"))
EMBEDDING_MODEL      = os.getenv("EMBEDDING_MODEL",
                       "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DEVICE     = os.getenv("EMBEDDING_DEVICE", "cpu")
RETRIEVER_K          = int(os.getenv("RETRIEVER_K", "4"))
OLLAMA_BASE_URL      = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

GROQ_API_KEY       = os.getenv("GROQ_API_KEY",       "")
SAMBANOVA_API_KEY  = os.getenv("SAMBANOVA_API_KEY",  "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")



PROVIDER_MODELS = {
    # ── Free / no credit card ─────────────────────────────────
    "Groq (Free)": [
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile"
    ],
    "SambaNova (Free)": [
        "Meta-Llama-3.3-70B-Instruct",
        
    ],
    "OpenRouter": [
        "deepseek/deepseek-chat",
        "deepseek/deepseek-r1"
    ],
   
    # ── Local ─────────────────────────────────────────────────
    "Ollama (Local)": [
        "phi3:mini",      
        "tinyllama",        
        "gemma2:2b",      
        "llama3.2",       
        "llama3.1",       
              
    ],
}
DEFAULT_PROVIDER = "Groq (Free)"
DEFAULT_MODEL    = "llama-3.1-8b-instant"

PROVIDER_INFO = {
    "Groq"        : "🔑 Free key → console.groq.com/keys",
    "SambaNova"   : "🔑 Free key → cloud.sambanova.ai",
    "OpenRouter"         : "🔑 Free key → openrouter.ai/keys",
    "Ollama"     : "💻 ollama serve | phi3:mini (2.3GB) or tinyllama (1GB)",
}

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
HISTORY_TURNS = 6   # conversation turns kept in LLM context

# ── Logging ───────────────────────────────────────────────────
logging.basicConfig(
    level  = getattr(logging, LOG_LEVEL, logging.INFO),
    format = "%(asctime)s │ %(levelname)-7s │ %(name)s │ %(message)s",
)
logger = logging.getLogger("rag_dochat")

# ══════════════════════════════════════════════════════════════
#  PAGE CONFIG  (must be first Streamlit call)
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="RAG DocChat AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

def _load_css() -> None:
    css_path = STYLES_DIR / "main.css"
    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )
    else:
        logger.warning("styles/main.css not found — using default Streamlit theme.")

_load_css()

# ══════════════════════════════════════════════════════════════
#  AI PET  (inline SVG via st.markdown — no iframe, always visible)
# ══════════════════════════════════════════════════════════════
AI_PET_HTML = """
<style>
/* AI Pet — ONLY this element gets glow (not page-wide) */
.aipet-root {
  display:flex; align-items:center; justify-content:center;
  width:100%; padding:6px 0 2px; overflow:hidden;
}
.aipet-wrap {
  animation: aipet-float 3.4s ease-in-out infinite,
             aipet-glow  2.8s ease-in-out infinite;
}
@keyframes aipet-float {
  0%,100% { transform:translateY(0); }
  50%     { transform:translateY(-8px); }
}
@keyframes aipet-glow {
  0%,100% { filter:drop-shadow(0 0 6px rgba(59,130,246,.45)); }
  50%     { filter:drop-shadow(0 0 16px rgba(96,165,250,.70)); }
}
.aipet-el { transform-origin:72px 90px; animation:aipet-blL 5s ease-in-out infinite; }
.aipet-er { transform-origin:128px 90px; animation:aipet-blR 5s ease-in-out infinite .3s; }
@keyframes aipet-blL { 0%,85%,100%{transform:scaleY(1)} 90%{transform:scaleY(.06)} }
@keyframes aipet-blR { 0%,85%,100%{transform:scaleY(1)} 90%{transform:scaleY(.06)} }
.aipet-ant { animation:aipet-antP 2.1s ease-in-out infinite; }
@keyframes aipet-antP { 0%,100%{opacity:.55} 50%{opacity:1} }
.aipet-ck  { animation:aipet-ck 2.8s ease-in-out infinite; }
@keyframes aipet-ck  { 0%,100%{opacity:.2} 50%{opacity:.45} }
.aipet-r1  { animation:aipet-ro1 2.6s ease-out infinite;     transform-origin:100px 100px; }
.aipet-r2  { animation:aipet-ro2 2.6s ease-out infinite .86s; transform-origin:100px 100px; }
.aipet-r3  { animation:aipet-ro3 2.6s ease-out infinite 1.72s;transform-origin:100px 100px; }
@keyframes aipet-ro1 { 0%{transform:scale(.72);opacity:.40}100%{transform:scale(1.9);opacity:0} }
@keyframes aipet-ro2 { 0%{transform:scale(.72);opacity:.26}100%{transform:scale(2.1);opacity:0} }
@keyframes aipet-ro3 { 0%{transform:scale(.72);opacity:.15}100%{transform:scale(2.3);opacity:0} }
.aipet-sm  { animation:aipet-sm 3.4s ease-in-out infinite; }
@keyframes aipet-sm {
  0%,100% { d:path("M 73 108 Q 100 122 127 108"); }
  50%     { d:path("M 71 105 Q 100 125 129 105"); }
}
</style>
<div class="aipet-root"><div class="aipet-wrap">
<svg width="160" height="160" viewBox="0 0 200 200" xmlns="http://www.w3.org/2000/svg">
<defs>
  <linearGradient id="aipet_hg" x1="0%" y1="0%" x2="100%" y2="100%">
    <stop offset="0%"   stop-color="#1E3A8A"/>
    <stop offset="50%"  stop-color="#2563EB"/>
    <stop offset="100%" stop-color="#3B82F6"/>
  </linearGradient>
  <linearGradient id="aipet_eg" x1="0%" y1="0%" x2="100%" y2="100%">
    <stop offset="0%"   stop-color="#60A5FA"/>
    <stop offset="100%" stop-color="#3B82F6"/>
  </linearGradient>
</defs>
<!-- Orbit rings — very subtle -->
<circle class="aipet-r1" cx="100" cy="100" r="80" fill="none" stroke="rgba(59,130,246,.18)" stroke-width="1"/>
<circle class="aipet-r2" cx="100" cy="100" r="80" fill="none" stroke="rgba(96,165,250,.12)" stroke-width="1"/>
<circle class="aipet-r3" cx="100" cy="100" r="80" fill="none" stroke="rgba(37,99,235,.08)"  stroke-width="1"/>
<!-- Ground shadow -->
<ellipse cx="100" cy="194" rx="48" ry="5" fill="rgba(59,130,246,.12)"/>
<!-- Outer ring -->
<circle cx="100" cy="100" r="82" fill="none" stroke="rgba(59,130,246,.15)" stroke-width="1.5"/>
<!-- Antenna -->
<rect x="96" y="14" width="8" height="26" rx="4" fill="rgba(96,165,250,.65)"/>
<circle class="aipet-ant" cx="100" cy="11" r="9" fill="#0F172A" stroke="#3B82F6" stroke-width="2"/>
<circle cx="100" cy="11" r="5" fill="url(#aipet_eg)"/>
<circle cx="97"  cy="8"  r="2" fill="white" opacity=".7"/>
<!-- Ears -->
<ellipse cx="20"  cy="102" rx="13" ry="19" fill="rgba(59,130,246,.22)" stroke="rgba(96,165,250,.30)" stroke-width="1"/>
<ellipse cx="20"  cy="102" rx="7"  ry="11" fill="rgba(59,130,246,.30)"/>
<ellipse cx="20"  cy="102" rx="4"  ry="6"  fill="rgba(96,165,250,.50)"/>
<ellipse cx="180" cy="102" rx="13" ry="19" fill="rgba(59,130,246,.22)" stroke="rgba(96,165,250,.30)" stroke-width="1"/>
<ellipse cx="180" cy="102" rx="7"  ry="11" fill="rgba(59,130,246,.30)"/>
<ellipse cx="180" cy="102" rx="4"  ry="6"  fill="rgba(96,165,250,.50)"/>
<!-- Head glow layer -->
<rect x="27" y="37" width="146" height="136" rx="46" fill="rgba(59,130,246,.10)"/>
<!-- Head main -->
<rect x="29" y="39" width="142" height="132" rx="44" fill="url(#aipet_hg)"/>
<!-- Highlight -->
<ellipse cx="70" cy="56" rx="32" ry="14" fill="white" opacity=".10"/>
<!-- Face screen -->
<rect x="38" y="48" width="124" height="112" rx="34" fill="#0A1628"/>
<rect x="38" y="48" width="124" height="112" rx="34" fill="none" stroke="rgba(96,165,250,.22)" stroke-width="1.5"/>
<!-- Eye left -->
<g class="aipet-el">
  <ellipse cx="72" cy="90" rx="22" ry="20" fill="#060F1E"/>
  <ellipse cx="72" cy="90" rx="15" ry="14" fill="#091425"/>
  <path d="M52 92 Q72 72 92 92" fill="none" stroke="url(#aipet_eg)" stroke-width="4.5" stroke-linecap="round"/>
  <path d="M52 92 Q72 72 92 92" fill="none" stroke="rgba(96,165,250,.30)" stroke-width="2" stroke-linecap="round"/>
  <circle cx="61" cy="80" r="5.5" fill="white" opacity=".82"/>
  <circle cx="64" cy="83" r="2"   fill="white" opacity=".45"/>
</g>
<!-- Eye right -->
<g class="aipet-er">
  <ellipse cx="128" cy="90" rx="22" ry="20" fill="#060F1E"/>
  <ellipse cx="128" cy="90" rx="15" ry="14" fill="#091425"/>
  <path d="M108 92 Q128 72 148 92" fill="none" stroke="url(#aipet_eg)" stroke-width="4.5" stroke-linecap="round"/>
  <path d="M108 92 Q128 72 148 92" fill="none" stroke="rgba(96,165,250,.30)" stroke-width="2" stroke-linecap="round"/>
  <circle cx="117" cy="80" r="5.5" fill="white" opacity=".82"/>
  <circle cx="120" cy="83" r="2"   fill="white" opacity=".45"/>
</g>
<!-- Smile -->
<path class="aipet-sm" d="M73 108 Q100 122 127 108"
      fill="none" stroke="rgba(96,165,250,.85)" stroke-width="4.5" stroke-linecap="round"/>
<path class="aipet-sm" d="M73 108 Q100 122 127 108"
      fill="none" stroke="white" stroke-width="1.5" stroke-linecap="round" opacity=".28"/>
<!-- Cheeks -->
<ellipse class="aipet-ck" cx="56"  cy="114" rx="13" ry="7" fill="#60A5FA" opacity=".15"/>
<ellipse class="aipet-ck" cx="144" cy="114" rx="13" ry="7" fill="#60A5FA" opacity=".15"/>
<!-- Forehead dots -->
<circle cx="87"  cy="54" r="3" fill="rgba(96,165,250,.25)"/>
<circle cx="100" cy="48" r="2" fill="rgba(59,130,246,.20)"/>
<circle cx="113" cy="54" r="3" fill="rgba(96,165,250,.25)"/>
</svg></div></div>
"""

# ══════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════
def fmt_size(n: int) -> str:
    for u in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024: return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} TB"

def now_str() -> str:
    return datetime.now().strftime("%H:%M · %b %d")

def export_chat(messages: list, files_info: list) -> str:
    return json.dumps({
        "exported_at": datetime.utcnow().isoformat() + "Z",
        "documents"  : files_info,
        "messages"   : messages,
    }, indent=2, ensure_ascii=False)

def validate_file(f) -> Tuple[bool, str]:
    ext = Path(f.name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return False, f"'{ext}' not supported — use PDF, DOCX or TXT."
    if f.size == 0:
        return False, "File is empty."
    if f.size > MAX_FILE_SIZE_BYTES:
        return False, f"Too large ({f.size/1024/1024:.1f} MB > {MAX_FILE_SIZE_MB} MB)."
    return True, ""

# ══════════════════════════════════════════════════════════════
#  DOCUMENT PIPELINE
# ══════════════════════════════════════════════════════════════
def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()

def _load_one(fo) -> List[Document]:
    """Load a single UploadedFile → list of Documents."""
    name = fo.name
    ext  = Path(name).suffix.lower()
    tmp  = Path(tempfile.mktemp(suffix=ext))
    docs: List[Document] = []
    try:
        tmp.write_bytes(fo.getbuffer())

        if ext == ".pdf":
            try:
                import PyPDF2
                with open(tmp, "rb") as fh:
                    reader = PyPDF2.PdfReader(fh)
                    total  = len(reader.pages)
                    for i, pg in enumerate(reader.pages, 1):
                        txt = _clean(pg.extract_text() or "")
                        if txt:
                            docs.append(Document(
                                page_content=txt,
                                metadata={"source":name,"page":i,
                                          "total_pages":total}))
            except Exception as e:
                logger.error("PDF '%s': %s", name, e)

        elif ext in {".docx", ".doc"}:
            try:
                from docx import Document as DX
                doc   = DX(str(tmp))
                paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
                rows  = []
                for tbl in doc.tables:
                    for row in tbl.rows:
                        r = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
                        if r: rows.append(r)
                txt = _clean("\n".join(paras) + ("\n\n" + "\n".join(rows) if rows else ""))
                if txt:
                    docs.append(Document(page_content=txt,
                                         metadata={"source":name,"page":1}))
            except Exception as e:
                logger.error("DOCX '%s': %s", name, e)

        elif ext == ".txt":
            for enc in ["utf-8","utf-8-sig","latin-1","cp1252"]:
                try:
                    txt = _clean(tmp.read_text(encoding=enc))
                    if txt:
                        docs.append(Document(page_content=txt,
                                             metadata={"source":name,"page":1}))
                        break
                except UnicodeDecodeError:
                    continue
    finally:
        if tmp.exists(): tmp.unlink()
    return docs

def load_uploaded_files(file_objs: list) -> List[Document]:
    all_docs: List[Document] = []
    for fo in file_objs:
        t0   = time.perf_counter()
        docs = _load_one(fo)
        ms   = (time.perf_counter() - t0) * 1000
        all_docs.extend(docs)
        logger.info("Loaded '%s' → %d page(s) in %.0f ms", fo.name, len(docs), ms)
    logger.info("Total: %d documents from %d file(s)", len(all_docs), len(file_objs))
    return all_docs

def split_docs(documents: List[Document]) -> List[Document]:
    sp = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n","\n",". "," ",""], add_start_index=True)
    chunks = sp.split_documents(documents)
    ctr: dict = {}
    for c in chunks:
        src = c.metadata.get("source", "?")
        ctr[src] = ctr.get(src, -1) + 1
        c.metadata["chunk_index"] = ctr[src]
        c.metadata["char_count"]  = len(c.page_content)
    logger.info("Split → %d chunks (size=%d, overlap=%d)",
                len(chunks), CHUNK_SIZE, CHUNK_OVERLAP)
    return chunks

# ══════════════════════════════════════════════════════════════
#  EMBEDDINGS  (cached once per server process via @cache_resource)
# ══════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="⚡ Loading embedding model…")
def get_embeddings():
    """
    Loads the HuggingFace embedding model ONCE per process.
    Survives Streamlit reruns, sidebar interactions, all rerenders.
    @st.cache_resource shares the instance across ALL user sessions.
    """
    from langchain_huggingface import HuggingFaceEmbeddings
    logger.info("Loading embedding model '%s' on '%s'…",
                EMBEDDING_MODEL, EMBEDDING_DEVICE)
    t0  = time.perf_counter()
    emb = HuggingFaceEmbeddings(
        model_name    = EMBEDDING_MODEL,
        model_kwargs  = {"device": EMBEDDING_DEVICE},
        encode_kwargs = {"normalize_embeddings": True},
        show_progress = False,
    )
    ms = (time.perf_counter() - t0) * 1000
    logger.info("Embedding model ready in %.0f ms", ms)
    return emb

# ══════════════════════════════════════════════════════════════
#  VECTOR STORE
# ══════════════════════════════════════════════════════════════
def build_vs(chunks: List[Document], embeddings) -> FAISS:
    if not chunks:
        raise ValueError("Cannot build vector store — no chunks provided.")
    t0 = time.perf_counter()
    vs = FAISS.from_documents(documents=chunks, embedding=embeddings)
    Path(FAISS_INDEX_PATH).parent.mkdir(parents=True, exist_ok=True)
    vs.save_local(FAISS_INDEX_PATH)
    ms = (time.perf_counter() - t0) * 1000
    logger.info("FAISS index built (%d chunks) in %.0f ms", len(chunks), ms)
    return vs

# ══════════════════════════════════════════════════════════════
#  LLM FACTORY
# ══════════════════════════════════════════════════════════════
def build_llm(provider: str, model_name: str,
              temperature: float, max_tokens: int):
    logger.info("Building LLM: %s / %s", provider, model_name)

    if provider == "Groq (Free)":
        from langchain_groq import ChatGroq
        key = GROQ_API_KEY.strip()
        if not key:
            raise EnvironmentError(
                "GROQ_API_KEY not set.\n"
                "Get a free key at https://console.groq.com/keys\n"
                "Add to .env: GROQ_API_KEY=gsk_…")
        return ChatGroq(model=model_name, temperature=temperature,
                        max_tokens=max_tokens, groq_api_key=key)

    elif provider == "SambaNova (Free)":
        from langchain_openai import ChatOpenAI
        key = SAMBANOVA_API_KEY.strip()
        if not key:
            raise EnvironmentError(
                "SAMBANOVA_API_KEY not set.\n"
                "Get a free key at https://cloud.sambanova.ai\n"
                "Add to .env: SAMBANOVA_API_KEY=…")
        return ChatOpenAI(model=model_name, temperature=temperature,
                          max_tokens=max_tokens, api_key=key,
                          base_url="https://api.sambanova.ai/v1")

    elif provider == "OpenRouter":
        from langchain_openai import ChatOpenAI
        key = OPENROUTER_API_KEY.strip()
        if not key:
            raise EnvironmentError(
                "OPENROUTER_API_KEY not set.\n"
                "Get a free key at https://openrouter.ai/keys\n"
                "Add to .env: OPENROUTER_API_KEY=sk-or-v1-…")
        return ChatOpenAI(
            model=model_name, temperature=temperature,
            max_tokens=max_tokens, api_key=key,
            base_url="https://openrouter.ai/api/v1",
            default_headers={"HTTP-Referer":"https://rag-dochat.app",
                             "X-Title":"RAG DocChat AI"})

    elif provider == "Ollama (Local)":
        from langchain_ollama import ChatOllama
        import urllib.request
        try:
            with urllib.request.urlopen(
                    f"{OLLAMA_BASE_URL}/api/tags", timeout=3): pass
        except Exception:
            raise ConnectionError(
                f"Ollama not running at {OLLAMA_BASE_URL}.\n"
                "Run: ollama serve  then  ollama pull llama3.2")
        return ChatOllama(model=model_name, temperature=temperature,
                          base_url=OLLAMA_BASE_URL, num_predict=max_tokens)

    raise ValueError(f"Unknown provider '{provider}'. "
                     f"Available: {list(PROVIDER_MODELS)}")

# ══════════════════════════════════════════════════════════════
#  RAG  (pure function — no Streamlit references)
# ══════════════════════════════════════════════════════════════
def _build_context(docs: List[Document]) -> str:
    return "\n\n---\n\n".join(
        f"[Source: {d.metadata.get('source','?')}, "
        f"Page: {d.metadata.get('page','?')}]\n{d.page_content}"
        for d in docs)

def _build_messages(query: str, context: str,
                    history: list) -> list:
    system = (
        "You are a professional AI document analyst. "
        "Answer ONLY using the context below. "
        "If the answer is not in the context say: "
        "'I couldn't find that information in the uploaded documents.'\n\n"
        "Be accurate, concise, and cite your source.\n\n"
        f"CONTEXT:\n{context}"
    )
    msgs = [SystemMessage(content=system)]
    for msg in history[-(HISTORY_TURNS * 2):]:
        r = msg.get("role", "")
        c = msg.get("content", "")
        if r == "human":      msgs.append(HumanMessage(content=c))
        elif r == "assistant":msgs.append(AIMessage(content=c))
    msgs.append(HumanMessage(content=query))
    return msgs

def _extract_sources(docs: List[Document]) -> List[str]:
    sources, seen = [], set()
    for doc in docs:
        meta  = doc.metadata or {}
        src   = meta.get("source", "Unknown")
        page  = meta.get("page")
        chunk = meta.get("chunk_index")
        label = (f"{src} (p.{page})"      if page  is not None else
                 f"{src} (chunk {chunk})" if chunk is not None else src)
        if label not in seen:
            seen.add(label); sources.append(label)
    return sources

# ══════════════════════════════════════════════════════════════
#  SESSION STATE
# ══════════════════════════════════════════════════════════════
def init_state() -> None:
    defaults = {
        "messages"         : [],
        "vectorstore"      : None,
        "llm"              : None,
        "files_info"       : [],
        "ready"            : False,
        "n_chunks"         : 0,
        "session_id"       : f"sess_{int(time.time())}",
        "provider"         : DEFAULT_PROVIDER,
        "model_name"       : DEFAULT_MODEL,
        "temperature"      : 0.1,
        "max_tokens"       : 1024,
        "chat_history"     : [],
        "_searching"       : False,
        "_pipeline_running": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # NOTE: do NOT unconditionally reset _searching here.
    # init_state() runs on EVERY Streamlit rerun.
    # Resetting _searching=False here would kill the flag that
    # _handle() just set to True, so _search_and_display() would
    # never be reached and the user would get NO AI response.
    #
    # The guards in _search_and_display() (empty messages check,
    # wrong-role check) already protect against stale flags safely.

init_state()

# ══════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════
def render_sidebar() -> None:
    with st.sidebar:

        # AI Pet (inline SVG — survives sidebar collapse/expand)
        st.markdown(AI_PET_HTML, unsafe_allow_html=True)

        # Brand
        st.markdown("""
        <div class="sidebar-brand">
          <div class="brand-name">RAG DocChat AI</div>
          <div class="brand-status">
            <span class="b-dot"></span>Online &nbsp;·&nbsp; Document Intelligence
          </div>
        </div>""", unsafe_allow_html=True)

        st.divider()

        # ── Model Settings ────────────────────────────────────
        st.markdown("### ⚙️ Model Settings")

        providers = list(PROVIDER_MODELS)
        cur_idx   = (providers.index(st.session_state.provider)
                     if st.session_state.provider in providers else 0)

        provider = st.selectbox("LLM Provider", providers, index=cur_idx,
                                key="sb_provider")
        if provider != st.session_state.provider:
            st.session_state.provider   = provider
            st.session_state.model_name = PROVIDER_MODELS[provider][0]
            st.session_state.llm        = None

        model = st.selectbox("Model", PROVIDER_MODELS[provider],
                             key="sb_model")
        if model != st.session_state.model_name:
            st.session_state.model_name = model
            st.session_state.llm        = None

        if provider in PROVIDER_INFO:
            st.info(PROVIDER_INFO[provider])

        c1, c2 = st.columns(2)
        with c1:
            temp = st.slider("Temp", 0.0, 1.0,
                             st.session_state.temperature, 0.05,
                             key="sb_temp")
            if temp != st.session_state.temperature:
                st.session_state.temperature = temp
                st.session_state.llm         = None
        with c2:
            max_tok = st.select_slider(
                "Max Tokens", [256,512,1024,2048,4096],
                value=st.session_state.max_tokens, key="sb_maxtok")
            if max_tok != st.session_state.max_tokens:
                st.session_state.max_tokens = max_tok
                st.session_state.llm        = None

        st.divider()

        # ── File Upload ───────────────────────────────────────
        st.markdown("### 📂 Upload Documents")
        st.caption(f"PDF · DOCX · TXT  ·  max {MAX_FILE_SIZE_MB} MB each")

        uploaded = st.file_uploader(
            "Choose files",
            type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS],
            accept_multiple_files=True,
            label_visibility="collapsed",
            key="sb_uploader")

        if uploaded:
            icons = {"pdf":"📄","docx":"📝","doc":"📝","txt":"📋"}
            for f in uploaded:
                icon = icons.get(Path(f.name).suffix.lower().lstrip("."), "📎")
                st.markdown(
                    f'<div class="file-chip">{icon}'
                    f'<span class="chip-name">{f.name}</span>'
                    f'<span class="sz">{fmt_size(f.size)}</span></div>',
                    unsafe_allow_html=True)

        # Single empty() slot — one DOM node for all progress
        prog_slot = st.sidebar.empty()

        if st.button("🚀 Process Documents", type="primary",
                     use_container_width=True, disabled=not uploaded,
                     key="sb_process"):
            _run_pipeline(uploaded, prog_slot)

        if st.session_state.ready:
            st.success(
                f"✅ Ready — {len(st.session_state.files_info)} doc(s) · "
                f"{st.session_state.n_chunks} chunks")

        st.divider()

        # ── Controls ──────────────────────────────────────────
        st.markdown("### 🛠️ Controls")
        ca, cb = st.columns(2)
        with ca:
            if st.button("🗑️ Clear Chat", use_container_width=True,
                         key="sb_clear"):
                st.session_state.messages     = []
                st.session_state.chat_history = []
                st.rerun()
        with cb:
            if st.button("🔄 Reset All", use_container_width=True,
                         key="sb_reset"):
                for k in list(st.session_state.keys()):
                    del st.session_state[k]
                st.rerun()

        if st.session_state.messages:
            st.download_button(
                "⬇️ Export Chat",
                data=export_chat(st.session_state.messages,
                                 st.session_state.files_info),
                file_name=f"chat_{st.session_state.session_id}.json",
                mime="application/json",
                use_container_width=True,
                key="sb_export")

        st.divider()
        if not st.session_state.get("_pipeline_running"):
            st.caption("🔒 All files processed locally ·  FAISS vector search")

# ══════════════════════════════════════════════════════════════
#  DOCUMENT PROCESSING PIPELINE
# ══════════════════════════════════════════════════════════════
def _run_pipeline(files, prog_slot=None) -> None:
    """
    Process uploaded files.
    prog_slot: st.sidebar.empty() — single DOM node for all progress.
    """
    st.session_state["_pipeline_running"] = True
    if prog_slot is None:
        prog_slot = st.sidebar.empty()

    def _upd(pct: int, label: str, step: str, kind: str = "info") -> None:
        """Render bar + text in ONE markdown block inside prog_slot."""
        icons = {"info":"⏳","success":"✅","error":"❌"}
        icon  = icons.get(kind, "⏳")
        fill  = f"width:{max(2,pct)}%"
        prog_slot.markdown(f"""
<div class="proc-block">
  <div class="proc-bar-track"><div class="proc-bar-fill" style="{fill}"></div></div>
  <div class="proc-pct">{label}</div>
  <div class="proc-step proc-step--{kind}">{icon}&nbsp; {step}</div>
</div>""", unsafe_allow_html=True)

    try:
        # 1 — Validate ────────────────────────────────────────
        _upd(5, "5% — Validating…", "🔍 Checking files…")
        good = []
        for f in files:
            ok, err = validate_file(f)
            if ok:   good.append(f)
            else:    st.sidebar.warning(f"⚠️ Skipped `{f.name}`: {err}")
        if not good:
            _upd(0, "", "No valid files to process.", "error")
            st.sidebar.error("No valid files found.")
            return
        _upd(12, "12% — Validated ✓", "✅ Files validated")

        # 2 — Load ────────────────────────────────────────────
        _upd(15, "15% — Loading…", "📖 Extracting text…")
        docs = load_uploaded_files(good)
        if not docs:
            _upd(15, "15%", "No text extracted.", "error")
            st.sidebar.error("Could not extract text from files.")
            return
        _upd(32, f"32% — {len(docs)} doc(s) ✓", f"📄 {len(docs)} document(s) loaded")

        # 3 — Split ───────────────────────────────────────────
        _upd(35, "35% — Splitting…", "✂️ Chunking text…")
        chunks = split_docs(docs)
        st.session_state.n_chunks = len(chunks)
        del docs
        _upd(50, f"50% — {len(chunks)} chunks ✓", f"🧩 {len(chunks)} chunks created")

        # 4 — Embed + Index ───────────────────────────────────
        _upd(55, "55% — Embedding…", "🧮 Building vector store…")
        embeddings  = get_embeddings()        # @st.cache_resource — fast on 2nd call
        vectorstore = build_vs(chunks, embeddings)
        st.session_state.vectorstore = vectorstore
        del chunks
        _upd(80, "80% — Indexed ✓", "🗄️ FAISS index saved")

        # 5 — LLM ─────────────────────────────────────────────
        _upd(83, "83% — Connecting LLM…", "🤖 Connecting to model…")
        llm = build_llm(st.session_state.provider,
                        st.session_state.model_name,
                        st.session_state.temperature,
                        st.session_state.max_tokens)
        st.session_state.llm = llm
        _upd(100, "100% — Done! 🎉", "Pipeline complete", "success")

        # 6 — Finalise ────────────────────────────────────────
        st.session_state.files_info = [
            {"name":f.name,"size":f.size,
             "type":Path(f.name).suffix.lower()} for f in good]
        st.session_state.ready        = True
        st.session_state.messages     = []
        st.session_state.chat_history = []
        logger.info("Pipeline done: %d files, %d chunks",
                    len(good), st.session_state.n_chunks)

    except Exception as e:
        logger.exception("Pipeline error")
        _upd(0, "", f"Error: {e}", "error")
        st.sidebar.error(f"❌ {e}")

    finally:
        st.session_state["_pipeline_running"] = False
        prog_slot.empty()
        st.rerun()

# ══════════════════════════════════════════════════════════════
#  CHAT  — shared header + messages render
# ══════════════════════════════════════════════════════════════
def _render_chat_header() -> None:
    st.markdown("""
    <div class="main-header">
      <div class="main-title">RAG <span class="accent">DocChat</span> AI</div>
      <p class="main-sub">
        Intelligent document Q&amp;A · semantic search · source citations
      </p>
    </div>""", unsafe_allow_html=True)

def _render_empty_state() -> None:
    st.markdown("""
    <div class="empty-state">
      <div class="empty-icon">📄</div>
      <h3>No Documents Loaded</h3>
      <p>Upload PDF, DOCX, or TXT files from the sidebar<br>
         then click <strong>🚀 Process Documents</strong></p>
      <div class="feature-grid">
        <div class="feat-card"><strong>🔍 Semantic Search</strong>
          Finds the most relevant passages across all your documents</div>
        <div class="feat-card"><strong>💬 Conversational</strong>
          Follow-up questions work naturally with context memory</div>
        <div class="feat-card"><strong>📎 Source Citations</strong>
          Every answer links back to the exact source and page</div>
        <div class="feat-card"><strong>🔒 Private &amp; Local</strong>
          Documents never leave your machine</div>
      </div>
    </div>""", unsafe_allow_html=True)

def _render_context_bar() -> None:
    names = "  ·  ".join(f["name"] for f in st.session_state.files_info)
    st.markdown(
        f'<div class="ctx-bar">📚 <strong>{names}</strong>'
        f'&nbsp;|&nbsp; {st.session_state.n_chunks} chunks'
        f'&nbsp;|&nbsp; {st.session_state.provider} / {st.session_state.model_name}</div>',
        unsafe_allow_html=True)

def _render_messages() -> None:
    """Render all stored messages."""
    if not st.session_state.messages:
        n = len(st.session_state.files_info)
        st.markdown(
            f'<div class="welcome-msg">👋 <strong>Ready!</strong> '
            f'Indexed <strong>{n}</strong> document(s) with '
            f'<strong>{st.session_state.n_chunks}</strong> chunks. '
            f'Ask me anything about your content.</div>',
            unsafe_allow_html=True)
        return

    for msg in st.session_state.messages:
        av   = "👤" if msg["role"] == "user" else "🤖"
        with st.chat_message(msg["role"], avatar=av):
            st.markdown(msg["content"])
            if msg.get("sources"):
                st.caption("📎 " + "  ·  ".join(f"`{s}`" for s in msg["sources"]))
            if msg.get("ts"):
                st.caption(msg["ts"])

# ══════════════════════════════════════════════════════════════
#  SEARCH  — real-time st.status() indicator inside chat
# ══════════════════════════════════════════════════════════════
def _search_and_display() -> None:
    """
    Called when _searching=True.
    Renders all messages THEN executes search with live st.status() indicator.
    st.status() updates the label in real-time as the script runs —
    no st.spinner(), no overlap, no hidden indicator.

    Flow visible to user:
      🔍 Searching documents…  (while FAISS runs)
      🧠 Generating answer…    (while LLM runs)
      ✅ Answer ready!          (collapses when done → rerun shows clean msg)
    """
    _render_chat_header()

    if not st.session_state.ready:
        _render_empty_state()
        st.session_state["_searching"] = False
        return

    _render_context_bar()
    _render_messages()

    # Rebuild LLM if settings changed since last query
    if not st.session_state.get("llm"):
        try:
            st.session_state.llm = build_llm(
                st.session_state.provider,
                st.session_state.model_name,
                st.session_state.temperature,
                st.session_state.max_tokens)
        except Exception as e:
            st.error(f"❌ LLM connection failed: {e}")
            st.session_state["_searching"] = False
            st.rerun()
            return

    # ── Guard: validate that a pending user query actually exists ───
    msgs = st.session_state.get("messages", [])
    if (not msgs or
            msgs[-1].get("role") != "user" or
            not msgs[-1].get("content", "").strip()):
        # Stale _searching flag — no valid query to process
        logger.warning("_searching=True but no pending user message — resetting.")
        st.session_state["_searching"] = False
        st.rerun()
        return

    query = msgs[-1]["content"].strip()
    vs    = st.session_state.get("vectorstore")
    llm   = st.session_state.get("llm")

    # ── Guard: vectorstore must exist ────────────────────────────
    if vs is None:
        st.error("❌ No documents indexed. Please upload and process files first.")
        st.session_state["_searching"] = False
        st.rerun()
        return

    # ── Live status block inside an assistant chat bubble ─────
    with st.chat_message("assistant", avatar="🤖"):
        with st.status("🔍 Searching documents…", expanded=True) as status:

            # Step 1 — FAISS retrieval
            t0   = time.perf_counter()
            docs = vs.similarity_search(query, k=RETRIEVER_K)
            ms   = (time.perf_counter() - t0) * 1000
            logger.info("FAISS search: %d docs in %.0f ms", len(docs), ms)

            if not docs:
                status.update(label="⚠️ No relevant content found",
                              state="error", expanded=True)
                answer  = ("I couldn't find relevant information in the "
                           "uploaded documents for your question.")
                sources = []

            else:
                context  = _build_context(docs)
                messages = _build_messages(query, context,
                                           st.session_state.chat_history)

                # Step 2 — LLM generation
                status.update(label="🧠 Generating answer…")
                t1       = time.perf_counter()
                response = llm.invoke(messages)
                ms       = (time.perf_counter() - t1) * 1000
                logger.info("LLM: %.0f ms | provider=%s model=%s",
                            ms, st.session_state.provider,
                            st.session_state.model_name)

                answer  = (response.content
                           if hasattr(response, "content") else str(response))
                sources = _extract_sources(docs)

                status.update(label="✅ Answer ready!",
                              state="complete", expanded=False)

    # Store result and rerun to show clean message (no status widget)
    st.session_state.messages.append({
        "role"   : "assistant",
        "content": answer,
        "sources": sources,
        "ts"     : now_str(),
    })
    st.session_state.chat_history.extend([
        {"role": "human",     "content": query},
        {"role": "assistant", "content": answer},
    ])
    st.session_state["_searching"] = False
    st.rerun()

# ══════════════════════════════════════════════════════════════
#  NORMAL CHAT RENDER
# ══════════════════════════════════════════════════════════════
def render_chat() -> None:
    _render_chat_header()

    if not st.session_state.ready:
        _render_empty_state()
        return

    _render_context_bar()
    _render_messages()

    if q := st.chat_input("Ask a question about your documents…"):
        _handle(q)

def _handle(query: str) -> None:
    """Validate query, append user message, trigger search rerun."""
    if not query.strip():
        return
    if not st.session_state.get("vectorstore"):
        st.error("❌ Please process documents first.")
        return

    st.session_state.messages.append({
        "role"   : "user",
        "content": query.strip(),
        "ts"     : now_str(),
    })
    st.session_state["_searching"] = True
    st.rerun()

# ══════════════════════════════════════════════════════════════
#  SESSION STATS
# ══════════════════════════════════════════════════════════════
def render_metrics() -> None:
    if not st.session_state.ready:
        return
    with st.expander("📊 Session Stats", expanded=False):
        msgs = st.session_state.messages
        u    = sum(1 for m in msgs if m["role"] == "user")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("📄 Documents", len(st.session_state.files_info))
        c2.metric("📦 Chunks",    st.session_state.n_chunks)
        c3.metric("💬 Questions", u)
        c4.metric("🤖 Answers",   len(msgs) - u)

# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════
def main() -> None:
    render_sidebar()

    if st.session_state.get("_searching"):
        # Render chat + execute live search (st.status shows progress)
        # _search_and_display() calls st.rerun() at the end
        _search_and_display()
        return

    render_metrics()
    render_chat()


if __name__ == "__main__":
    main()