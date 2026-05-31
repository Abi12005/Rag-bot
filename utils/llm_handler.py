"""
llm_handler.py
==============
Factory for all LLM providers + the core RAG ask() function.

Public API used by app.py:
    build_llm(provider, model, temperature, max_tokens) -> LLM instance
    ask(vectorstore, llm, question, chat_history)       -> (answer, sources)

To add a new provider:
    1. Add it to PROVIDER_MODELS in config.py
    2. Add a new elif block in build_llm() below
    3. Add the API key to .env and config.py
"""

import logging
from typing import List, Tuple

from config import (
    GROQ_API_KEY,
    SAMBANOVA_API_KEY,
    OPENROUTER_API_KEY,
    OLLAMA_BASE_URL,
    RETRIEVER_K,
    PROVIDER_MODELS,
)

logger = logging.getLogger(__name__)

# How many past turns to include in LLM context
# Increase for longer memory, decrease to save tokens
HISTORY_TURNS = 6

# System prompt — edit here to change assistant behaviour
QA_SYSTEM_PROMPT = (
    "You are a professional AI document analyst. "
    "Answer ONLY using the context provided below. "
    "If the answer is not in the context, say exactly: "
    "'I couldn't find that information in the uploaded documents.'\n\n"
    "Be accurate, concise, and cite the source when possible.\n\n"
    "CONTEXT:\n{context}"
)


# ── LLM factory ──────────────────────────────────────────────
def build_llm(provider: str, model_name: str,
              temperature: float, max_tokens: int):
    """
    Build and return the LLM for the chosen provider.

    Args:
        provider    : Must exactly match a key in PROVIDER_MODELS
        model_name  : Must be in PROVIDER_MODELS[provider]
        temperature : 0.0 = deterministic  |  1.0 = creative
        max_tokens  : Maximum response length

    Returns:
        LangChain chat model instance.

    Raises:
        EnvironmentError: API key missing
        ConnectionError : Ollama not running
        ValueError      : Unknown provider
    """

    # ── Groq ──────────────────────────────────────────────────
    if provider == "Groq (Free)":
        from langchain_groq import ChatGroq
        key = GROQ_API_KEY.strip()
        if not key or "your" in key.lower():
            raise EnvironmentError(
                "GROQ_API_KEY not set.\n"
                "Get free key -> https://console.groq.com/keys\n"
                "Add to .env: GROQ_API_KEY=gsk_...")
        return ChatGroq(
            model      = model_name,
            temperature= temperature,
            max_tokens = max_tokens,
            groq_api_key=key,
        )

    # ── SambaNova ─────────────────────────────────────────────
    elif provider == "SambaNova (Free)":
        from langchain_openai import ChatOpenAI
        key = SAMBANOVA_API_KEY.strip()
        if not key or "your" in key.lower():
            raise EnvironmentError(
                "SAMBANOVA_API_KEY not set.\n"
                "Get free key -> https://cloud.sambanova.ai\n"
                "Add to .env: SAMBANOVA_API_KEY=...")
        return ChatOpenAI(
            model     = model_name,
            temperature=temperature,
            max_tokens= max_tokens,
            api_key   = key,
            base_url  = "https://api.sambanova.ai/v1",
        )

    # ── OpenRouter ────────────────────────────────────────────
    elif provider == "OpenRouter":
        from langchain_openai import ChatOpenAI
        key = OPENROUTER_API_KEY.strip()
        if not key or "your" in key.lower():
            raise EnvironmentError(
                "OPENROUTER_API_KEY not set.\n"
                "Get free key -> https://openrouter.ai/keys\n"
                "Add to .env: OPENROUTER_API_KEY=sk-or-v1-...")
        return ChatOpenAI(
            model     = model_name,
            temperature=temperature,
            max_tokens= max_tokens,
            api_key   = key,
            base_url  = "https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "https://rag-dochat.app",
                "X-Title"     : "RAG DocChat AI",
            },
        )

    # ── Ollama (local) ────────────────────────────────────────
    elif provider == "Ollama (Local)":
        from langchain_ollama import ChatOllama
        _check_ollama()
        return ChatOllama(
            model      = model_name,
            temperature= temperature,
            base_url   = OLLAMA_BASE_URL,
            num_predict= max_tokens,
        )

    # ── Unknown ───────────────────────────────────────────────
    raise ValueError(
        f"Unknown provider '{provider}'.\n"
        f"Available: {list(PROVIDER_MODELS.keys())}")


# ── RAG ask function ──────────────────────────────────────────
def ask(vectorstore, llm, question: str,
        chat_history: list) -> Tuple[str, List[str]]:
    """
    Answer a question using the RAG pipeline.

    Steps:
        1. Search vectorstore for relevant chunks
        2. Build context string from chunks
        3. Construct message list (system + history + question)
        4. Call LLM with llm.invoke()
        5. Extract source citations from metadata

    Args:
        vectorstore : FAISS instance from vector_store.build_vs()
        llm         : LLM instance from build_llm()
        question    : User's question string
        chat_history: List of {"role":"human"/"assistant","content":str}

    Returns:
        Tuple of (answer_string, list_of_source_citations)
    """
    from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

    # Step 1 — retrieve relevant chunks
    docs = vectorstore.similarity_search(question, k=RETRIEVER_K)
    if not docs:
        return (
            "I couldn't find relevant information in the uploaded documents "
            "for your question.",
            [],
        )

    # Step 2 — build context string
    context = "\n\n---\n\n".join(
        f"[Source: {d.metadata.get('source','Unknown')}, "
        f"Page: {d.metadata.get('page','?')}]\n{d.page_content}"
        for d in docs)

    # Step 3 — build message list
    messages = [SystemMessage(content=QA_SYSTEM_PROMPT.format(context=context))]

    for msg in chat_history[-(HISTORY_TURNS * 2):]:
        r, c = msg.get("role", ""), msg.get("content", "")
        if r == "human":
            messages.append(HumanMessage(content=c))
        elif r == "assistant":
            messages.append(AIMessage(content=c))

    messages.append(HumanMessage(content=question))

    # Step 4 — call LLM
    logger.info("LLM call: %d messages, %d context chunks",
                len(messages), len(docs))
    response = llm.invoke(messages)
    answer   = response.content if hasattr(response, "content") else str(response)

    # Step 5 — extract citations
    sources, seen = [], set()
    for doc in docs:
        meta  = doc.metadata or {}
        src   = meta.get("source", "Unknown")
        page  = meta.get("page")
        chunk = meta.get("chunk_index")
        label = (
            f"{src} (p.{page})"      if page  is not None else
            f"{src} (chunk {chunk})" if chunk is not None else src)
        if label not in seen:
            seen.add(label)
            sources.append(label)

    return answer, sources


# ── Internal helpers ──────────────────────────────────────────
def _check_ollama():
    """Ping Ollama server — gives a clear error if not running."""
    import urllib.request
    try:
        with urllib.request.urlopen(
            f"{OLLAMA_BASE_URL}/api/tags", timeout=3
        ):
            pass
    except Exception:
        raise ConnectionError(
            f"Ollama not running at {OLLAMA_BASE_URL}\n"
            "Fix:\n"
            "  1. Install -> https://ollama.com/download\n"
            "  2. Run    -> ollama serve\n"
            "  3. Pull   -> ollama pull llama3.2")