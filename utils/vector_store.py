"""
vector_store.py
===============
Manages the HuggingFace embedding model and FAISS vector store.

Public API used by app.py:
    get_embeddings()                -> HuggingFaceEmbeddings (cached)
    build_vs(chunks, embeddings)    -> FAISS vectorstore
    load_vs(embeddings)             -> FAISS | None
"""

import logging
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from config import (
    EMBEDDING_MODEL,
    EMBEDDING_DEVICE,
    FAISS_INDEX_PATH,
    RETRIEVER_K,
)

logger = logging.getLogger(__name__)

# ── Embedding model cache ─────────────────────────────────────
# Loaded once per process — never re-initialised on Streamlit reruns
_emb_cache = None


def get_embeddings():
    """
    Return a cached HuggingFaceEmbeddings instance.

    Downloads the model on first call (~80 MB), then reuses it.
    Model is defined in config.py → EMBEDDING_MODEL.

    Returns:
        HuggingFaceEmbeddings ready for use with FAISS.
    """
    global _emb_cache
    if _emb_cache is None:
        from langchain_huggingface import HuggingFaceEmbeddings
        logger.info("Loading embedding model '%s' on '%s'...",
                    EMBEDDING_MODEL, EMBEDDING_DEVICE)
        _emb_cache = HuggingFaceEmbeddings(
            model_name   = EMBEDDING_MODEL,
            model_kwargs = {"device": EMBEDDING_DEVICE},
            encode_kwargs= {"normalize_embeddings": True},
            show_progress= False,
        )
        logger.info("Embedding model ready.")
    return _emb_cache


def build_vs(chunks: List[Document], embeddings) -> FAISS:
    """
    Build a new FAISS index from document chunks and save to disk.

    Args:
        chunks     : Output of document_loader.split_docs()
        embeddings : Output of get_embeddings()

    Returns:
        FAISS vectorstore instance ready for similarity search.
    """
    if not chunks:
        raise ValueError("Cannot build vector store — chunk list is empty.")

    logger.info("Building FAISS index from %d chunks...", len(chunks))
    vs = FAISS.from_documents(documents=chunks, embedding=embeddings)

    index_path = Path(FAISS_INDEX_PATH)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(index_path))

    logger.info("FAISS index saved -> %s", index_path)
    return vs


def load_vs(embeddings) -> Optional[FAISS]:
    """
    Load an existing FAISS index from disk (if present).

    Useful for persisting the index across app restarts.

    Args:
        embeddings: Must use the SAME model used when building.

    Returns:
        FAISS instance, or None if no saved index exists.
    """
    index_path = Path(FAISS_INDEX_PATH)
    if not index_path.exists():
        logger.info("No saved FAISS index found at '%s'.", index_path)
        return None

    logger.info("Loading FAISS index from '%s'...", index_path)
    vs = FAISS.load_local(
        folder_path  = str(index_path),
        embeddings   = embeddings,
        allow_dangerous_deserialization=True,
    )
    logger.info("FAISS index loaded.")
    return vs


def search(vectorstore: FAISS, query: str, k: int = RETRIEVER_K):
    """
    Find the top-k most relevant chunks for a query.

    Args:
        vectorstore : Built by build_vs()
        query       : User question string
        k           : Number of chunks to return (from config.py)

    Returns:
        List of the most relevant Document chunks.
    """
    return vectorstore.similarity_search(query, k=k)