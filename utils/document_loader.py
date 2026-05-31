"""
document_loader.py
==================
Loads and splits documents for the RAG pipeline.

Public API used by app.py:
    load_uploaded_files(file_objs)  -> List[Document]
    split_docs(documents)           -> List[Document]
"""

import logging
import re
import tempfile
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    SUPPORTED_EXTENSIONS,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

logger = logging.getLogger(__name__)


# ── Text cleaner ──────────────────────────────────────────────
def _clean(text: str) -> str:
    """Normalise whitespace and strip control characters."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


# ── Single-file loader (called per file) ──────────────────────
def _load_one(fo) -> List[Document]:
    """Load one Streamlit UploadedFile into LangChain Documents."""
    name = fo.name
    ext  = Path(name).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        logger.warning("Unsupported file type skipped: %s", name)
        return []

    tmp = Path(tempfile.mktemp(suffix=ext))
    try:
        tmp.write_bytes(fo.getbuffer())

        # ── PDF ───────────────────────────────────────────────
        if ext == ".pdf":
            try:
                import PyPDF2
                docs = []
                with open(tmp, "rb") as fh:
                    reader = PyPDF2.PdfReader(fh)
                    total  = len(reader.pages)
                    for i, pg in enumerate(reader.pages, 1):
                        txt = _clean(pg.extract_text() or "")
                        if txt:
                            docs.append(Document(
                                page_content=txt,
                                metadata={
                                    "source"     : name,
                                    "page"       : i,
                                    "total_pages": total,
                                }))
                return docs
            except Exception as e:
                logger.error("PDF load failed '%s': %s", name, e)
                return []

        # ── DOCX / DOC ────────────────────────────────────────
        elif ext in {".docx", ".doc"}:
            try:
                from docx import Document as DX
                doc   = DX(str(tmp))
                paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
                rows  = []
                for tbl in doc.tables:
                    for row in tbl.rows:
                        r = " | ".join(
                            c.text.strip() for c in row.cells if c.text.strip())
                        if r:
                            rows.append(r)
                txt = _clean(
                    "\n".join(paras) +
                    ("\n\n[TABLES]\n" + "\n".join(rows) if rows else ""))
                if txt:
                    return [Document(
                        page_content=txt,
                        metadata={"source": name, "page": 1})]
                logger.warning("No text found in '%s'", name)
                return []
            except Exception as e:
                logger.error("DOCX load failed '%s': %s", name, e)
                return []

        # ── TXT ───────────────────────────────────────────────
        elif ext == ".txt":
            for enc in ["utf-8", "utf-8-sig", "latin-1", "cp1252"]:
                try:
                    txt = _clean(tmp.read_text(encoding=enc))
                    if txt:
                        return [Document(
                            page_content=txt,
                            metadata={"source": name, "page": 1})]
                except UnicodeDecodeError:
                    continue
                except Exception as e:
                    logger.error("TXT load failed '%s': %s", name, e)
                    return []
            logger.error("Could not decode '%s'", name)
            return []

    finally:
        if tmp.exists():
            tmp.unlink()

    return []


# ── Public: load multiple files ───────────────────────────────
def load_uploaded_files(file_objs: list) -> List[Document]:
    """
    Load a list of Streamlit UploadedFile objects into Documents.

    Args:
        file_objs: List of Streamlit UploadedFile objects.

    Returns:
        Combined list of LangChain Document objects.
    """
    all_docs = []
    for fo in file_objs:
        try:
            docs = _load_one(fo)
            all_docs.extend(docs)
            logger.info("Loaded '%s' -> %d page(s)", fo.name, len(docs))
        except Exception as e:
            logger.error("Failed to load '%s': %s", getattr(fo, "name", "?"), e)

    logger.info("Total loaded: %d documents from %d file(s)",
                len(all_docs), len(file_objs))
    return all_docs


# ── Public: split into chunks ─────────────────────────────────
def split_docs(documents: List[Document]) -> List[Document]:
    """
    Split documents into chunks for vector storage.

    Chunk settings come from config.py:
        CHUNK_SIZE    = characters per chunk  (default 1000)
        CHUNK_OVERLAP = overlap between chunks (default 200)

    Args:
        documents: Output of load_uploaded_files().

    Returns:
        List of chunked Document objects with enriched metadata.
    """
    if not documents:
        logger.warning("split_docs() called with empty list.")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size    = CHUNK_SIZE,
        chunk_overlap = CHUNK_OVERLAP,
        separators    = ["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )

    chunks  = splitter.split_documents(documents)
    counter = {}
    for c in chunks:
        src = c.metadata.get("source", "?")
        counter[src] = counter.get(src, -1) + 1
        c.metadata["chunk_index"] = counter[src]
        c.metadata["char_count"]  = len(c.page_content)

    logger.info("Split %d doc(s) -> %d chunks (chunk_size=%d, overlap=%d)",
                len(documents), len(chunks), CHUNK_SIZE, CHUNK_OVERLAP)
    return chunks