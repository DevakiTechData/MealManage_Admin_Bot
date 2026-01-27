import os
from typing import List, Dict, Tuple

from llm_client import embed_texts
from rag.chroma_store import upsert_text_chunks


def list_knowledge_files(knowledge_dir: str) -> List[str]:
    files = []
    for name in os.listdir(knowledge_dir):
        p = os.path.join(knowledge_dir, name)
        if os.path.isfile(p) and (name.endswith(".txt") or name.endswith(".md")):
            files.append(p)
    return sorted(files)


def simple_chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    """
    Simple character-based chunking (good enough to start).
    """
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
        if end == len(text):
            break
    return chunks


def build_chunks_from_files(knowledge_dir: str) -> Tuple[List[str], List[str], List[Dict]]:
    """
    Returns (ids, documents, metadatas)
    """
    ids: List[str] = []
    docs: List[str] = []
    metas: List[Dict] = []

    files = list_knowledge_files(knowledge_dir)
    for fp in files:
        filename = os.path.basename(fp)
        with open(fp, "r", encoding="utf-8") as f:
            text = f.read()

        chunks = simple_chunk_text(text)
        for idx, ch in enumerate(chunks):
            ids.append(f"{filename}:{idx}")
            docs.append(ch)
            metas.append({"source": filename, "chunk_index": idx})

    return ids, docs, metas


def ingest_knowledge_folder() -> Dict:
    knowledge_dir = os.path.join(os.path.dirname(__file__), "..", "knowledge")
    knowledge_dir = os.path.abspath(knowledge_dir)

    if not os.path.isdir(knowledge_dir):
        return {"ok": False, "detail": f"knowledge dir not found: {knowledge_dir}"}

    ids, docs, metas = build_chunks_from_files(knowledge_dir)
    if not docs:
        return {"ok": False, "detail": "No .txt/.md files found or files were empty."}

    # Embed in batches (safe)
    embeddings = embed_texts(docs)

    collection_name = os.getenv("CHROMA_COLLECTION", "mealmanage_knowledge")
    upsert_text_chunks(
        collection_name=collection_name,
        ids=ids,
        documents=docs,
        embeddings=embeddings,
        metadatas=metas,
    )

    return {
        "ok": True,
        "collection": collection_name,
        "files_indexed": len(set(m["source"] for m in metas)),
        "chunks_indexed": len(docs),
        "knowledge_dir": knowledge_dir,
    }

