import os
from typing import List, Dict, Tuple

from pypdf import PdfReader

from llm_client import embed_texts
from rag.local_vector_store import LocalVectorStore, VectorRecord


def list_knowledge_files(knowledge_dir: str) -> List[str]:
    files = []
    for name in os.listdir(knowledge_dir):
        p = os.path.join(knowledge_dir, name)
        if os.path.isfile(p) and (
            name.endswith(".txt") or name.endswith(".md") or name.endswith(".pdf")
        ):
            files.append(p)
    return sorted(files)


def read_text_file(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def read_pdf_file(path: str) -> str:
    reader = PdfReader(path)
    parts = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        if txt.strip():
            parts.append(txt)
    return "\n\n".join(parts)


def load_file_text(path: str) -> str:
    if path.endswith(".pdf"):
        return read_pdf_file(path)
    return read_text_file(path)


def simple_chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    """
    Slightly larger chunks for PDFs.
    """
    text = (text or "").strip()
    if not text:
        return []

    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
        if end == n:
            break
    return chunks


def build_chunks_from_files(knowledge_dir: str) -> Tuple[List[str], List[str], List[Dict]]:
    ids: List[str] = []
    docs: List[str] = []
    metas: List[Dict] = []

    for fp in list_knowledge_files(knowledge_dir):
        filename = os.path.basename(fp)

        try:
            text = load_file_text(fp)
        except Exception as e:
            # skip unreadable files but keep going
            continue

        chunks = simple_chunk_text(text)
        for idx, ch in enumerate(chunks):
            ids.append(f"{filename}:{idx}")
            docs.append(ch)
            metas.append({"source": filename, "chunk_index": idx})

    return ids, docs, metas


def ingest_knowledge_folder_to_local_store(store_path: str) -> Dict:
    knowledge_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "knowledge"))
    if not os.path.isdir(knowledge_dir):
        return {"ok": False, "detail": f"knowledge dir not found: {knowledge_dir}"}

    ids, docs, metas = build_chunks_from_files(knowledge_dir)
    if not docs:
        return {
            "ok": False,
            "detail": "No ingestible files found (.txt/.md/.pdf) or files were empty/unreadable.",
            "knowledge_dir": knowledge_dir,
        }

    embeddings = embed_texts(docs)

    store = LocalVectorStore(store_path)
    records = [
        VectorRecord(id=i, text=t, embedding=e, metadata=m)
        for i, t, e, m in zip(ids, docs, embeddings, metas)
    ]
    store.upsert_many(records)

    return {
        "ok": True,
        "store_path": store_path,
        "files_indexed": len(set(m["source"] for m in metas)),
        "chunks_indexed": len(docs),
        "knowledge_dir": knowledge_dir,
    }

