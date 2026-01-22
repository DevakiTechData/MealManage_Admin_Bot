import csv
import os
import re
from typing import List, Dict, Tuple

from pypdf import PdfReader

from llm_client import embed_texts, transcribe_audio
from rag.local_vector_store import LocalVectorStore, VectorRecord


def list_knowledge_files(knowledge_dir: str) -> List[str]:
    files = []
    # Approved extensions including audio
    exts = (".txt", ".md", ".pdf", ".csv", ".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".wav", ".webm")
    for name in os.listdir(knowledge_dir):
        p = os.path.join(knowledge_dir, name)
        if os.path.isfile(p) and name.lower().endswith(exts):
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


def read_csv_file(path: str) -> str:
    filename = os.path.basename(path)
    parts = []
    
    # Special handling for MealSchool.csv using regex due to malformed JSON
    # (We keep this because standard CSV parsers fail on that specific file)
    if "MealSchool.csv" in filename:
        pattern = re.compile(r'^(\d+),.*,"([^"]+)",[^,]+,\d+,')
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                match = pattern.search(line)
                if match:
                    sid = match.group(1)
                    name = match.group(2)
                    parts.append(f"School: {name} (ID: {sid})")
        return "\n\n---\n\n".join(parts)

    # Generic CSV handling for all other tables/databases
    # This reads the header row and formats every other row as:
    # "Column1: Value1\nColumn2: Value2..."
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            # Check if file has a header
            sample = f.read(2048)
            f.seek(0)
            has_header = csv.Sniffer().has_header(sample)
            
            if has_header:
                reader = csv.DictReader(f)
                for row in reader:
                    # Filter out empty values to keep chunks clean
                    clean_row = {k: v.strip() for k, v in row.items() if v and v.strip()}
                    if not clean_row:
                        continue
                    
                    # Create a text block for this row
                    # Add Filename context so RAG knows where it came from
                    lines = [f"Source: {filename}"] 
                    for k, v in clean_row.items():
                        lines.append(f"{k}: {v}")
                    
                    parts.append("\n".join(lines))
            else:
                # Fallback for no header: just comma separated
                reader = csv.reader(f)
                for row in reader:
                    cleaned = [c.strip() for c in row if c.strip()]
                    if cleaned:
                        parts.append(f"Source: {filename}\n" + ", ".join(cleaned))

    except Exception as e:
        print(f"Error parsing CSV {filename}: {e}")
        return ""

    return "\n\n---\n\n".join(parts)


def load_file_text(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return read_pdf_file(path)
    if ext == ".csv":
        return read_csv_file(path)
    if ext in (".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".wav", ".webm"):
        print(f"Transcribing audio: {os.path.basename(path)} ...")
        return transcribe_audio(path)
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
            print(f"Error reading {filename}: {e}")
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
            "detail": "No ingestible files found (.txt/.md/.pdf/.csv) or files were empty/unreadable.",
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

