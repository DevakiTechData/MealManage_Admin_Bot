from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class RetrievedTicket:
    ticket_id: str
    document: str
    metadata: Dict[str, Any]
    distance: float


def _safe_str(x: Any) -> str:
    return ("" if x is None else str(x)).strip()


def _support_csv_paths() -> List[str]:
    """
    Prefer the repository knowledge CSVs, but allow user-provided paths.
    """
    base_dir = os.path.dirname(os.path.dirname(__file__))  # bot/backend
    candidates = [
        os.path.join(base_dir, "knowledge", "SupportRequestOld1.csv"),
        os.path.join(base_dir, "knowledge", "SupportRequestOld.csv"),
        os.getenv("SUPPORT_TICKETS_CSV", "").strip(),
    ]
    return [p for p in candidates if p and os.path.exists(p)]


def _get_chroma_collection(*, chroma_path: str, collection_name: str):
    """
    Returns a Chroma collection using sentence-transformers embeddings.
    Lazy imports keep the rest of the app usable without these deps.
    """
    import chromadb  # type: ignore

    # Prefer Chroma's sentence-transformers embedding function if available.
    try:
        from chromadb.utils.embedding_functions import (  # type: ignore
            SentenceTransformerEmbeddingFunction,
        )
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Chroma sentence-transformers embedding function not available. "
            "Install dependencies: sentence-transformers"
        ) from e

    embed_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path=chroma_path)
    return client.get_or_create_collection(name=collection_name, embedding_function=embed_fn)


def ingest_support_csv_to_chroma(
    *,
    csv_path: Optional[str] = None,
    chroma_path: str,
    collection_name: str = "support_tickets",
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Ingest SupportRequestOld*.csv into persistent Chroma.

    1 document per ticket
    document text = title + description + comments
    metadata = ticket_id, school_id, school_name, type_code, status_code, created_on
    """
    chosen = csv_path
    if not chosen:
        paths = _support_csv_paths()
        chosen = paths[0] if paths else None
    if not chosen or not os.path.exists(chosen):
        return {"ok": False, "detail": "Support tickets CSV not found."}

    os.makedirs(chroma_path, exist_ok=True)
    col = _get_chroma_collection(chroma_path=chroma_path, collection_name=collection_name)

    ids: List[str] = []
    docs: List[str] = []
    metas: List[Dict[str, Any]] = []

    skipped = 0
    ingested = 0

    with open(chosen, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if limit is not None and ingested >= limit:
                break
            try:
                ticket_id = _safe_str(row.get("id") or row.get("ticket_id") or row.get("ID"))
                title = _safe_str(row.get("title") or row.get("Title"))
                description = _safe_str(row.get("description") or row.get("Description"))
                comments = _safe_str(row.get("comments") or row.get("support_response/comments") or row.get("comment"))

                type_code = _safe_str(row.get("typeCode") or row.get("type_code"))
                status_code = _safe_str(row.get("statusCode") or row.get("status_code"))
                school_name = _safe_str(row.get("schoolName") or row.get("school_name"))
                school_id = _safe_str(row.get("mealSchool_schoolId") or row.get("schoolId") or row.get("school_id"))
                created_on = _safe_str(row.get("createdOn") or row.get("created_on"))

                if not ticket_id:
                    skipped += 1
                    continue

                # document text = title + description + comments
                doc = "\n".join([p for p in [title, description, comments] if p]).strip()
                if not doc:
                    skipped += 1
                    continue

                ids.append(f"ticket:{ticket_id}")
                docs.append(doc)
                metas.append(
                    {
                        "ticket_id": ticket_id,
                        "school_id": school_id,
                        "school_name": school_name,
                        "type_code": type_code,
                        "status_code": status_code,
                        "created_on": created_on,
                    }
                )
                ingested += 1
            except Exception:
                skipped += 1
                continue

    # Upsert in one call (Chroma handles embeddings through embedding_function)
    if ids:
        col.upsert(ids=ids, documents=docs, metadatas=metas)

    return {
        "ok": True,
        "csv_path": chosen,
        "collection": collection_name,
        "chroma_path": chroma_path,
        "tickets_indexed": len(ids),
        "skipped": skipped,
    }


def retrieve_support_tickets(
    *,
    query: str,
    chroma_path: str,
    collection_name: str = "support_tickets",
    school_id: Optional[str] = None,
    type_code: Optional[str] = None,
    k: int = 5,
) -> List[RetrievedTicket]:
    """
    Retrieve similar tickets. Filters by school_id/type_code when provided.
    """
    q = (query or "").strip()
    if not q:
        return []

    col = _get_chroma_collection(chroma_path=chroma_path, collection_name=collection_name)

    where: Dict[str, Any] = {}
    if school_id:
        where["school_id"] = str(school_id).strip()
    if type_code:
        where["type_code"] = str(type_code).strip()

    results = col.query(
        query_texts=[q],
        n_results=max(1, min(int(k or 5), 25)),
        include=["documents", "metadatas", "distances"],
        where=where or None,
    )

    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    dists = (results.get("distances") or [[]])[0]
    ids = (results.get("ids") or [[]])[0]

    out: List[RetrievedTicket] = []
    for i, doc in enumerate(docs):
        md = metas[i] if i < len(metas) else {}
        dist = float(dists[i]) if i < len(dists) else 0.0
        tid = _safe_str((md or {}).get("ticket_id")) or _safe_str(ids[i] if i < len(ids) else "")
        out.append(RetrievedTicket(ticket_id=tid, document=str(doc or ""), metadata=dict(md or {}), distance=dist))
    return out

