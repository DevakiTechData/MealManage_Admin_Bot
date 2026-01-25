from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from rag.local_vector_store import LocalVectorStore, VectorRecord
from support.embeddings import embed_texts_auto


EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)


def redact_sensitive(text: str) -> str:
    t = text or ""
    t = EMAIL_RE.sub("[redacted-email]", t)
    t = URL_RE.sub("[redacted-url]", t)
    return t


@dataclass(frozen=True)
class SupportTicket:
    id: str
    title: str
    description: str
    comments: str
    created_on: str
    created_by: str
    school_name: str
    type_code: str
    status_code: str
    file_name: str
    download_uri: str

    def to_chunk_text(self) -> str:
        # Keep it compact but useful for retrieval
        parts = [
            "Support Ticket (historical)",
            f"id: {self.id}",
            f"category_hint(type_code): {self.type_code}",
            f"title: {self.title}",
            f"description: {self.description}",
        ]
        if self.comments:
            parts.append(f"support_response/comments: {self.comments}")
        if self.file_name:
            parts.append(f"attachment_fileName: {self.file_name}")
        if self.school_name:
            parts.append(f"school: {self.school_name}")
        if self.created_on:
            parts.append(f"createdOn: {self.created_on}")
        return "\n".join(parts)


def load_support_tickets(csv_path: str, *, limit: Optional[int] = None) -> List[SupportTicket]:
    if not os.path.exists(csv_path):
        return []

    out: List[SupportTicket] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row:
                continue
            out.append(
                SupportTicket(
                    id=str(row.get("id") or "").strip(),
                    created_by=str(row.get("createdBy") or "").strip(),
                    created_on=str(row.get("createdOn") or "").strip(),
                    school_name=str(row.get("schoolName") or "").strip(),
                    title=redact_sensitive(str(row.get("title") or "").strip()),
                    description=redact_sensitive(str(row.get("description") or "").strip()),
                    comments=redact_sensitive(str(row.get("comments") or "").strip()),
                    type_code=str(row.get("typeCode") or "").strip(),
                    status_code=str(row.get("statusCode") or "").strip(),
                    file_name=str(row.get("fileName") or "").strip(),
                    download_uri=str(row.get("downloadUri") or "").strip(),
                )
            )
            if limit is not None and len(out) >= limit:
                break
    return out


def ingest_support_csv_to_store(*, csv_path: str, store_path: str) -> Dict:
    tickets = load_support_tickets(csv_path)
    if not tickets:
        return {"ok": False, "detail": f"No rows found at {csv_path}"}

    docs = [t.to_chunk_text() for t in tickets]
    embeddings = embed_texts_auto(docs)

    store = LocalVectorStore(store_path)
    records: List[VectorRecord] = []
    for t, doc, emb in zip(tickets, docs, embeddings):
        records.append(
            VectorRecord(
                id=f"support:{t.id}",
                text=doc,
                embedding=emb,
                metadata={
                    "source": os.path.basename(csv_path),
                    "ticket_id": t.id,
                    "title": t.title,
                    "type_code": t.type_code,
                    "status_code": t.status_code,
                    "created_on": t.created_on,
                },
            )
        )

    store.upsert_many(records)
    return {
        "ok": True,
        "store_path": store_path,
        "tickets_indexed": len(tickets),
        "source_csv": csv_path,
    }

