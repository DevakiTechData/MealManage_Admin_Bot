from __future__ import annotations

import csv
import os
import re
import tempfile
import traceback

from datetime import datetime, timezone
from threading import Lock
from typing import Dict, List, Tuple, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from llm_client import embed_texts, generate_bot_reply_rag
from rag.local_vector_store import LocalVectorStore
from rag.ingest_local import ingest_knowledge_folder_to_local_store


# Load backend/.env
BASE_DIR = os.path.dirname(__file__)
load_dotenv(os.path.join(BASE_DIR, ".env"))

app = FastAPI(title="Chatbot Backend", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # dev only
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = os.path.join(BASE_DIR, "data")
CSV_PATH = os.path.join(DATA_DIR, "user_ids.csv")
CSV_LOCK = Lock()

USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{3,32}$")
FIELDS = ["user_id", "name", "first_seen_utc", "last_seen_utc", "visits"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _prevent_csv_injection(value: str) -> str:
    if value and value[0] in ("=", "+", "-", "@"):
        return "'" + value
    return value


def _read_csv_rows(csv_path: str) -> Tuple[List[Dict[str, str]], List[str]]:
    if not os.path.exists(csv_path):
        return [], FIELDS

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        rows = [dict(r) for r in reader]
        return rows, header


def _normalize_rows(rows: List[Dict[str, str]], header: List[str]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for r in rows:
        uid = (r.get("user_id") or "").strip()
        if not uid:
            continue

        created_at = (r.get("created_at_utc") or "").strip()
        name = (r.get("name") or "").strip()
        first_seen = (r.get("first_seen_utc") or created_at or "").strip()
        last_seen = (r.get("last_seen_utc") or first_seen or "").strip()
        visits = (r.get("visits") or "1").strip()
        if not visits.isdigit():
            visits = "1"

        out.append(
            {
                "user_id": uid,
                "name": name,
                "first_seen_utc": first_seen or utc_now_iso(),
                "last_seen_utc": last_seen or utc_now_iso(),
                "visits": visits,
            }
        )
    return out


def _write_csv_rows_atomically(csv_path: str, rows: List[Dict[str, str]]) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    dir_name = os.path.dirname(csv_path)
    fd, tmp_path = tempfile.mkstemp(prefix="user_ids_", suffix=".csv", dir=dir_name)
    os.close(fd)

    try:
        with open(tmp_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            for r in rows:
                writer.writerow(
                    {
                        "user_id": _prevent_csv_injection(r["user_id"]),
                        "name": _prevent_csv_injection(r.get("name", "")),
                        "first_seen_utc": r["first_seen_utc"],
                        "last_seen_utc": r["last_seen_utc"],
                        "visits": r["visits"],
                    }
                )
        os.replace(tmp_path, csv_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _find_user(rows: List[Dict[str, str]], user_id: str) -> Optional[Dict[str, str]]:
    for r in rows:
        if r["user_id"] == user_id:
            return r
    return None


class UserIdRequest(BaseModel):
    user_id: str = Field(..., description="User ID (3-32 chars, letters/numbers/_/-)")
    name: Optional[str] = Field(None, description="User name (required only for new user)")


class ChatRequest(BaseModel):
    user_id: str
    message: str
    name: Optional[str] = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/ingest")
def ingest():
    try:
        store_path = os.path.join(DATA_DIR, "vectors.jsonl")
        return ingest_knowledge_folder_to_local_store(store_path)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


def get_user_or_request_name(user_id: str, name: Optional[str]) -> Dict:
    now = utc_now_iso()
    rows, header = _read_csv_rows(CSV_PATH)
    rows = _normalize_rows(rows, header)
    found = _find_user(rows, user_id)

    if found:
        found["last_seen_utc"] = now
        found["visits"] = str(int(found["visits"]) + 1)
        _write_csv_rows_atomically(CSV_PATH, rows)
        return {
            "saved": True,
            "needs_name": False,
            "user": {
                "user_id": found["user_id"],
                "name": found.get("name", "") or found["user_id"],
                "first_seen_utc": found["first_seen_utc"],
                "last_seen_utc": found["last_seen_utc"],
                "visits": int(found["visits"]),
                "existed": True,
            },
        }

    if not name:
        return {"saved": False, "needs_name": True, "user_id": user_id}

    new_row = {
        "user_id": user_id,
        "name": name,
        "first_seen_utc": now,
        "last_seen_utc": now,
        "visits": "1",
    }
    rows.append(new_row)
    _write_csv_rows_atomically(CSV_PATH, rows)

    return {
        "saved": True,
        "needs_name": False,
        "user": {
            "user_id": user_id,
            "name": name,
            "first_seen_utc": now,
            "last_seen_utc": now,
            "visits": 1,
            "existed": False,
        },
    }


@app.post("/api/user-id")
def user_id_flow(payload: UserIdRequest):
    user_id = payload.user_id.strip()
    name = (payload.name or "").strip() or None

    if not USER_ID_PATTERN.fullmatch(user_id):
        raise HTTPException(status_code=400, detail="Invalid user_id format.")
    if name is not None and (len(name) < 2 or len(name) > 50):
        raise HTTPException(status_code=400, detail="Name must be 2–50 characters.")

    try:
        with CSV_LOCK:
            return get_user_or_request_name(user_id, name)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"CSV operation failed: {e}")


@app.post("/api/chat")
def chat(payload: ChatRequest):
    user_id = (payload.user_id or "").strip()
    message = (payload.message or "").strip()
    name = (payload.name or "").strip() or "there"

    # 1) Validate input
    if not USER_ID_PATTERN.fullmatch(user_id):
        raise HTTPException(status_code=400, detail="Invalid user_id.")
    if not message:
        raise HTTPException(status_code=400, detail="Message is required.")

    # 2) Ensure OpenAI key exists (or fallback)
    if not os.getenv("OPENAI_API_KEY"):
        return {"reply": "LLM not configured (OPENAI_API_KEY missing).", "sources": []}

    # 3) Embed the query
    try:
        q_embed = embed_texts([message])[0]
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Embedding failed: {e}")

    # 4) Retrieve top-k similar chunks from local vector store
    try:
        store_path = os.path.join(DATA_DIR, "vectors.jsonl")  # created by /api/ingest
        top_k = int(os.getenv("RAG_TOP_K", "4"))

        store = LocalVectorStore(store_path)
        hits = store.search(q_embed, top_k=top_k)

        contexts = []
        for h in hits:
            meta = h.get("metadata") or {}
            contexts.append(
                {
                    "text": h.get("text", ""),
                    "source": meta.get("source", "unknown"),
                    "score": h.get("score", 0.0),
                }
            )
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Vector search failed: {e}")

    # 5) Generate answer using retrieved context (RAG)
    try:
        reply = generate_bot_reply_rag(
            user_id=user_id,
            user_name=name,
            message=message,
            contexts=contexts,
        )
        return {"reply": reply, "sources": contexts}
    except Exception as e:
        # Optional: graceful fallback for quota issues
        err_text = str(e)
        if "insufficient_quota" in err_text or "Error code: 429" in err_text:
            return {
                "reply": (
                    "LLM quota/billing issue detected. Your vector retrieval worked, "
                    "but the model response is unavailable right now."
                ),
                "sources": contexts,
            }

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"LLM generation failed: {e}")

