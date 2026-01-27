from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Dict, Optional


_LOCK = Lock()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class SupportRequestCreate:
    reporter_user_id: str
    reporter_name: str
    reporter_email: str
    school_name: str
    issue: str
    status: str
    title: str
    description: str
    attachment_name: Optional[str] = None
    attachment_original_name: Optional[str] = None


def _next_id(existing_path: str) -> int:
    if not os.path.exists(existing_path):
        return 1
    last_id = 0
    with open(existing_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                last_id = max(last_id, int(obj.get("id") or 0))
            except Exception:
                continue
    return last_id + 1


def create_support_request(*, store_path: str, req: SupportRequestCreate) -> Dict[str, Any]:
    data_dir = os.path.dirname(store_path)
    os.makedirs(data_dir, exist_ok=True)
    # New: store each created ticket as its own JSON file for easy viewing.
    created_dir = os.path.join(data_dir, "created_tickets")
    os.makedirs(created_dir, exist_ok=True)
    with _LOCK:
        new_id = _next_id(store_path)
        created_at = _utc_now_iso()
        obj = {
            "id": new_id,
            "created_at_utc": created_at,
            "reporter_user_id": req.reporter_user_id,
            "reporter_name": req.reporter_name,
            "reporter_email": req.reporter_email,
            "school_name": req.school_name,
            "issue": req.issue,
            "status": req.status,
            "title": req.title,
            "description": req.description,
            "attachment_name": req.attachment_name or "",
            "attachment_original_name": req.attachment_original_name or "",
        }
        # Write per-ticket JSON
        ticket_path = os.path.join(created_dir, f"{new_id}.json")
        with open(ticket_path, "w", encoding="utf-8") as tf:
            json.dump(obj, tf, ensure_ascii=False, indent=2)
            tf.write("\n")
        # Keep legacy JSONL append (backward compatibility)
        with open(store_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    return {"ok": True, "id": new_id, "created_at_utc": created_at}

