from __future__ import annotations

import csv
import json
import os
import tempfile
from datetime import datetime, timezone
from threading import Lock
from typing import Dict, List, Optional, Tuple

from storage.base import ChatMessage, Storage, UserIdFlowResult, UserView


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _prevent_csv_injection(value: str) -> str:
    if value and value[0] in ("=", "+", "-", "@"):
        return "'" + value
    return value


FIELDS = ["user_id", "name", "first_seen_utc", "last_seen_utc", "visits"]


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
                "first_seen_utc": first_seen or _utc_now_iso(),
                "last_seen_utc": last_seen or _utc_now_iso(),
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


class CsvStorage(Storage):
    """
    Keeps existing behavior for user tracking (CSV) and adds optional
    server-side chat logging to a JSONL file for future DB migration.
    """

    def __init__(self, *, data_dir: str):
        self._data_dir = data_dir
        self._users_csv_path = os.path.join(self._data_dir, "user_ids.csv")
        self._chat_log_path = os.path.join(self._data_dir, "chat_logs.jsonl")
        self._csv_lock = Lock()
        self._chat_lock = Lock()

    def user_id_flow(self, *, user_id: str, name: Optional[str]) -> UserIdFlowResult:
        now = _utc_now_iso()

        with self._csv_lock:
            rows, header = _read_csv_rows(self._users_csv_path)
            rows = _normalize_rows(rows, header)
            found = _find_user(rows, user_id)

            if found:
                found["last_seen_utc"] = now
                found["visits"] = str(int(found["visits"]) + 1)
                _write_csv_rows_atomically(self._users_csv_path, rows)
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
            _write_csv_rows_atomically(self._users_csv_path, rows)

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

    def get_user(self, *, user_id: str) -> Optional[UserView]:
        with self._csv_lock:
            rows, header = _read_csv_rows(self._users_csv_path)
            rows = _normalize_rows(rows, header)
            found = _find_user(rows, user_id)
            if not found:
                return None
            return {
                "user_id": found["user_id"],
                "name": found.get("name", "") or found["user_id"],
                "first_seen_utc": found["first_seen_utc"],
                "last_seen_utc": found["last_seen_utc"],
                "visits": int(found.get("visits") or "1"),
                "existed": True,
            }

    def record_chat_message(self, *, user_id: str, role: str, text: str) -> None:
        os.makedirs(self._data_dir, exist_ok=True)
        rec = {
            "user_id": user_id,
            "role": role,
            "text": text,
            "created_at_utc": _utc_now_iso(),
        }
        line = json.dumps(rec, ensure_ascii=False)
        with self._chat_lock:
            with open(self._chat_log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def list_chat_messages(self, *, user_id: str, limit: int = 50) -> List[ChatMessage]:
        if limit <= 0:
            return []
        if not os.path.exists(self._chat_log_path):
            return []

        out: List[ChatMessage] = []
        with self._chat_lock:
            with open(self._chat_log_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if obj.get("user_id") != user_id:
                        continue
                    out.append(
                        ChatMessage(
                            user_id=user_id,
                            role=str(obj.get("role") or ""),
                            text=str(obj.get("text") or ""),
                            created_at_utc=str(obj.get("created_at_utc") or ""),
                        )
                    )
        return out[-limit:]

