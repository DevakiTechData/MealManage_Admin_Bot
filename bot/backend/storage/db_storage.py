from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import List, Optional

from storage.base import ChatMessage, Storage, UserIdFlowResult, UserView
from storage.db_models import Base, ChatMessage as ChatMessageModel, User as UserModel


def _utc_now_dt() -> datetime:
    return datetime.now(timezone.utc)


def _dt_to_iso(dt: datetime) -> str:
    # Ensure timezone-aware ISO for consistency with existing API fields
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


class DbStorage(Storage):
    """
    SQLAlchemy-backed storage (sync). Intended for SQLite/Postgres.
    Enable by setting STORAGE_BACKEND=db and DATABASE_URL.
    """

    def __init__(self, *, database_url: str):
        try:
            from sqlalchemy import create_engine
            from sqlalchemy.orm import sessionmaker
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "Database storage requires SQLAlchemy. Install it and retry."
            ) from e

        self._database_url = database_url
        self._engine = create_engine(
            database_url,
            future=True,
            pool_pre_ping=True,
            connect_args={"check_same_thread": False}
            if database_url.startswith("sqlite")
            else {},
        )
        Base.metadata.create_all(self._engine)
        self._Session = sessionmaker(bind=self._engine, autoflush=False, autocommit=False, future=True)

    def user_id_flow(self, *, user_id: str, name: Optional[str]) -> UserIdFlowResult:
        now = _utc_now_dt()
        with self._Session() as s:
            u = s.get(UserModel, user_id)
            if u:
                u.last_seen_utc = now
                u.visits = int(u.visits or 0) + 1
                s.commit()
                return {
                    "saved": True,
                    "needs_name": False,
                    "user": {
                        "user_id": u.user_id,
                        "name": u.name or u.user_id,
                        "first_seen_utc": _dt_to_iso(u.first_seen_utc),
                        "last_seen_utc": _dt_to_iso(u.last_seen_utc),
                        "visits": int(u.visits),
                        "existed": True,
                    },
                }

            if not name:
                return {"saved": False, "needs_name": True, "user_id": user_id}

            u = UserModel(
                user_id=user_id,
                name=name,
                first_seen_utc=now,
                last_seen_utc=now,
                visits=1,
            )
            s.add(u)
            s.commit()
            return {
                "saved": True,
                "needs_name": False,
                "user": {
                    "user_id": u.user_id,
                    "name": u.name,
                    "first_seen_utc": _dt_to_iso(u.first_seen_utc),
                    "last_seen_utc": _dt_to_iso(u.last_seen_utc),
                    "visits": 1,
                    "existed": False,
                },
            }

    def get_user(self, *, user_id: str) -> Optional[UserView]:
        with self._Session() as s:
            u = s.get(UserModel, user_id)
            if not u:
                return None
            return {
                "user_id": u.user_id,
                "name": u.name or u.user_id,
                "first_seen_utc": _dt_to_iso(u.first_seen_utc),
                "last_seen_utc": _dt_to_iso(u.last_seen_utc),
                "visits": int(u.visits),
                "existed": True,
            }

    def record_chat_message(self, *, user_id: str, role: str, text: str) -> None:
        now = _utc_now_dt()
        with self._Session() as s:
            u = s.get(UserModel, user_id)
            if not u:
                # Create a minimal user row so chat logs can be persisted
                u = UserModel(
                    user_id=user_id,
                    name="",
                    first_seen_utc=now,
                    last_seen_utc=now,
                    visits=0,
                )
                s.add(u)
                s.flush()

            msg = ChatMessageModel(user_id=user_id, role=role, text=text, created_at_utc=now)
            s.add(msg)
            s.commit()

    def list_chat_messages(self, *, user_id: str, limit: int = 50) -> List[ChatMessage]:
        if limit <= 0:
            return []
        from sqlalchemy import select

        with self._Session() as s:
            rows = (
                s.execute(
                    select(ChatMessageModel)
                    .where(ChatMessageModel.user_id == user_id)
                    .order_by(ChatMessageModel.id.desc())
                    .limit(limit)
                )
                .scalars()
                .all()
            )

        rows.reverse()
        return [
            ChatMessage(
                user_id=r.user_id,
                role=r.role,
                text=r.text,
                created_at_utc=_dt_to_iso(r.created_at_utc),
            )
            for r in rows
        ]


def default_sqlite_url(data_dir: str) -> str:
    os.makedirs(data_dir, exist_ok=True)
    db_path = os.path.join(data_dir, "app.db")
    # 4 slashes => absolute path in URL
    return f"sqlite:///{db_path}"

