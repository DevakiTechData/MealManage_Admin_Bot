from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, TypedDict


class UserView(TypedDict):
    user_id: str
    name: str
    first_seen_utc: str
    last_seen_utc: str
    visits: int
    existed: bool


class UserIdFlowResult(TypedDict, total=False):
    saved: bool
    needs_name: bool
    user_id: str
    user: UserView


@dataclass(frozen=True)
class ChatMessage:
    user_id: str
    role: str  # "user" | "bot"
    text: str
    created_at_utc: str


class Storage(Protocol):
    def user_id_flow(self, *, user_id: str, name: Optional[str]) -> UserIdFlowResult: ...

    def get_user(self, *, user_id: str) -> Optional[UserView]: ...

    def record_chat_message(self, *, user_id: str, role: str, text: str) -> None: ...

    def list_chat_messages(self, *, user_id: str, limit: int = 50) -> List[ChatMessage]: ...

