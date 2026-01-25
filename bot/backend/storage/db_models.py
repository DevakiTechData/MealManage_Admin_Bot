from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(50), nullable=False, default="")
    first_seen_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_seen_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    visits: Mapped[int] = mapped_column(Integer, nullable=False, default=1)

    chat_messages: Mapped[list["ChatMessage"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(32), ForeignKey("users.user_id"), index=True)
    role: Mapped[str] = mapped_column(String(16), nullable=False)  # "user" | "bot"
    text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    user: Mapped[Optional[User]] = relationship(back_populates="chat_messages")

