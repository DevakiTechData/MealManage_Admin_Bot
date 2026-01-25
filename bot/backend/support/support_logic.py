from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

from rag.local_vector_store import LocalVectorStore
from support.embeddings import embed_texts_auto


IssueLabel = Literal["pending", "Menus", "Payments", "Reports", "Other"]

_NON_ANSWER_PHRASES = {
    "status changed as closed",
    "status changed as closed.",
    "closed",
    "resolved",
    "done",
    "fixed",
}

def is_draft_reply_command(message: str) -> bool:
    m = re.sub(r"\s+", " ", (message or "").strip().lower())
    return m.startswith("draft a reply to this support request based on past solutions")


def is_greeting(message: str) -> bool:
    m = re.sub(r"\s+", " ", (message or "").strip().lower())
    if not m:
        return True
    # Common short greetings / openers that shouldn't create a ticket
    greetings = {
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
        "hi there",
        "hello there",
    }
    if m in greetings:
        return True
    # Very short "hi/ok/thanks" style messages
    if len(m) <= 3 and m.isalpha():
        return True
    return False


def is_confusion(message: str) -> bool:
    """
    Messages like "I am unable to understand" should trigger clarification, not ticket drafting.
    """
    m = re.sub(r"\s+", " ", (message or "").strip().lower())
    if not m:
        return False
    phrases = (
        "i am unable to understand",
        "unable to understand",
        "i don't understand",
        "i do not understand",
        "not understanding",
        "not able to understand",
        "not clear",
        "can you explain",
        "please explain",
        "explain again",
        "what do you mean",
    )
    return any(p in m for p in phrases)


def looks_like_question(message: str) -> bool:
    m = (message or "").strip().lower()
    if "?" in m:
        return True
    starters = ("how ", "why ", "what ", "where ", "can ", "do i", "does ", "is ", "are ")
    return m.startswith(starters)


def looks_like_expectation(message: str) -> bool:
    """
    Statements like "X should be Y" are often a question about expected behavior.
    Treat these as "answer-first" in auto mode.
    """
    m = re.sub(r"\s+", " ", (message or "").strip().lower())
    if not m:
        return False
    return any(p in m for p in (" should ", " supposed to ", " expected to "))


def looks_like_issue_report(message: str) -> bool:
    """
    Non-question issue descriptions should be answered first (troubleshooting),
    not immediately drafted as a ticket.
    """
    m = re.sub(r"\s+", " ", (message or "").strip().lower())
    if not m:
        return False
    triggers = (
        "unable",
        "not able",
        "can't",
        "cannot",
        "won't",
        "not working",
        "doesn't work",
        "does not work",
        "failed",
        "error",
        "missing",
        "blank",
        "stuck",
        "issue",
        "problem",
    )
    return any(t in m for t in triggers)


def wants_ticket(message: str) -> bool:
    """
    Detect explicit intent to create/raise a support request.
    This should override quick-answers so we draft a ticket when asked.
    """
    m = re.sub(r"\s+", " ", (message or "").strip().lower())
    if not m:
        return False
    phrases = (
        "create a ticket",
        "raise a ticket",
        "open a ticket",
        "log a ticket",
        "submit a ticket",
        "create ticket",
        "raise ticket",
        "open ticket",
        "log ticket",
        "submit ticket",
        "create a support request",
        "raise a support request",
        "submit a support request",
        "support request",
        "create a request",
        "raise a request",
        "submit a request",
        "create a case",
        "raise a case",
        "open a case",
    )
    return any(p in m for p in phrases)


def is_followup(message: str) -> bool:
    """
    Short "still/same issue" replies that depend on prior context.
    These should not create a generic ticket draft without clarifying.
    """
    m = re.sub(r"\s+", " ", (message or "").strip().lower())
    if not m:
        return False
    if len(m) > 60:
        return False
    triggers = (
        "still",
        "same issue",
        "same problem",
        "not working",
        "not able",
        "unable",
        "issue",
        "problem",
        "it fails",
        "it is failing",
        "doesn't work",
        "does not work",
    )
    return any(t in m for t in triggers)


def classify_issue(message: str) -> IssueLabel:
    m = (message or "").lower()
    if any(k in m for k in ("menu", "publish", "cutoff", "breakfast", "lunch", "grade", "pre-order", "preorder")):
        return "Menus"
    if any(k in m for k in ("payment", "refund", "balance", "transaction", "card", "fee", "wallet")):
        return "Payments"
    if any(k in m for k in ("report", "claim", "export", "download report")):
        return "Reports"
    if any(k in m for k in ("pending", "stuck", "in progress", "status pending")):
        return "pending"
    return "Other"


def first_name(name: str) -> str:
    n = (name or "").strip()
    if not n:
        return ""
    return n.split()[0]


def build_ticket_description_template(*, message: str, issue: IssueLabel) -> str:
    msg = (message or "").strip()
    # Compact, numbered template to avoid huge drafts in the UI
    return "\n".join(
        [
            f"1) Summary: {msg}",
            "2) Steps to reproduce: (step 1) (step 2) (step 3)",
            "3) Expected result:",
            "4) Actual result / error message:",
            "5) Device/Browser:",
            "6) Attachments (screenshot/file):",
        ]
    ).strip()


def suggest_attachment_checklist(issue: IssueLabel) -> List[str]:
    if issue == "Menus":
        return [
            "Screenshot of the menu page where the issue occurs",
            "Menu type (Breakfast/Lunch) and date range",
            "Exact error message text (if any)",
        ]
    if issue == "Payments":
        return [
            "Student name/ID",
            "Transaction date and amount",
            "Screenshot of transaction history / error",
        ]
    if issue == "Reports":
        return [
            "Report name",
            "Filters/date range used",
            "Screenshot of the report page / error",
        ]
    return ["Screenshot or file showing the issue (if available)"]


def make_title(message: str, issue: IssueLabel) -> str:
    msg = re.sub(r"\s+", " ", (message or "").strip())
    if not msg:
        return f"{issue} issue"
    # Keep title short
    if len(msg) > 90:
        msg = msg[:87].rstrip() + "..."
    return msg


def _extract_best_comment_from_context(text: str) -> str:
    # pull the support_response/comments section if present
    marker = "support_response/comments:"
    idx = (text or "").find(marker)
    if idx == -1:
        return ""
    after = text[idx + len(marker) :].strip()
    # Stop at next key if present
    stop_keys = ["attachment_fileName:", "school:", "createdOn:"]
    stop_positions = [after.find(k) for k in stop_keys if after.find(k) != -1]
    if stop_positions:
        after = after[: min(stop_positions)].strip()
    return after.strip()


def _clean_support_comment(text: str) -> str:
    """
    Normalize historical 'comments' into something user-facing.
    Removes obvious signatures and ignores non-actionable status updates.
    """
    t = (text or "").strip()
    if not t:
        return ""

    # Remove common "status only" comments
    if re.sub(r"\s+", " ", t.lower()) in _NON_ANSWER_PHRASES:
        return ""

    # Drop common signatures / closers
    lines = [ln.rstrip() for ln in t.splitlines()]
    cleaned: List[str] = []
    for ln in lines:
        low = ln.strip().lower()
        if low in {"regards,", "regards", "thanks,", "thanks", "thank you", "thank you,"}:
            continue
        if "support team" in low:
            continue
        if low.startswith("mm support") or low.startswith("mealmanage support"):
            continue
        cleaned.append(ln)

    t2 = "\n".join(cleaned).strip()
    # Strip redundant leading greetings inside the comment
    t2 = re.sub(r"^(hi|hello)\b[^\n]*\n+", "", t2, flags=re.IGNORECASE).strip()

    # Still non-actionable?
    if re.sub(r"\s+", " ", t2.lower()) in _NON_ANSWER_PHRASES:
        return ""
    return t2


def format_support_answer(
    *,
    user_name: str,
    issue: IssueLabel,
    question: str,
    solution_text: str,
    screenshot_notes: str = "",
    similar: List["SimilarTicket"],
) -> str:
    solution = _clean_support_comment(solution_text)
    ss = (screenshot_notes or "").strip()

    parts: List[str] = []

    # Apple-style: direct, short, optional bullets, one closing question.
    # Avoid apologies / long closers; keep it demo-friendly.
    if solution:
        sol = re.sub(r"\n{3,}", "\n\n", solution).strip()
        sol_one_line = re.sub(r"\s+", " ", sol).strip()
        # Keep first ~2 sentences (best-effort) so we don't overwhelm the UI.
        sentences = re.split(r"(?<=[.!?])\s+", sol_one_line)
        sol_short = " ".join([s.strip() for s in sentences[:2] if s.strip()]).strip() or sol_one_line

        parts.append(sol_short)
        parts.append("If you’re seeing an error, paste the exact message or attach a screenshot.")
        parts.append("Did that solve it?")
    elif ss:
        # If we have screenshot understanding but no matching historical solution,
        # still provide a best-guess diagnosis and one next step.
        what_i_see = ""
        likely = ""
        try_this = ""
        q = ""
        for ln in [x.strip() for x in ss.splitlines() if x.strip()]:
            low = ln.lower()
            if low.startswith("what i see:"):
                what_i_see = ln.split(":", 1)[1].strip()
            elif low.startswith("likely issue:"):
                likely = ln.split(":", 1)[1].strip()
            elif low.startswith("try this:"):
                try_this = ln.split(":", 1)[1].strip()
            elif low.startswith("question:"):
                q = ln.split(":", 1)[1].strip()

        if what_i_see:
            parts.append(f"From the screenshot, I can see: {what_i_see}")
        if likely:
            parts.append(f"Likely issue: {likely}")
        if try_this:
            parts.append(f"Try this: {try_this}")

        if q and q.lower() != "none":
            parts.append(q)
        else:
            parts.append("Is that what you’re trying to do?")
    else:
        parts.append("What page are you on, and what exactly happens when you try it?")
        parts.append("If there’s an error message, paste it here (or attach a screenshot).")

    return "\n".join([p.strip() for p in parts if p.strip()]).strip()

@dataclass(frozen=True)
class SimilarTicket:
    ticket_id: str
    title: str
    score: float
    type_code: str
    status_code: str
    created_on: str


def retrieve_similar(
    *, store_path: str, message: str, top_k: int = 5
) -> Tuple[List[SimilarTicket], List[Dict[str, Any]]]:
    if not os.path.exists(store_path):
        return [], []
    store = LocalVectorStore(store_path)
    q = embed_texts_auto([message])[0]
    hits = store.search(q, top_k=top_k)

    sims: List[SimilarTicket] = []
    for h in hits:
        meta = h.get("metadata") or {}
        sims.append(
            SimilarTicket(
                ticket_id=str(meta.get("ticket_id") or ""),
                title=str(meta.get("title") or ""),
                score=float(h.get("score") or 0.0),
                type_code=str(meta.get("type_code") or ""),
                status_code=str(meta.get("status_code") or ""),
                created_on=str(meta.get("created_on") or ""),
            )
        )
    return sims, hits


def build_answer_from_hits(message: str, hits: List[Dict[str, Any]]) -> str:
    if not hits:
        return ""
    best = hits[0]
    comment = _extract_best_comment_from_context(best.get("text") or "")
    comment = _clean_support_comment(comment)
    if not comment:
        return ""
    return comment.strip()

