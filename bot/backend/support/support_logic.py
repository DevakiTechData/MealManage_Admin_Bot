from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

from rag.local_vector_store import LocalVectorStore
from support.embeddings import embed_texts_auto


IssueLabel = Literal["pending", "Menus", "Payments", "Reports", "Other"]
IntentKind = Literal["how_to", "error", "not_working", "other"]

_MOJIBAKE_REPLACEMENTS: Dict[str, str] = {
    # Common UTF-8 bytes mis-decoded as CP1252, present in historical CSV exports.
    "â€™": "'",
    "â€˜": "'",
    "â€œ": '"',
    "â€�": '"',
    "â€“": "-",
    "â€”": "-",
    "â€¦": "...",
    # Sometimes curly apostrophes show up as this exact sequence in the CSV.
    "â??": "'",
    # Stray characters from mis-decoded non-breaking spaces / BOM.
    "Â ": " ",
    "Â": "",
    "ï»¿": "",
}


def _fix_mojibake(text: str) -> str:
    """
    Normalize common mojibake sequences into plain punctuation so UI output
    doesn't show artifacts like "canâ??t".
    """
    t = text or ""
    if not t:
        return ""
    for bad, good in _MOJIBAKE_REPLACEMENTS.items():
        if bad in t:
            t = t.replace(bad, good)
    return t

_NON_ANSWER_PHRASES = {
    "status changed as closed",
    "status changed as closed.",
    "closed",
    "resolved",
    "done",
    "fixed",
}

_NON_ACTIONABLE_HINTS = (
    "please share",
    "share some additional information",
    "additional information",
    "more information",
    "need more info",
    "need more information",
    "can you provide",
    "could you provide",
    "please provide",
    "please send",
    "send us",
    "provide details",
    "please clarify",
    "clarify the issue",
)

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

def detect_intent_kind(message: str) -> IntentKind:
    """
    Coarse intent classification for support flows:
    - how_to: navigation / "how do I" questions
    - error: explicit error messages/codes
    - not_working: "unable / not working / can't" style issues
    """
    m = re.sub(r"\s+", " ", (message or "").strip().lower())
    if not m:
        return "other"

    if any(k in m for k in ("error", "exception", "failed", "timeout", "forbidden", "unauthorized")) or re.search(
        r"\b(4\d\d|5\d\d)\b", m
    ):
        return "error"

    if looks_like_issue_report(m):
        return "not_working"

    if looks_like_question(m) and any(k in m for k in ("how", "where", "steps", "generate", "create", "add", "update")):
        return "how_to"

    return "other"


def wants_ticket(message: str) -> bool:
    """
    Detect explicit intent to create/raise a support request.
    This should override quick-answers so we draft a ticket when asked.
    """
    m = re.sub(r"\s+", " ", (message or "").strip().lower())
    if not m:
        return False

    # Be tolerant of small variations like "create aticket" / "create-ticket".
    # Only treat as ticket intent if it includes an action verb + a ticket/request keyword.
    return bool(
        re.search(
            r"\b(create|raise|open|submit|log)\b.*(ticket|support request|support-request|request|case)",
            m,
        )
    )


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


def type_code_to_issue(type_code: str) -> IssueLabel:
    """
    Map historical ticket typeCode (CSV) to UI issue labels.
    Based on SupportRequestOld*.csv patterns.
    """
    tc = str(type_code or "").strip()
    if tc == "2":
        return "Menus"
    if tc == "3":
        return "Payments"
    if tc == "4":
        return "Reports"
    if tc == "1":
        return "pending"
    return "Other"


def strip_formatting(text: str) -> str:
    """
    Remove markdown-like formatting so titles/descriptions look clean in UI.
    """
    t = _fix_mojibake(text or "")
    t = t.replace("**", "").replace("*", "")
    t = re.sub(r"\s+", " ", t).strip()
    return t


def extract_ticket_seed(*, message: str, context: str) -> str:
    """
    If user says "create ticket", use the previous meaningful user message as the ticket seed.
    The UI provides context like:
      User: ...
      Bot: ...
    """
    msg = re.sub(r"\s+", " ", (message or "").strip().lower())
    ctx = (context or "").strip()
    if not ctx:
        return strip_formatting(message)

    # If the message itself contains real details, keep it
    if msg and not wants_ticket(message) and len(msg) > 8:
        return strip_formatting(message)

    # Only skip exact “command” style messages.
    # IMPORTANT: do NOT use substring matching here (e.g. "no" would match "not"),
    # otherwise we accidentally skip real issues like "info is not visible".
    skip_exact = {
        "create ticket",
        "raise ticket",
        "open ticket",
        "submit ticket",
        "log ticket",
        "create a ticket",
        "raise a ticket",
        "open a ticket",
        "submit a ticket",
        "log a ticket",
        "create support request",
        "support request",
        "yes",
        "no",
        "ok",
        "okay",
        "thanks",
        "thank you",
        "i dont have error",
        "i don't have error",
        "no error",
    }

    # Walk backwards through user lines to find the last meaningful one
    lines = [ln.strip() for ln in ctx.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if not ln.lower().startswith("user:"):
            continue
        content = ln.split(":", 1)[1].strip()
        low = re.sub(r"\s+", " ", content.lower())
        if not content:
            continue
        # Never use a ticket command as the seed (e.g. "create ticket", "create aticket")
        if wants_ticket(content):
            continue
        if low in skip_exact:
            continue
        if len(content) < 6:
            continue
        return strip_formatting(content)

    return strip_formatting(message)


def is_negative(message: str) -> bool:
    m = re.sub(r"\s+", " ", (message or "").strip().lower())
    if not m:
        return False
    negatives = (
        "no",
        "nope",
        "not yet",
        "still",
        "still not",
        "didn't",
        "did not",
        "doesn't",
        "does not",
        "not working",
        "unable",
        "can't",
        "cannot",
    )
    return any(n == m or n in m for n in negatives)


def should_auto_draft(*, message: str, context: str) -> bool:
    """
    After we propose a fix, a short negative follow-up should move to ticket drafting.
    The UI provides a context window (last chat turns) via payload.context.
    """
    ctx = (context or "").lower()
    if not ctx:
        return False
    if not is_negative(message):
        return False
    # If we recently asked if it worked or suggested a ticket, and user says "no"/"still",
    # switch to ticket builder.
    markers = (
        "did that solve it",
        "create ticket tab",
        "switch to the create ticket tab",
        "support request draft",
    )
    return any(k in ctx for k in markers)

def first_name(name: str) -> str:
    n = (name or "").strip()
    if not n:
        return ""
    return n.split()[0]


def build_ticket_description_template(*, message: str, issue: IssueLabel) -> str:
    msg = strip_formatting((message or "").strip())

    mlow = msg.lower()
    # Special-case common, high-signal flows so drafts look “ready to submit”.
    if issue == "Menus" and any(k in mlow for k in ("delete", "remove", "unpublish")) and any(
        k in mlow for k in ("menu", "menu item", "items")
    ):
        return "\n".join(
            [
                f"Summary: {msg}",
                "",
                "Steps to reproduce:",
                "- Go to Manage → Menus → View Menus",
                "- Open the menu and select the date/day",
                "- Delete the item(s) and click Save",
                "",
                "Expected result:",
                "- Item(s) are removed for that day as intended",
                "",
                "Actual result / question:",
                "- Confirm whether you are deleting items, unpublishing the menu, or changing cut-off time",
                "",
                "Impact / warnings:",
                "- Deleting/unpublishing can cancel existing orders for those items",
                "- Cancelled orders may credit funds back to student accounts (depending on workflow)",
                "",
                "Environment:",
                "- Device/Browser:",
                "- Date/time:",
                "",
                "Attachment:",
                "- Screenshot/file (if available)",
            ]
        ).strip()

    # Default template (clean, form-like; no numbered list)
    return "\n".join(
        [
            f"Summary: {msg}",
            "",
            "Steps to reproduce:",
            "-",
            "",
            "Expected result:",
            "-",
            "",
            "Actual result / error message:",
            "-",
            "",
            "Environment:",
            "- Device/Browser:",
            "- Date/time:",
            "",
            "Attachment:",
            "- Screenshot/file (if available)",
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
    msg = strip_formatting(re.sub(r"\s+", " ", (message or "").strip()))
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

    # Drop common signatures / closers / boilerplate
    lines = [ln.rstrip() for ln in t.splitlines()]
    cleaned: List[str] = []
    for ln in lines:
        low = ln.strip().lower()
        # Status-only updates (not a fix)
        if low.startswith("status changed"):
            continue
        # Requests for information (not a fix)
        if any(p in low for p in _NON_ACTIONABLE_HINTS):
            continue
        # Common non-solution boilerplate
        if low.startswith("apologies") or low.startswith("sorry"):
            continue
        if "apolog" in low and ("delay" in low or "late" in low):
            continue
        if "please let us know" in low or "any further questions" in low:
            continue
        if low in {"regards,", "regards", "thanks,", "thanks", "thank you", "thank you,"}:
            continue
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


def _looks_actionable_solution(text: str) -> bool:
    """
    Heuristic: treat a comment as "actionable" only if it contains real steps,
    not just requests for more information.
    """
    t = re.sub(r"\s+", " ", (text or "").strip().lower())
    if not t:
        return False
    if any(p in t for p in _NON_ACTIONABLE_HINTS):
        return False
    step_markers = (
        "go to",
        "navigate",
        "click",
        "select",
        "choose",
        "open",
        "run",
        "generate",
        "export",
        "download",
        "save",
        "update",
        "refresh",
        "logout",
        "log out",
        "log in",
        "sign in",
    )
    if any(m in t for m in step_markers):
        return True
    # Multi-line comments are more likely to contain steps
    if "\n" in (text or ""):
        return True
    return False


def _title_case_short(text: str) -> str:
    t = strip_formatting(text or "")
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        return "Quick help"
    # Keep it short
    if len(t) > 42:
        t = t[:39].rstrip() + "..."
    # Make first letter uppercase, keep user capitalization otherwise
    return t[0].upper() + t[1:]

def _make_help_title(*, message: str, issue: IssueLabel) -> str:
    """
    Turn a user question into a short, action-style heading.
    Example: "How do I add a payment/deposit for a student?"
      -> "Add a payment/deposit for a student — quick help"
    """
    msg = strip_formatting(message or "")
    if not msg:
        return f"{issue} — quick help"

    t = re.sub(r"\s+", " ", msg).strip()
    t = re.sub(r"[?!.]+$", "", t).strip()

    low = t.lower()
    # Remove common question lead-ins
    low = re.sub(
        r"^(how do i|how to|where do i|where can i|can i|can we|do i|does it|is there a way to)\s+",
        "",
        low,
        flags=re.IGNORECASE,
    ).strip()
    # Re-apply original casing from stripped version by using low as content
    cleaned = low
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return f"{issue} — quick help"

    # Capitalize first letter
    cleaned = cleaned[0].upper() + cleaned[1:]
    # Slight normalization for common phrasing
    cleaned = cleaned.replace(" portal", " Admin portal")

    # Keep it readable (avoid truncating mid-word where possible)
    if len(cleaned) > 64:
        cleaned = cleaned[:64].rsplit(" ", 1)[0].rstrip() + "..."

    return f"{cleaned} — quick help"


def _chips(options: List[str]) -> str:
    return " ".join([f"[{strip_formatting(o)}]" for o in options if (o or "").strip()]).strip()

def _extract_first_url(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return ""
    m = re.search(r"(https?://[^\s\)\]]+)", t)
    return (m.group(1) if m else "").strip()


def build_support_card(
    *,
    issue: IssueLabel,
    intent_kind: IntentKind,
    user_message: str,
    solution_text: str,
) -> Dict[str, Any]:
    """
    Schema-first response for the UI (Ask Question mode):
      {
        "title": str,
        "checks": [{"text": str, "linkLabel"?: str, "linkUrl"?: str}],
        "questions": [{"q": str, "chips": [str]}],  # 0-2
        "choiceChips": [str],
        "nextStep": str
      }
    """
    msg = strip_formatting(user_message or "")
    mlow = msg.lower()

    # Default
    card: Dict[str, Any] = {
        "title": _make_help_title(message=msg, issue=issue),
        "checks": [],
        "questions": [],
        "choiceChips": [],
        "nextStep": "If it still doesn’t work, switch to Create Ticket and I’ll prefill the request based on your answers.",
    }

    # Clean solution (CSV comment) and extract steps
    sol = _clean_support_comment(solution_text)
    url_in_sol = _extract_first_url(sol)
    # Remove raw URLs from displayed text
    sol_no_url = re.sub(r"https?://[^\s\)\]]+", "", sol or "").strip()

    def add_check(text: str, link_label: str = "", link_url: str = "") -> None:
        item: Dict[str, Any] = {"text": strip_formatting(text)}
        if link_label and link_url:
            item["linkLabel"] = strip_formatting(link_label)
            item["linkUrl"] = link_url.strip()
        card["checks"].append(item)

    # ---- Specific template: cutoff times
    if "cutoff" in mlow or "cut-off" in mlow:
        card["title"] = "Cutoff times — quick help"
        # Link to a local help page served by the UI (no raw URL).
        add_check("Open the cutoff-times guide:", "Cutoff Time Manual", "help/cutoff-time-manual.html")
        add_check("Update ordering cutoffs for the required dates/meal types and save")

        card["questions"] = [
            {"q": "Which screen are you changing it from? (Menus / Settings / Other)", "chips": ["Menus", "Settings", "Other"]},
            {"q": "What happens when you save? (Blank / Error / Loading)", "chips": ["Blank", "Error", "Loading"]},
        ]
        card["choiceChips"] = ["Blank", "Error", "Loading"]
        return card

    # ---- Specific template: claim reports (better than noisy CSV matches)
    if issue == "Reports" and "claim" in mlow:
        card["title"] = "Claim reports — quick help"
        add_check("Go to Manage → Reports → Claim Report")
        add_check("Choose the report type (Daily / Monthly / Edit Check) and set the School Year + date range")
        add_check("Click Generate/Run")
        add_check("If it’s blank or errors: change one filter and retry, then refresh once and try again")
        card["questions"] = [
            {"q": "Which claim report are you running?", "chips": ["Daily", "Monthly", "Edit Check", "Other"]},
            {"q": "What happens when you click Generate? (Blank / Error / Loading)", "chips": ["Blank", "Error", "Loading"]},
        ]
        card["choiceChips"] = ["Daily", "Monthly", "Edit Check", "Blank", "Error", "Loading"]
        return card

    # ---- Specific template: add a payment/deposit
    if issue == "Payments" and "payment" in mlow and any(k in mlow for k in ("add", "deposit", "balance adjustment", "adjustment")):
        card["title"] = "Add a payment/deposit for a student — quick help"
        add_check("Go to Payments/Deposits in the Admin portal")
        add_check("Search and select the student")
        add_check("Enter the amount and payment details, then Save")
        add_check("Confirm the updated balance")
        card["questions"] = [
            {"q": "Are you adding a Deposit or a Balance Adjustment?", "chips": ["Deposit", "Balance Adjustment"]},
            {"q": "Is this for one student or multiple students?", "chips": ["One student", "Multiple students"]},
        ]
        card["choiceChips"] = ["Deposit", "Balance Adjustment", "One student", "Multiple students"]
        return card

    # ---- Specific template: deleting/unpublishing menus (order impact)
    if issue == "Menus" and any(k in mlow for k in ("delete", "remove", "unpublish")) and any(
        k in mlow for k in ("menu", "item", "items", "day", "date", "order", "orders")
    ):
        card["title"] = "Deleting / unpublishing menu items — quick help"
        add_check("Deleting items (or unpublishing a menu) can affect existing orders for that day.")
        add_check("If there are existing orders, deleting/unpublishing can cancel them; cancelled orders are typically credited back to student accounts (workflow-dependent).")
        if any(k in mlow for k in ("price", "pricing", "change price", "update price")):
            add_check("To change prices, the usual option is: unpublish → update price → publish again (orders for those items may be lost).")

        card["questions"] = [
            {"q": "Are there existing orders already placed for that day?", "chips": ["Yes", "No", "Not sure"]},
            {"q": "What are you trying to do?", "chips": ["Delete items", "Unpublish menu", "Change prices"]},
        ]
        card["choiceChips"] = ["Delete items", "Unpublish menu", "Change prices"]
        return card

    # ---- Generic: use actionable CSV steps when available, else minimal checks
    steps: List[str] = []
    if sol_no_url:
        raw_lines = [ln.strip(" -\t") for ln in sol_no_url.splitlines() if ln.strip()]
        if len(raw_lines) >= 2:
            steps = raw_lines
        else:
            one = re.sub(r"\s+", " ", sol_no_url).strip()
            steps = [s.strip() for s in re.split(r"(?<=[.!?])\s+", one) if s.strip()]
        steps = [strip_formatting(s) for s in steps if s]

    # Prefer 2 checks (compact)
    if steps:
        # Keep 3–6 items so the admin gets a usable procedure
        for s in steps[:6]:
            add_check(s)
        if url_in_sol:
            # Hide the raw URL behind a label
            add_check("Reference:", "Open link", url_in_sol)
    else:
        # Lightweight deterministic checks by category
        if issue == "Reports":
            # If this looks like a "claim report" how-to, give a concrete path.
            if "claim" in mlow:
                add_check("Go to Manage → Reports → Claim Report")
                add_check("Select the School Year and date range, then click Generate")
                add_check("If it’s blank, change one filter (meal type/grade) and try again")
                add_check("Refresh once and retry")
            else:
                add_check("Confirm the correct School Year and Date range")
                add_check("Try changing one filter and generate again")
                add_check("Refresh once and retry")
        elif issue == "Payments":
            if "add" in mlow and "payment" in mlow:
                add_check("Go to Payments/Deposits in the Admin portal")
                add_check("Search and select the student")
                add_check("Enter the amount and payment details, then Save")
                add_check("Confirm the updated balance")
            else:
                add_check("Confirm the student and transaction details (date/amount)")
                add_check("Refresh once and retry")
                add_check("If there is an error message, copy/paste it here")
        elif issue == "Menus":
            if "not visible" in mlow or "not showing" in mlow or ("menu" in mlow and "tomorrow" in mlow):
                add_check("Confirm the menu is created for the correct date and meal")
                add_check("Verify the menu is Published")
                add_check("Confirm the cutoff time has not passed")
                add_check("Check whether it’s missing in Admin view or Parent view")
            else:
                add_check("Confirm the menu is created for the correct date and meal")
                add_check("Verify the menu is Published and cutoff time has not passed")
                add_check("Refresh once and retry")
        else:
            add_check("Refresh once and retry")
            add_check("If there is an error message, copy/paste it here")

    # Two questions max (with chips for the 2nd question)
    q2_chips = ["Blank", "Error", "Loading"]
    card["questions"] = [
        {"q": "What page/screen are you on when it happens?", "chips": []},
        {"q": "What happens when you try it? (Blank / Error / Loading)", "chips": q2_chips},
    ]
    card["choiceChips"] = q2_chips
    return card


def format_support_answer(
    *,
    user_name: str,
    issue: IssueLabel,
    intent_kind: IntentKind,
    user_message: str,
    question: str,
    solution_text: str,
    screenshot_notes: str = "",
    similar: List["SimilarTicket"],
) -> str:
    """
    Human, support-style "quick help" format (text-only):
    - Title: "<short> — quick help"
    - Steps: "Quick checks" / "Most common steps" (from CSV when available)
    - Two quick questions (max 2)
    - Optional "Choose one" with bracket options (text, not UI buttons)
    - Optional "Note" / impact if supported by CSV
    - Subtle tip line about Create Ticket tab
    """
    solution = _clean_support_comment(solution_text)
    ss = (screenshot_notes or "").strip()

    def _extract_steps(sol: str) -> List[str]:
        sol = re.sub(r"\n{3,}", "\n\n", (sol or "")).strip()
        raw_lines = [ln.strip(" -\t") for ln in sol.splitlines() if ln.strip()]
        if len(raw_lines) >= 2:
            steps = raw_lines
        else:
            one = re.sub(r"\s+", " ", sol).strip()
            steps = [s.strip() for s in re.split(r"(?<=[.!?])\s+", one) if s.strip()]
        steps = [strip_formatting(s) for s in steps if s]
        return steps[:6]

    def _extract_warnings(sol: str, used_steps: List[str]) -> List[str]:
        if not sol:
            return []
        used = {strip_formatting(s).lower() for s in used_steps if s}
        out: List[str] = []
        for ln in [x.strip() for x in sol.splitlines() if x.strip()]:
            low = ln.lower()
            if any(k in low for k in ("warning", "impact", "will cancel", "cancel", "credited", "credit", "refund", "irreversible")):
                w = strip_formatting(ln)
                if w and w.lower() not in used and w not in out:
                    out.append(w)
        return out[:4]

    parts: List[str] = []

    if solution:
        steps = _extract_steps(solution)
        warnings = _extract_warnings(solution, steps)

        # If the “solution” is not actually actionable (common in CSV), fall back to questions.
        if not _looks_actionable_solution(solution) or len([s for s in steps if s]) < 2:
            solution = ""
            steps = []
            warnings = []

    m = (user_message or "").strip()
    mlow = m.lower()

    # ---- Predefined "quick help" templates (deterministic)
    template_steps: List[str] = []
    q1 = ""
    q2 = ""
    chips1: List[str] = []
    chips2: List[str] = []
    note: str = ""
    section_steps_label = "Quick checks"
    warnings: List[str] = []

    if issue == "Reports" and "claim" in mlow:
        section_steps_label = "Quick checks"
        template_steps = [
            "Confirm the correct School Year and Date range",
            "Try generating again after changing one filter (meal type/grade)",
            "Refresh once and retry",
        ]
        q1 = "Which claim report? Daily / Monthly / Edit Check / Other"
        q2 = "What happens when you click Generate? Blank / Error / Loading"
        chips1 = ["Daily", "Monthly", "Edit Check", "Other"]
        chips2 = ["Blank", "Error", "Loading"]
    elif issue == "Payments" and ("add a payment" in mlow or "add payment" in mlow):
        section_steps_label = "Most common steps"
        template_steps = [
            "Go to Payments/Deposits in the Admin portal",
            "Search and select the student",
            "Enter the amount and payment details",
            "Save and confirm the updated balance",
        ]
        q1 = "Are you adding a Deposit or a Balance Adjustment?"
        q2 = "Is this for one student or multiple students?"
        chips1 = ["Deposit", "Balance Adjustment"]
        chips2 = ["One student", "Multiple students"]
    elif issue == "Menus" and ("not visible" in mlow or "not showing" in mlow or ("menu" in mlow and "tomorrow" in mlow)):
        section_steps_label = "Quick checks"
        template_steps = [
            "Confirm the menu is created for the correct date and meal",
            "Verify the menu is Published",
            "Confirm the cutoff time has not passed",
        ]
        q1 = "Which meal is affected? Breakfast / Lunch"
        q2 = "Where is it missing? Admin view shows menu / Parent view does not show menu"
        chips1 = ["Breakfast", "Lunch"]
        chips2 = ["Admin view shows menu", "Parent view does not show menu"]
        # Only show impact note if supported by CSV warnings for this case
        if warnings:
            note = "Unpublishing/deleting items may impact existing orders (if any)."

    title = f"{_title_case_short(m)} — quick help"
    parts.append(title)
    parts.append("")

    # Prefer actionable CSV steps if available; otherwise use templates; otherwise ask questions.
    step_lines: List[str] = []
    if solution:
        step_lines = [s for s in steps if s]
        # Keep 3–6 bullets
        step_lines = step_lines[:6]
    elif template_steps:
        step_lines = template_steps

    if step_lines:
        parts.append(section_steps_label)
        parts.append("")
        parts.extend([f"- {s}" for s in step_lines])
        parts.append("")

    # Optional impact note (only when supported)
    if warnings and not note:
        note = warnings[0]
    if note:
        parts.append("Note")
        parts.append(note)
        parts.append("")

    parts.append("Two quick questions")
    parts.append("")

    # Keep max 2 questions; if no template questions, use generic.
    if not q1:
        q1 = "What page are you on when it happens?"
    if not q2:
        q2 = "What happens when you try it? Blank / Error / Loading"
        chips2 = chips2 or ["Blank", "Error", "Loading"]

    parts.append(q1)
    parts.append(q2)
    parts.append("")

    if chips1 or chips2:
        parts.append("Choose one")
        if chips1:
            parts.append(_chips(chips1))
        if chips2:
            parts.append(_chips(chips2))
        parts.append("")

    parts.append("Next step")
    parts.append("If it still doesn’t work, switch to Create Ticket and I’ll prefill the request based on your answers.")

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


def build_answer_from_hits(message: str, hits: List[Dict[str, Any]]) -> Tuple[str, str]:
    """
    Return (best_comment, ticket_id_used) from the top hits.
    """
    if not hits:
        return "", ""
    # Try the top matches until we find an actionable comment.
    for h in hits[:6]:
        meta = h.get("metadata") or {}
        tid = str(meta.get("ticket_id") or "").strip()
        comment = _extract_best_comment_from_context(h.get("text") or "")
        comment = _clean_support_comment(comment)
        if comment and _looks_actionable_solution(comment):
            return comment.strip(), tid
    return "", ""


def build_steps_from_hits(*, hits: List[Dict[str, Any]], max_steps: int = 6, max_hits: int = 6) -> List[str]:
    """
    Build a compact set of actionable steps by scanning multiple similar tickets.
    This improves "Quick checks" quality vs relying on a single comment.
    """
    if not hits:
        return []

    out: List[str] = []
    seen = set()

    def _extract_steps(sol: str) -> List[str]:
        sol = _clean_support_comment(sol)
        sol = re.sub(r"\n{3,}", "\n\n", (sol or "")).strip()
        if not sol:
            return []
        raw_lines = [ln.strip(" -\t") for ln in sol.splitlines() if ln.strip()]
        if len(raw_lines) >= 2:
            steps = raw_lines
        else:
            one = re.sub(r"\s+", " ", sol).strip()
            steps = [s.strip() for s in re.split(r"(?<=[.!?])\s+", one) if s.strip()]
        steps = [strip_formatting(s) for s in steps if s]
        return [s for s in steps if s]

    for h in hits[:max_hits]:
        comment = _extract_best_comment_from_context(h.get("text") or "")
        comment = _clean_support_comment(comment)
        if not comment:
            continue
        if not _looks_actionable_solution(comment):
            continue
        for s in _extract_steps(comment):
            key = s.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(s)
            if len(out) >= max_steps:
                return out
    return out

