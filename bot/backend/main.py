from __future__ import annotations

import csv
import os
import re
import traceback
import uuid

from typing import Dict, List, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from llm_client import embed_texts, generate_bot_reply_rag
from rag.local_vector_store import LocalVectorStore
from rag.ingest_local import ingest_knowledge_folder_to_local_store
from storage.base import Storage
from storage.factory import get_storage
from support.support_kb import ingest_support_csv_to_store
from support.support_logic import (
    build_answer_from_hits,
    build_ticket_description_template,
    classify_issue,
    format_support_answer,
    is_draft_reply_command,
    is_confusion,
    is_greeting,
    is_followup,
    looks_like_expectation,
    looks_like_issue_report,
    looks_like_question,
    wants_ticket,
    make_title,
    retrieve_similar,
    suggest_attachment_checklist,
)
from support.quick_answers import quick_answer
from support.support_requests_store import SupportRequestCreate, create_support_request
from support_rag.chroma_support import ingest_support_csv_to_chroma, retrieve_support_tickets


# Load backend/.env
BASE_DIR = os.path.dirname(__file__)
load_dotenv(os.path.join(BASE_DIR, "..", ".env"))

app = FastAPI(title="Chatbot Backend", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # dev only
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = os.path.join(BASE_DIR, "data")
SUPPORT_STORE_PATH = os.path.join(DATA_DIR, "support_vectors.jsonl")
SUPPORT_REQUESTS_PATH = os.path.join(DATA_DIR, "support_requests.jsonl")
SUPPORT_CSV_PATH = os.path.join(BASE_DIR, "knowledge", "SupportRequestOld1.csv")
SUPPORT_ATTACHMENTS_DIR = os.path.join(DATA_DIR, "support_attachments")
SUPPORT_CHROMA_PATH = os.path.join(DATA_DIR, "chroma_db")
SUPPORT_CHROMA_COLLECTION = os.getenv("SUPPORT_CHROMA_COLLECTION", "support_tickets")

USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{3,32}$")


def storage_dep() -> Storage:
    # Cached singleton per process (see storage.factory.get_storage)
    return get_storage(data_dir=DATA_DIR)


class UserIdRequest(BaseModel):
    user_id: str = Field(..., description="User ID (3-32 chars, letters/numbers/_/-)")
    name: Optional[str] = Field(None, description="User name (required only for new user)")


class ChatRequest(BaseModel):
    user_id: str
    message: str
    name: Optional[str] = None


class SupportAssistRequest(BaseModel):
    user_id: str
    name: Optional[str] = None
    message: str
    mode: str = "auto"  # auto|answer|ticket
    school_name: Optional[str] = None
    reporter_email: Optional[str] = None
    context: Optional[str] = None
    attachment_name: Optional[str] = None
    attachment_original_name: Optional[str] = None


class SupportChatRequest(BaseModel):
    schoolId: Optional[str] = None
    schoolName: Optional[str] = None
    userEmail: Optional[str] = None
    message: str
    issueType: Optional[str] = None  # Menus/Payments/Reports/pending/Other
    attachment_name: Optional[str] = None
    attachment_original_name: Optional[str] = None


class SupportCreateRequest(BaseModel):
    user_id: str
    name: Optional[str] = None
    school_name: Optional[str] = None
    reporter_email: Optional[str] = None
    issue: str
    status: str = "New"
    title: str
    description: str
    attachment_name: Optional[str] = None
    attachment_original_name: Optional[str] = None


# -----------------
# API: School List
# -----------------

def load_schools_from_csv() -> List[Dict]:
    """
    Reads bot/backend/knowledge/MealSchool.csv and returns
    a list of {id, name, state} for the UI dropdown.
    Uses regex because the CSV has malformed multiline JSON fields.
    """
    csv_path = os.path.join(os.path.dirname(__file__), "knowledge", "MealSchool.csv")
    if not os.path.exists(csv_path):
        return []

    schools = []
    # Pattern: start with ID, ..., quoted Name, subdomain, int(school_id), ...
    # Example: 1, ... ,"CHALLENGE CHARTER SCHOOL",ccs,1,
    pattern = re.compile(r'^(\d+),.*,"([^"]+)",[^,]+,\d+,')

    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            for line in f:
                match = pattern.search(line)
                if match:
                    # Clean the line by removing the multiline JSON part starting with ,"{
                    # This allows standard CSV parsing of the initial fields
                    clean_line = line.split(',"{')[0]
                    # csv.reader expects an iterable, so we wrap the string in a list
                    reader = csv.reader([clean_line])
                    try:
                        row = next(reader)
                        # Ensure we have enough columns
                        if len(row) > 11:
                            sid = row[0]
                            # index 6: contactPEmail, 7: contactPName, 8: contactPPhone
                            # index 11: schoolName
                            contact_email = row[6] if row[6] != "NULL" else ""
                            contact_name = row[7] if row[7] != "NULL" else ""
                            contact_phone = row[8] if row[8] != "NULL" else ""
                            name = row[11]
                            
                            schools.append({
                                "id": sid, 
                                "name": name, 
                                "state": "", # Still hard to reach
                                "contact_email": contact_email,
                                "contact_name": contact_name,
                                "contact_phone": contact_phone
                            })
                    except Exception as parse_err:
                        print(f"Error parsing line for school {match.group(1)}: {parse_err}")
    except Exception as e:
        print(f"Error loading schools csv: {e}")
        return []
    
    # Sort alphabetically by name
    schools.sort(key=lambda x: x["name"])
    return schools


@app.get("/api/schools")
def get_schools():
    return {"schools": load_schools_from_csv()}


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


@app.post("/api/ingest/support")
def ingest_support():
    """
    Build the support-ticket retrieval index from knowledge/SupportRequestOld1.csv.
    Creates bot/backend/data/support_vectors.jsonl
    """
    try:
        return ingest_support_csv_to_store(csv_path=SUPPORT_CSV_PATH, store_path=SUPPORT_STORE_PATH)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ingest/support-chroma")
def ingest_support_chroma():
    """
    Build a persistent Chroma index from SupportRequestOld*.csv using sentence-transformers.
    Stores under bot/backend/data/chroma_db
    """
    try:
        return ingest_support_csv_to_chroma(
            csv_path=SUPPORT_CSV_PATH if os.path.exists(SUPPORT_CSV_PATH) else None,
            chroma_path=SUPPORT_CHROMA_PATH,
            collection_name=SUPPORT_CHROMA_COLLECTION,
        )
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


def _issue_type_to_type_codes(issue_type: str) -> List[str]:
    """
    Best-effort mapping of UI issue type to historical ticket type_code.
    This is heuristic; if it doesn't help retrieval, we fall back to unfiltered search.
    """
    it = (issue_type or "").strip().lower()
    if it == "menus":
        return ["2"]
    if it == "payments":
        return ["1"]
    if it == "reports":
        return ["4"]
    if it == "pending":
        return ["pending", "3"]
    return []


def _build_support_answer_from_retrieved(*, query: str, tickets: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Deterministic fallback when LLM isn't configured: we surface evidence and ask questions.
    Must not guess.
    """
    evidence = [{"ticket_id": t.get("ticket_id", ""), "short_reason": "Similar past case"} for t in tickets[:3]]
    return {
        "suggestedFix": [],
        "warnings": [],
        "quickQuestions": [
            "What page are you on and what exactly happens (missing / blank / error)?",
            "Can you paste the exact error text or attach a screenshot?",
        ],
        "createTicketDraft": {
            "issueType": "Other",
            "status": "New",
            "title": (query or "").strip()[:90] or "Support request",
            "description": (query or "").strip(),
        },
        "evidence": evidence,
    }


@app.post("/api/chat/support")
def chat_support(payload: SupportChatRequest):
    """
    Strict Support Chat endpoint:
    - Retrieves historical tickets from Chroma
    - Answers using ONLY retrieved tickets (no guessing)
    - If insufficient evidence: ask 1–2 questions or propose a ticket draft
    Returns structured JSON for the UI.
    """
    message = (payload.message or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="message is required")

    # Optional attachment analysis (best-effort)
    query = message
    if payload.attachment_name:
        try:
            from llm_client import summarize_image_for_support

            fp = os.path.join(SUPPORT_ATTACHMENTS_DIR, os.path.basename(payload.attachment_name))
            notes = summarize_image_for_support(file_path=fp, user_message=message)
            if notes:
                query = f"{query}\n\nScreenshot notes:\n{notes}"
        except Exception:
            pass

    issue_type = (payload.issueType or "").strip()
    if not issue_type:
        issue_type = classify_issue(query)

    # Retrieval (try filtered by type_code first)
    type_codes = _issue_type_to_type_codes(issue_type)
    retrieved = []
    for tc in (type_codes or [None]):
        hits = retrieve_support_tickets(
            query=query,
            chroma_path=SUPPORT_CHROMA_PATH,
            collection_name=SUPPORT_CHROMA_COLLECTION,
            school_id=(payload.schoolId or "").strip() or None,
            type_code=tc,
            k=5,
        )
        if hits:
            retrieved = hits
            break

    ticket_blocks: List[Dict[str, Any]] = []
    for t in retrieved:
        ticket_blocks.append(
            {
                "ticket_id": t.metadata.get("ticket_id") or t.ticket_id,
                "content": t.document,
                "type_code": t.metadata.get("type_code", ""),
                "status_code": t.metadata.get("status_code", ""),
                "school_name": t.metadata.get("school_name", ""),
            }
        )

    # If no OpenAI key, return a safe deterministic response (no guessing).
    if not os.getenv("OPENAI_API_KEY"):
        return _build_support_answer_from_retrieved(query=message, tickets=ticket_blocks)

    # STRICT prompt (internal; user-facing UI will render structured fields, not mention CSV/Chroma).
    system_prompt = (
        'You MUST answer using ONLY the retrieved tickets below. '
        'You MUST NOT guess or add steps not supported by the retrieved tickets. '
        'If the retrieved tickets do not contain enough evidence, ask 1–2 quick questions OR propose creating a ticket draft. '
        'Do not mention CSV/Chroma. You may say "based on past similar cases".\n\n'
        "Output format:\n"
        "1) Suggested Fix (3–6 bullets)\n"
        "2) Impact/Warning\n"
        "3) Quick Questions (0–2)\n"
        "4) Create Ticket Draft (Issue, Title, Description)\n"
        "5) Evidence: up to 3 ticket references\n"
    )

    tickets_text = "\n\n".join(
        [
            f"Ticket {t['ticket_id']}:\n{t['content']}"
            for t in ticket_blocks[:5]
            if (t.get("ticket_id") or "").strip() and (t.get("content") or "").strip()
        ]
    )

    user_prompt = (
        f"School: {payload.schoolName or ''} (id={payload.schoolId or ''})\n"
        f"User: {payload.userEmail or ''}\n"
        f"Message: {message}\n"
        f"IssueType: {issue_type}\n\n"
        f"Retrieved tickets:\n{tickets_text if tickets_text else '(none)'}"
    )

    # Ask model for raw formatted answer, then parse into JSON sections.
    try:
        client = None
        from openai import OpenAI

        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        resp = client.responses.create(
            model=model,
            instructions=system_prompt,
            input=user_prompt,
        )
        raw = (resp.output_text or "").strip()
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

    # Minimal parsing (best-effort, still safe). If parse fails, return raw as a single fix.
    def _section(prefix: str, text: str) -> str:
        idx = text.find(prefix)
        if idx == -1:
            return ""
        after = text[idx + len(prefix) :].strip()
        # stop at next section heading
        stops = ["2)", "3)", "4)", "5)"]
        stop_positions = [after.find(s) for s in stops if after.find(s) != -1]
        if stop_positions:
            after = after[: min(stop_positions)].strip()
        return after.strip()

    fixes = _section("1)", raw)
    warns = _section("2)", raw)
    qs = _section("3)", raw)
    draft = _section("4)", raw)
    ev = _section("5)", raw)

    def _bullets(block: str) -> List[str]:
        out = []
        for ln in (block or "").splitlines():
            ln = ln.strip().lstrip("-").strip()
            if ln:
                out.append(ln)
        return out

    response = {
        "suggestedFix": _bullets(fixes)[:6],
        "warnings": _bullets(warns)[:3] if warns else [],
        "quickQuestions": _bullets(qs)[:2] if qs else [],
        "createTicketDraft": {
            "issueType": issue_type,
            "status": "New",
            "title": (message[:90] or "Support request").strip(),
            "description": (draft or message).strip(),
        },
        "evidence": _bullets(ev)[:3] if ev else [],
        "raw": raw,
    }
    return response


@app.post("/api/support/assist")
def support_assist(payload: SupportAssistRequest):
    user_id = (payload.user_id or "").strip()
    name = (payload.name or "").strip() or ""
    message = (payload.message or "").strip()
    mode = (payload.mode or "auto").strip().lower()
    context = (payload.context or "").strip()
    attachment_name = (payload.attachment_name or "").strip()
    attachment_original_name = (payload.attachment_original_name or "").strip()

    if not USER_ID_PATTERN.fullmatch(user_id):
        raise HTTPException(status_code=400, detail="Invalid user_id.")
    if not message:
        raise HTTPException(status_code=400, detail="Message is required.")

    if is_greeting(message):
        fn = (name.split() or [""])[0].strip()
        return {
            "intent": "answer",
            "issue": "Other",
            "answer": (
                f"Hello{(' ' + fn) if fn else ''}, I’m MealManage Support Assistant.\n"
                "I can answer questions about MealManage, help you get support, assist with a request, and more.\n\n"
                "Some things you can ask me:\n"
                "- Claim report not generating\n"
                "- Refund or reverse a payment\n"
                "- Publish a menu or update cut-off time\n"
                "- Parents can’t place orders\n"
                "- Add/import students\n\n"
                "How may I help you today?"
            ),
            "similar_tickets": [],
        }

    if is_draft_reply_command(message):
        return {
            "intent": "answer",
            "issue": "Other",
            "answer": "Draft reply isn’t enabled in this simplified flow. Paste the request text here and tell me what tone you want, and I’ll draft a reply.",
            "similar_tickets": [],
        }

    if is_confusion(message):
        return {
            "intent": "answer",
            "issue": "Other",
            "answer": "No problem. Tell me what part is unclear and paste the exact text (or error message) you’re seeing.",
            "similar_tickets": [],
        }

    # If user sends a vague follow-up, use recent context to avoid generic drafts.
    effective_message = message
    if is_followup(message) and context:
        effective_message = f"{context}\nFollow-up: {message}"

    # If a screenshot/file is attached, try to extract useful details (best-effort).
    img_notes = ""
    if attachment_name:
        try:
            from llm_client import summarize_image_for_support

            file_path = os.path.join(SUPPORT_ATTACHMENTS_DIR, os.path.basename(attachment_name))
            img_notes = summarize_image_for_support(file_path=file_path, user_message=message)
            if img_notes:
                effective_message = (
                    f"{effective_message}\n\nAttached file: {attachment_original_name or attachment_name}\n"
                    f"Screenshot notes:\n{img_notes}"
                )
        except Exception:
            # Never fail the request due to screenshot parsing
            pass

    issue = classify_issue(effective_message)

    similar, hits = retrieve_similar(store_path=SUPPORT_STORE_PATH, message=effective_message, top_k=5)
    answer = build_answer_from_hits(effective_message, hits)

    # If the user explicitly asked to create a ticket/request, draft it (don’t short-circuit via quick answers).
    if wants_ticket(message):
        draft = {
            "issue": issue,
            "status": "New",
            "title": make_title(effective_message, issue) or "Support request",
            "description": build_ticket_description_template(message=effective_message, issue=issue),
            "attachment_checklist": suggest_attachment_checklist(issue),
        }
        return {
            "intent": "draft_ticket",
            "issue": issue,
            "draft": draft,
            "similar_tickets": [s.__dict__ for s in similar],
            "note": "Review and edit the draft before submitting.",
        }

    qa = quick_answer(effective_message)
    if qa:
        return {
            "intent": "answer",
            "issue": issue,
            "answer": qa,
            "similar_tickets": [],
        }

    # If a screenshot was attached but we couldn't extract meaningful notes and we have no matching solution,
    # propose a ticket draft so the admin can submit quickly.
    if attachment_name and not img_notes and not answer:
        draft = {
            "issue": issue,
            "status": "New",
            "title": make_title(effective_message, issue) or "Support help needed (screenshot attached)",
            "description": build_ticket_description_template(message=effective_message, issue=issue),
            "attachment_checklist": suggest_attachment_checklist(issue),
        }
        return {
            "intent": "draft_ticket",
            "issue": issue,
            "draft": draft,
            "similar_tickets": [s.__dict__ for s in similar],
            "note": "I couldn’t confidently read the screenshot. Review and submit this draft (the attachment will be included).",
        }

    wants_answer = (
        mode == "answer"
        or (
            mode == "auto"
            and (
                looks_like_question(message)
                or looks_like_expectation(message)
                or looks_like_issue_report(message)
                or (is_followup(message) and context)
                or bool(attachment_name)  # if user attached a screenshot, analyze first
            )
        )
    )
    if wants_answer:
        # Always respond in a human, support-agent style for questions.
        q = message if not context else f"{context}\n{message}"
        if attachment_name:
            q = (
                f"{q}\n\nAttached file: {attachment_original_name or attachment_name}\n"
                + (f"Screenshot notes:\n{img_notes}" if img_notes else "")
            ).strip()
        formatted = format_support_answer(
            user_name=name,
            issue=issue,
            question=q,
            solution_text=answer,
            screenshot_notes=img_notes if attachment_name else "",
            similar=similar,
        )
        return {
            "intent": "answer",
            "issue": issue,
            "answer": formatted,
            "similar_tickets": [s.__dict__ for s in similar],
        }

    # If we got an attachment but still ended up in ticket-first mode, avoid a generic draft.
    if attachment_name:
        return {
            "intent": "answer",
            "issue": issue,
            "answer": (
                "Thanks — I received the screenshot.\n"
                "What exactly happens on that screen (missing / blank / error message)? "
                "If you can paste the error text, I’ll draft the support request for you."
            ),
            "similar_tickets": [],
        }

    # Otherwise, draft a support request (ticket-first)
    draft = {
        "issue": issue,
        "status": "New",
        "title": make_title(effective_message, issue),
        "description": build_ticket_description_template(message=effective_message, issue=issue),
        "attachment_checklist": suggest_attachment_checklist(issue),
    }
    return {
        "intent": "draft_ticket",
        "issue": issue,
        "draft": draft,
        "similar_tickets": [s.__dict__ for s in similar],
        "note": "Review and edit the draft before submitting.",
    }


@app.post("/api/support/requests")
def support_create(payload: SupportCreateRequest):
    user_id = (payload.user_id or "").strip()
    name = (payload.name or "").strip() or ""
    issue = (payload.issue or "").strip() or "Other"
    status = (payload.status or "New").strip() or "New"
    title = (payload.title or "").strip()
    description = (payload.description or "").strip()
    school_name = (payload.school_name or "").strip()
    reporter_email = (payload.reporter_email or "").strip()

    if not USER_ID_PATTERN.fullmatch(user_id):
        raise HTTPException(status_code=400, detail="Invalid user_id.")
    if not title:
        raise HTTPException(status_code=400, detail="Title is required.")
    if not description:
        raise HTTPException(status_code=400, detail="Description is required.")

    try:
        res = create_support_request(
            store_path=SUPPORT_REQUESTS_PATH,
            req=SupportRequestCreate(
                reporter_user_id=user_id,
                reporter_name=name,
                reporter_email=reporter_email,
                school_name=school_name,
                issue=issue,
                status=status,
                title=title,
                description=description,
                attachment_name=payload.attachment_name,
                attachment_original_name=payload.attachment_original_name,
            ),
        )
        return res
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Support request create failed: {e}")


@app.post("/api/support/attachments")
async def upload_support_attachment(file: UploadFile = File(...)):
    """
    Upload a screenshot/file for a support request.
    Stores it under bot/backend/data/support_attachments and returns the stored filename.
    """
    if not file or not file.filename:
        raise HTTPException(status_code=400, detail="File is required.")

    os.makedirs(SUPPORT_ATTACHMENTS_DIR, exist_ok=True)

    original_name = os.path.basename(file.filename)
    _, ext = os.path.splitext(original_name)
    ext = ext[:16]  # prevent weird long extensions
    stored_name = f"{uuid.uuid4().hex}{ext}"
    out_path = os.path.join(SUPPORT_ATTACHMENTS_DIR, stored_name)

    try:
        content = await file.read()
        # demo-safe limit: 10MB
        if content and len(content) > 10 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="File too large (max 10MB).")
        with open(out_path, "wb") as f:
            f.write(content or b"")
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

    return {"ok": True, "stored_name": stored_name, "original_name": original_name}

@app.post("/api/user-id")
def user_id_flow(payload: UserIdRequest, storage: Storage = Depends(storage_dep)):
    user_id = payload.user_id.strip()
    name = (payload.name or "").strip() or None

    if not USER_ID_PATTERN.fullmatch(user_id):
        raise HTTPException(status_code=400, detail="Invalid user_id format.")
    if name is not None and (len(name) < 2 or len(name) > 50):
        raise HTTPException(status_code=400, detail="Name must be 2–50 characters.")

    try:
        return storage.user_id_flow(user_id=user_id, name=name)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"User operation failed: {e}")


@app.get("/api/users/{user_id}")
def get_user(user_id: str, storage: Storage = Depends(storage_dep)):
    user_id = (user_id or "").strip()
    if not USER_ID_PATTERN.fullmatch(user_id):
        raise HTTPException(status_code=400, detail="Invalid user_id.")
    u = storage.get_user(user_id=user_id)
    if not u:
        raise HTTPException(status_code=404, detail="User not found.")
    return {"user": u}


@app.get("/api/chats/{user_id}")
def get_chat_history(
    user_id: str,
    limit: int = Query(default=50, ge=1, le=500),
    storage: Storage = Depends(storage_dep),
):
    user_id = (user_id or "").strip()
    if not USER_ID_PATTERN.fullmatch(user_id):
        raise HTTPException(status_code=400, detail="Invalid user_id.")

    msgs = storage.list_chat_messages(user_id=user_id, limit=limit)
    return {"messages": [m.__dict__ for m in msgs]}


@app.post("/api/chat")
def chat(payload: ChatRequest, storage: Storage = Depends(storage_dep)):
    user_id = (payload.user_id or "").strip()
    message = (payload.message or "").strip()
    name = (payload.name or "").strip() or "there"

    # 1) Validate input
    if not USER_ID_PATTERN.fullmatch(user_id):
        raise HTTPException(status_code=400, detail="Invalid user_id.")
    if not message:
        raise HTTPException(status_code=400, detail="Message is required.")

    # Optional: record user message server-side (prepares for DB integration)
    try:
        storage.record_chat_message(user_id=user_id, role="user", text=message)
    except Exception:
        # Chat logging should not break primary chat flow
        pass

    # 2) Ensure OpenAI key exists (or fallback)
    if not os.getenv("OPENAI_API_KEY"):
        reply = "LLM not configured (OPENAI_API_KEY missing)."
        try:
            storage.record_chat_message(user_id=user_id, role="bot", text=reply)
        except Exception:
            pass
        return {"reply": reply, "sources": []}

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
        try:
            storage.record_chat_message(user_id=user_id, role="bot", text=reply)
        except Exception:
            pass
        return {"reply": reply, "sources": contexts}
    except Exception as e:
        # Optional: graceful fallback for quota issues
        err_text = str(e)
        if "insufficient_quota" in err_text or "Error code: 429" in err_text:
            reply = (
                "LLM quota/billing issue detected. Your vector retrieval worked, "
                "but the model response is unavailable right now."
            )
            try:
                storage.record_chat_message(user_id=user_id, role="bot", text=reply)
            except Exception:
                pass
            return {
                "reply": (
                    reply
                ),
                "sources": contexts,
            }

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"LLM generation failed: {e}")

