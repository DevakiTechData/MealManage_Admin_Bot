# MealManage Admin Support Bot (Ask MMSA)

This project is a demo-friendly **MealManage Admin Support Assistant** chatbot:

- **UI**: static HTML/CSS/JS chat widget (`bot/chatbot-ui/`)
- **Backend**: FastAPI API server (`bot/backend/`)
- **Knowledge + Support history**: CSV/PDF/TXT in `bot/backend/knowledge/`
- **Support tickets (Phase 1)**: CSV/JSONL-first storage with an upgrade path to DB

## Requirements (what the bot should do)

### A) Instant self-help (before creating a ticket)

- Detect issue type: **Menus / Payments / Reports / pending / Other**
- Use historical support tickets (`SupportRequestOld.csv`, `SupportRequestOld1.csv`) to:
  - retrieve similar past tickets
  - extract the best resolution from **comments**
  - respond with **clear, step-by-step fix** and **warnings/impact** (when relevant)

### B) Guided “Ticket Builder” (mirrors the Support Request form)

- If not solved quickly, the bot should create a draft that matches the UI fields:
  - **Issue** (Menus/Payments/Reports/pending/Other)
  - **Status** (default **New**)
  - **Title**
  - **Description**
  - **Attachment** (optional)
- User reviews/edits and submits (same as clicking Save on the form).

### C) Attachments + screenshot understanding

- Allow attaching screenshots/files by:
  - paperclip choose file
  - paste screenshot (Ctrl/Cmd+V)
  - drag & drop
- Backend attempts screenshot understanding (if `OPENAI_API_KEY` is set).
- If screenshot cannot be confidently interpreted, the bot should suggest creating a ticket draft.

## Functional flow (end-to-end)

### 1) Login + session

- UI collects **User ID + Name + School name** and stores it in `localStorage`.

### 2) Asking a question (instant help)

1. User asks a question in chat.
2. UI calls `POST /api/support/assist` with a short context window.
3. Backend:
   - runs intent detection
   - tries quick answers (common how-to)
   - retrieves similar historical tickets from the local vector store
   - returns a **structured “quick help” card** (title + quick checks + questions + chips + next step)
4. UI renders the structured card (with clickable chips).

### 3) Creating a ticket draft

The user can create a ticket draft in two ways:

- Type **“create ticket”** (even with small typos like “create aticket”)
- Switch to the **Create Ticket** tab (top action bar), then describe the issue

When drafting, the backend uses the **previous meaningful user issue** from conversation context (not the literal “create ticket” text) for Title/Summary.

### 4) Submitting the ticket

1. Bot returns a **draft bubble**.
2. User clicks **Proceed** to open the Support Request modal.
3. User edits fields and clicks **Save**.
4. UI calls `POST /api/support/requests`.
5. Backend stores to:
   - `bot/backend/data/support_requests.jsonl` (append-only JSONL, Phase 1), and
   - `bot/backend/data/created_tickets/<id>.json` (one JSON file per ticket)

## Project structure

### Root

- `README.md`: this documentation
- `bot/`: app (backend + UI + Python deps)

### `bot/chatbot-ui/` (frontend)

- `index.html`: chat UI + all JS behavior (login, chat, attachments, support request modal)
- `styles.css`: UI styling
- `assets/`: logo and images used by UI
  - Launcher icon uses `assets/Boticon1.png` (replaces “MA” text)
  - Header logo uses `assets/logo.png`

### `bot/backend/` (backend)

- `main.py`: FastAPI app, endpoints, routing/orchestration
- `llm_client.py`: OpenAI calls (chat completions, embeddings, screenshot understanding)
- `knowledge/`: source documents (FAQs, PDFs, CSVs including support history)
- `data/`: local runtime data
  - `support_vectors.jsonl`: local vector store for support ticket retrieval (RAG)
  - `support_requests.jsonl`: newly created support requests (Phase 1 store, JSONL)
  - `created_tickets/`: one JSON file per created ticket (`<id>.json`)
  - `support_attachments/`: uploaded files (screenshots)
  - `vectors.jsonl`: local vector store for general knowledge RAG
- `rag/`: local ingestion + local vector store utilities
- `support/`: support assistant logic (intent detection, formatting, quick answers, ticket drafting)
- `support_rag/`: ChromaDB ingestion/retrieval (optional/advanced support retrieval)
- `storage/`: storage abstraction (CSV-first with DB-ready interfaces)

## How the bot works (high level)

### Data flow (UI → Backend → UI)

1. **User logs in** in the UI (User ID + Name + School name).
2. UI stores the profile in `localStorage` and shows the chat widget.
3. User sends a message (and optionally attaches a screenshot/file).
4. UI calls backend `POST /api/support/assist` (default support flow).
5. Backend decides whether to:
   - return a **helpful answer** as a **structured “quick help” card** (using quick rules + support-ticket retrieval), or
   - return a **support request draft** (Issue/Status/Title/Description), or
   - (when screenshot is attached) return a **best-guess diagnosis** using screenshot analysis.
6. UI renders the response:
   - For answers: a **quick help card** (title, checks, questions, chips, next step).
   - For drafts: a draft bubble with **Proceed** that opens the Support Request modal for review/edit/submit.

## Support assistant (Phase 1) behavior

The support assistant endpoint is:

- `POST /api/support/assist` (implemented in `bot/backend/main.py`)

It combines:

- **Intent detection** (`bot/backend/support/support_logic.py`)
  - Greetings (“hi/hello”) → greeting response
  - Confusion (“not clear / not understanding”) → clarify response
  - Explicit ticket intent (“create/raise/open a ticket / support request”) → draft ticket
  - Issue/expectation statements (“should/supposed to/expected”, “not working/error/unable”) → answer-first
- **Quick answers** (`bot/backend/support/quick_answers.py`)
  - Fast deterministic navigation answers for very common “where/how” questions.
- **Support RAG retrieval (CSV-first)** (`bot/backend/support/support_kb.py`, `bot/backend/support/support_logic.py`)
  - Uses `SupportRequestOld.csv` and `SupportRequestOld1.csv` (support history) to build/search a local vector store (`support_vectors.jsonl`)
  - Retrieves the most similar past tickets and extracts the best “comments” answer
- **Answer formatting / quick help cards** (`build_support_card`)
  - Always returns a clean title + quick checks + 0–2 questions + clickable chips + one next step
  - Includes targeted templates for common flows (example: claim reports, add payments, delete/unpublish)

## Support ticket system (draft → submit)

### 1) Drafting a ticket

Ticket drafts are created when:

- The user explicitly asks to **create/raise/open a ticket/support request**, or
- A screenshot is attached and the system can’t confidently diagnose it (fallback), or
- The message is clearly ticket-oriented (based on `mode` and intents).

Draft content includes:

- **Issue**: Menus / Payments / Reports / pending / Other
- **Status**: `New`
- **Title**: derived from the message
- **Description**: a structured template (summary + steps + expected/actual + environment)
- **Attachments**: suggested checklist + attached file (if present)

### 2) Submitting a ticket

From the draft bubble, the user clicks **Proceed** to open the Support Request modal.

On “Save”, the UI calls:

- `POST /api/support/requests`

The backend stores the request in:

- `bot/backend/data/support_requests.jsonl` (append-only JSONL), and
- `bot/backend/data/created_tickets/<id>.json` (one JSON file per ticket)

## Attachments (screenshots/files)

### Uploading

UI uploads to:

- `POST /api/support/attachments` (`multipart/form-data`)

Backend saves the file to:

- `bot/backend/data/support_attachments/<uuid>.<ext>`

and returns:

- `stored_name` (server filename) and `original_name` (user filename)

### Attaching in the UI

Supported ways to attach:

- Click the **paperclip** and choose a file
- **Paste** a screenshot directly into the chat (Ctrl/Cmd+V)
- **Drag & drop** a screenshot/file onto the chat widget

The “Send” button is enabled when:

- there is text **or** an attachment.

## Screenshot understanding (AI vision)

When a screenshot is attached, the backend attempts screenshot understanding via `llm_client.summarize_image_for_support`:

- Extracts what it sees + likely issue + one next step.
- This requires `OPENAI_API_KEY`.

Fallback:

- If screenshot analysis fails and there’s no matching historical solution, the backend returns a **ticket draft** so the admin can submit quickly.

## Running the app (local)

### Backend (FastAPI)

From `bot/`:

```bash
cd bot
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cd backend
uvicorn main:app --reload --host 127.0.0.1 --port 8001
```

Health check:

- `GET http://127.0.0.1:8001/health`

### Frontend (static)

From `bot/chatbot-ui/`:

```bash
cd bot/chatbot-ui
python -m http.server 8080 --bind 127.0.0.1
```

Open:

- `http://127.0.0.1:8080`

## Key API endpoints

### Core

- `GET /health`
- `POST /api/user-id` (login/create user)
- `GET /api/users/{user_id}` (fetch user)
- `GET /api/chats/{user_id}` (chat history)
- `POST /api/chat` (general knowledge chat)

### Support assistant + tickets

- `POST /api/ingest/support` (build local support vector index)
- `POST /api/support/assist` (main support assistant endpoint)
- `POST /api/support/attachments` (upload screenshot/file)
- `POST /api/support/requests` (create support request)

## Notes / constraints

- Storage is **CSV/JSONL-first** for Phase 1, with a `storage/` abstraction that can switch to DB later.
- Screenshot understanding is best-effort and depends on `OPENAI_API_KEY`.
- Runtime-generated files under `bot/backend/data/` (attachments, audits, created tickets) are **not meant to be committed** to git.

