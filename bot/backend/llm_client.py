import os
import base64
from typing import List, Dict, Any

from openai import OpenAI


_client = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set. Check backend/.env")
        _client = OpenAI(api_key=api_key)
    return _client


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Returns embeddings for a list of strings.
    """
    client = _get_client()
    model = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")

    # OpenAI embeddings: input can be list[str] :contentReference[oaicite:5]{index=5}
    resp = client.embeddings.create(model=model, input=texts)
    return [item.embedding for item in resp.data]


def generate_bot_reply_rag(
    *,
    user_id: str,
    user_name: str,
    message: str,
    contexts: List[Dict[str, Any]],
) -> str:
    """
    contexts = [{"text": "...", "source": "file.md", "distance": 0.12}, ...]
    """
    client = _get_client()
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # Build context block (with citations)
    if contexts:
        context_lines = []
        for i, c in enumerate(contexts, start=1):
            src = c.get("source", "unknown")
            txt = c.get("text", "")
            context_lines.append(f"[{i}] (source: {src}) {txt}")
        context_block = "\n\n".join(context_lines)
    else:
        context_block = ""

    instructions = (
        "You are a helpful MealManage Admin Assistant.\n"
        "Capabilities:\n"
        "1. School Info: If users ask about a school ID, use the provided context.\n"
        "2. Contacts: Remind users they can select a school in the dropdown to see the Principal's Contact Card.\n"
        "3. Drafts: If users want to reply to a ticket, suggest using the '✨' button for smart defaults.\n"
        "4. Knowledge: Answer FAQs based on the provided MealManage documentation.\n\n"
        "Use ONLY the provided CONTEXT to answer factual questions about the app/policies.\n"
        "If the answer is not in CONTEXT, say you don't have that info and ask what document or detail is missing.\n"
        "Keep answers short and actionable.\n"
        "When you use context, add citations like [1] or [2]."
    )

    user_input = (
        f"User: {user_name} (id={user_id})\n"
        f"Question: {message}\n\n"
        f"CONTEXT:\n{context_block if context_block else '(none)'}"
    )

    resp = client.responses.create(
        model=model,
        instructions=instructions,
        input=user_input,
    )

    text = (resp.output_text or "").strip()
    return text if text else "I’m not sure—can you rephrase your question?"


def transcribe_audio(file_path: str) -> str:
    """
    Transcribes audio file using OpenAI Whisper model.
    """
    client = _get_client()
    if not os.path.exists(file_path):
        return ""


def summarize_image_for_support(*, file_path: str, user_message: str = "") -> str:
    """
    Best-effort screenshot understanding using OpenAI vision (requires OPENAI_API_KEY).
    Returns short plain-text notes (what it shows + best-guess issue + next step).
    """
    if not os.path.exists(file_path):
        return ""

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return ""

    ext = os.path.splitext(file_path)[1].lower()
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(ext)
    if not mime:
        return ""

    try:
        with open(file_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        data_url = f"data:{mime};base64,{b64}"

        client = _get_client()
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        prompt = (
            "You are a MealManage support assistant. Read the screenshot and do your best to diagnose the issue.\n"
            "Output MUST be plain text (no markdown, no bullets) with exactly these 4 lines:\n"
            "What I see: <include exact error text if present>\n"
            "Likely issue: <best guess based on screenshot>\n"
            "Try this: <one concrete next step in MealManage>\n"
            "Question: <one clarifying question if needed, otherwise 'None'>\n"
        )
        if user_message.strip():
            prompt += f"\nUser message: {user_message.strip()}"

        resp = client.responses.create(
            model=model,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_image", "image_url": data_url},
                    ],
                }
            ],
        )
        return (resp.output_text or "").strip()
    except Exception as e:
        # Keep silent; screenshot understanding is best-effort.
        print(f"Image summary error for {file_path}: {e}")
        return ""
    
    try:
        with open(file_path, "rb") as audio_file:
            transcript = client.audio.transcriptions.create(
                model="whisper-1", 
                file=audio_file,
                response_format="text"
            )
        return transcript
    except Exception as e:
        print(f"Transcription error for {file_path}: {e}")
        return ""

