from __future__ import annotations

import os
import re
from typing import List

import numpy as np


_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _hash_embed(text: str, *, dim: int = 256) -> List[float]:
    """
    Local fallback embeddings (hashing trick).
    Deterministic, fast, works without any external API key.
    """
    vec = np.zeros((dim,), dtype=np.float32)
    toks = _TOKEN_RE.findall((text or "").lower())
    if not toks:
        return vec.tolist()
    for t in toks:
        h = hash(t) % dim
        vec[h] += 1.0
    # L2 normalize
    n = float(np.linalg.norm(vec) + 1e-12)
    vec /= n
    return vec.tolist()


def embed_texts_auto(texts: List[str], *, dim: int = 256) -> List[List[float]]:
    """
    Uses OpenAI embeddings when OPENAI_API_KEY is set; otherwise uses local hash embeddings.
    """
    if os.getenv("OPENAI_API_KEY"):
        # Import here to avoid forcing OpenAI client when not used
        from llm_client import embed_texts

        return embed_texts(texts)

    return [_hash_embed(t, dim=dim) for t in texts]

