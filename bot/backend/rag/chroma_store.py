import os
from typing import List, Dict, Any, Optional

import chromadb


def get_chroma_client() -> chromadb.ClientAPI:
    """
    Persistent Chroma client (stores vectors on disk).
    """
    chroma_path = os.getenv("CHROMA_PATH", "./data/chroma")
    return chromadb.PersistentClient(path=chroma_path)


def get_collection(name: str):
    client = get_chroma_client()
    # Create if not exists
    return client.get_or_create_collection(name=name)


def upsert_text_chunks(
    *,
    collection_name: str,
    ids: List[str],
    documents: List[str],
    embeddings: List[List[float]],
    metadatas: Optional[List[Dict[str, Any]]] = None,
) -> None:
    if len(ids) != len(documents) or len(ids) != len(embeddings):
        raise ValueError("ids/documents/embeddings length mismatch")

    col = get_collection(collection_name)
    col.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )


def query_similar(
    *,
    collection_name: str,
    query_embedding: List[float],
    top_k: int = 4,
) -> Dict[str, Any]:
    col = get_collection(collection_name)
    results = col.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    return results

