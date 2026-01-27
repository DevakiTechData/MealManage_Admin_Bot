import json
import os
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple

import numpy as np


@dataclass
class VectorRecord:
    id: str
    text: str
    embedding: List[float]
    metadata: Dict[str, Any]


class LocalVectorStore:
    """
    Simple persistent vector store backed by JSONL file.
    Each line is one record: {id, text, embedding, metadata}
    """

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(self.path), exist_ok=True)

    def upsert_many(self, records: List[VectorRecord]) -> int:
        # Load existing into dict (id -> record)
        existing = {r.id: r for r in self.load_all()}

        for r in records:
            existing[r.id] = r

        # Rewrite file
        with open(self.path, "w", encoding="utf-8") as f:
            for r in existing.values():
                f.write(
                    json.dumps(
                        {
                            "id": r.id,
                            "text": r.text,
                            "embedding": r.embedding,
                            "metadata": r.metadata,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        return len(records)

    def load_all(self) -> List[VectorRecord]:
        if not os.path.exists(self.path):
            return []
        records: List[VectorRecord] = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                records.append(
                    VectorRecord(
                        id=obj["id"],
                        text=obj["text"],
                        embedding=obj["embedding"],
                        metadata=obj.get("metadata", {}),
                    )
                )
        return records

    @staticmethod
    def _cosine_sim_matrix(query_vec: np.ndarray, mat: np.ndarray) -> np.ndarray:
        # cosine similarity: (q·v)/(|q||v|)
        qn = np.linalg.norm(query_vec) + 1e-12
        vn = np.linalg.norm(mat, axis=1) + 1e-12
        return (mat @ query_vec) / (vn * qn)

    def search(self, query_embedding: List[float], top_k: int = 4) -> List[Dict[str, Any]]:
        records = self.load_all()
        if not records:
            return []

        mat = np.array([r.embedding for r in records], dtype=np.float32)
        q = np.array(query_embedding, dtype=np.float32)

        sims = self._cosine_sim_matrix(q, mat)
        idxs = np.argsort(-sims)[:top_k]

        results = []
        for i in idxs:
            r = records[int(i)]
            results.append(
                {
                    "id": r.id,
                    "text": r.text,
                    "metadata": r.metadata,
                    "score": float(sims[int(i)]),
                }
            )
        return results

