"""Incident memory (RAG): store resolved incidents, retrieve similar ones before diagnosing.

Uses Chroma (local, no server). Embeddings are computed by us (OpenAI, or an offline
hash embedding in mock mode), so Chroma never downloads a model.
Falls back to a small JSON + numpy store if chromadb isn't installed.
"""
import json

import numpy as np

from . import config
from .llm import embed
from .masking import Masker

COLLECTION = "incidents_mock" if config.MOCK_LLM else "incidents_openai"


class IncidentMemory:
    def __init__(self):
        self._fallback_path = config.MEMORY_DIR / f"{COLLECTION}.json"
        try:
            import chromadb

            client = chromadb.PersistentClient(path=str(config.MEMORY_DIR / "chroma"))
            self._col = client.get_or_create_collection(
                COLLECTION, embedding_function=None, metadata={"hnsw:space": "cosine"}
            )
            self.backend = "chroma"
        except Exception:
            self._col = None
            self.backend = "json"

    # ---- write ----------------------------------------------------------
    def remember(self, incident_id: int, signature: str, fix: dict, outcome: str):
        try:
            vec = embed([signature])[0]
        except Exception:
            return  # memory is a nice-to-have; never break healing because of it
        meta = {"incident_id": incident_id, "signature": signature,
                "fix_json": json.dumps(fix), "outcome": outcome}
        if self._col is not None:
            self._col.upsert(ids=[str(incident_id)], embeddings=[vec], documents=[signature], metadatas=[meta])
        else:
            items = self._load()
            items = [i for i in items if i["incident_id"] != incident_id]
            items.append({**meta, "vec": vec})
            self._fallback_path.write_text(json.dumps(items))

    # ---- read -----------------------------------------------------------
    def similar(self, signature: str, k: int = 3, masker: Masker | None = None) -> list[dict]:
        if self.count() == 0:
            return []
        try:
            vec = embed([signature], masker)[0]
        except Exception:  # embeddings API down: diagnose without memory instead of failing
            return []
        if self._col is not None:
            res = self._col.query(query_embeddings=[vec], n_results=min(k, self.count()))
            rows = [(m, 1 - d) for m, d in zip(res["metadatas"][0], res["distances"][0])]
        else:
            items = self._load()
            q = np.array(vec)
            rows = sorted(((i, float(np.dot(q, i["vec"]))) for i in items), key=lambda r: -r[1])[:k]
        return [{
            "id": m["incident_id"], "signature": m["signature"], "outcome": m["outcome"],
            "fix": json.loads(m["fix_json"]), "similarity": round(sim, 3),
        } for m, sim in rows if sim > 0.5]

    def count(self) -> int:
        if self._col is not None:
            return self._col.count()
        return len(self._load())

    def clear(self):
        if self._col is not None:
            ids = self._col.get()["ids"]
            if ids:
                self._col.delete(ids=ids)
        elif self._fallback_path.exists():
            self._fallback_path.unlink()

    def _load(self) -> list:
        if self._fallback_path.exists():
            return json.loads(self._fallback_path.read_text())
        return []


_memory = None


def get_memory() -> IncidentMemory:
    global _memory
    if _memory is None:
        _memory = IncidentMemory()
    return _memory
