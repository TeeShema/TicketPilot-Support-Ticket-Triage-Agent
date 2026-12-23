import hashlib
import json
import math
import os
from pathlib import Path

from google import genai
from google.genai import types

POLICIES_DIR = Path("policies")
CACHE_PATH = Path("policy_cache.json")
EMBED_MODEL = "gemini-embedding-001"

_client = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    return _client


def chunk_text(text: str, max_words: int = 250, overlap_words: int = 40) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, max_words - overlap_words)
    for i in range(0, len(words), step):
        part = " ".join(words[i : i + max_words]).strip()
        if part:
            chunks.append(part)
        if i + max_words >= len(words):
            break
    return chunks


def _chunk_hash(source: str, idx: int, text: str) -> str:
    return hashlib.sha256(f"{source}|{idx}|{text}".encode("utf-8")).hexdigest()


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def _load_cache() -> dict:
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    return {}


def _save_cache(cache: dict) -> None:
    CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def build_policy_index() -> list[dict]:
    cache = _load_cache()
    changed = False
    records = []

    for path in sorted(POLICIES_DIR.glob("*.txt")):
        raw = path.read_text(encoding="utf-8")
        for idx, chunk in enumerate(chunk_text(raw)):
            chunk_id = f"{path.stem}#c{idx}"
            digest = _chunk_hash(path.name, idx, chunk)

            if digest not in cache:
                resp = _get_client().models.embed_content(
                    model=EMBED_MODEL,
                    contents=chunk,
                    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
                )
                cache[digest] = {
                    "chunk_id": chunk_id,
                    "source": path.name,
                    "text": chunk,
                    "embedding": resp.embeddings[0].values,
                }
                changed = True

            entry = cache[digest]
            records.append(
                {
                    "chunk_id": entry["chunk_id"],
                    "source": entry["source"],
                    "text": entry["text"],
                    "embedding": entry["embedding"],
                }
            )

    if changed:
        _save_cache(cache)
    return records


def search_policy_docs(query: str, top_k: int = 3) -> dict:
    """Search internal company policy documents for refund, shipping, warranty, or escalation rules.

    Args:
        query: Search query describing the policy question or rule.
        top_k: Number of top matching policy chunks to return (default 3).

    Returns:
        Dictionary containing ranked policy chunks with chunk_id, source, score, and text.
    """
    records = build_policy_index()
    if not records:
        return {"query": query, "results": [], "note": "No policy documents found."}

    q_resp = _get_client().models.embed_content(
        model=EMBED_MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    query_vec = q_resp.embeddings[0].values

    scored = [
        {
            "chunk_id": r["chunk_id"],
            "source": r["source"],
            "score": round(_cosine_similarity(query_vec, r["embedding"]), 4),
            "text": r["text"],
        }
        for r in records
    ]
    scored.sort(key=lambda item: item["score"], reverse=True)
    return {"query": query, "top_k": top_k, "results": scored[:top_k]}