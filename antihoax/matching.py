"""Similarity indexes over fact-checks: "how close is this message to each one?"

  tfidf      Character 3-5-gram TF-IDF. Fast, no model. Strong on forwarded
             text that reuses the viral wording, weak on paraphrases.
  embedding  Multilingual sentence embeddings (meaning, not spelling), run
             locally with fastembed/ONNX. Each fact-check gets two vectors,
             its title (the clean claim) and its quoted viral text, and a
             message scores against the closer of the two. Vectors are
             stored in `fact_check_vectors`, so each fact-check is embedded once.
  hybrid     Weighted mix of both scores, per fact-check.

Every index answers `scores(text) -> array of similarity per fitted row`.
Scales differ per index, so each has its own thresholds (classifier.THRESHOLDS),
tuned with `python -m antihoax.evaluate`.
"""
import re
import threading
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from antihoax.db import get_conn

# mpnet (1 GB) beat MiniLM (220 MB) clearly in `antihoax.evaluate`: as part of the
# hybrid it separated paraphrases from non-matches 0.93 vs 0.85.
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
MINILM = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_DIR = Path("data/models")
QUOTE_RE = re.compile(r"[“\"]([^”\"]{30,600})[”\"]")


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def claim_texts(row: dict) -> tuple[str, str]:
    """(title, viral text). The viral text is the quote in the Narasi when
    there is one, which is what people actually forward."""
    body = row.get("body") or ""
    m = QUOTE_RE.search(body)
    return row["title"], (m.group(1) if m else body[:400]) or row["title"]


class TfidfIndex:
    name = "tfidf"

    def fit(self, rows: list[dict]) -> None:
        docs = [normalize(f"{r['title']} {r['title']} {(r.get('body') or '')[:800]}") for r in rows]
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(docs)

    def scores(self, text: str) -> np.ndarray:
        return cosine_similarity(self.vectorizer.transform([normalize(text)]), self.matrix)[0]


class Embedder:
    """Lazy-loaded fastembed model (downloaded to data/models on first use)."""

    _lock = threading.Lock()
    _models: dict[str, object] = {}

    def __init__(self, model: str = DEFAULT_MODEL):
        self.model = model

    def __call__(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            if self.model not in self._models:
                from fastembed import TextEmbedding  # heavy import, only when used
                MODEL_DIR.mkdir(parents=True, exist_ok=True)
                self._models[self.model] = TextEmbedding(model_name=self.model, cache_dir=str(MODEL_DIR))
            model = self._models[self.model]
        vecs = np.array(list(model.embed(texts, batch_size=32)), dtype=np.float32)
        return vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)


def load_vectors(rows: list[dict], model: str, embed) -> tuple[np.ndarray, np.ndarray]:
    """Title and claim vectors for `rows`, computing and storing any missing ones."""
    with get_conn() as conn:
        stored = {(r["fact_check_id"], r["kind"]): r["vec"] for r in conn.execute(
            "SELECT fact_check_id, kind, vec FROM fact_check_vectors WHERE model=?", (model,))}
    todo = [(r["id"], kind, text) for r in rows
            for kind, text in zip(("title", "claim"), claim_texts(r)) if (r["id"], kind) not in stored]
    for start in range(0, len(todo), 64):
        batch = todo[start:start + 64]
        vecs = embed([t for _, _, t in batch])
        with get_conn() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO fact_check_vectors (fact_check_id, model, kind, vec) VALUES (?, ?, ?, ?)",
                [(fid, model, kind, v.astype(np.float32).tobytes()) for (fid, kind, _), v in zip(batch, vecs)])
        stored.update({(fid, kind): v.astype(np.float32).tobytes() for (fid, kind, _), v in zip(batch, vecs)})
    as_matrix = lambda kind: np.vstack([np.frombuffer(stored[(r["id"], kind)], dtype=np.float32) for r in rows])  # noqa: E731
    return as_matrix("title"), as_matrix("claim")


class EmbeddingIndex:
    name = "embedding"

    def __init__(self, model: str = DEFAULT_MODEL, embed=None):
        self.model = model
        self.embed = embed or Embedder(model)

    def fit(self, rows: list[dict]) -> None:
        self.titles, self.claims = load_vectors(rows, self.model, self.embed)

    def scores(self, text: str) -> np.ndarray:
        q = self.embed([re.sub(r"https?://\S+", " ", text).strip() or text])[0]
        return np.clip(np.maximum(self.titles @ q, self.claims @ q), 0.0, 1.0)


class HybridIndex:
    name = "hybrid"

    def __init__(self, weight: float = 0.5, model: str = DEFAULT_MODEL, embed=None):
        self.weight = weight  # share of the embedding score
        self.tfidf = TfidfIndex()
        self.embedding = EmbeddingIndex(model, embed)

    def fit(self, rows: list[dict]) -> None:
        self.tfidf.fit(rows)
        self.embedding.fit(rows)

    def scores(self, text: str) -> np.ndarray:
        return (1 - self.weight) * self.tfidf.scores(text) + self.weight * self.embedding.scores(text)


def build_index(kind: str, embed=None):
    if kind == "tfidf":
        return TfidfIndex()
    if kind == "embedding":
        return EmbeddingIndex(embed=embed)
    if kind == "hybrid":
        return HybridIndex(embed=embed)
    raise ValueError(f"unknown matcher {kind!r} (use tfidf, embedding or hybrid)")
