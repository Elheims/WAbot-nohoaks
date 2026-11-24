"""Embedding/hybrid plumbing with a fake embedder (no model download)."""
import dataclasses
import hashlib

import numpy as np

from antihoax import classifier, config
from antihoax.db import get_conn
from antihoax.matching import EmbeddingIndex, HybridIndex, claim_texts, normalize


class FakeEmbedder:
    """Bag-of-words hashed into 64 dims: texts sharing words point the same way."""

    def __init__(self):
        self.calls = 0

    def __call__(self, texts):
        self.calls += len(texts)
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in normalize(t).split():
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def _rows():
    with get_conn() as conn:
        return [dict(r) for r in conn.execute("SELECT id, title, label, body FROM fact_checks")]


def test_claim_texts_prefers_the_quoted_viral_text():
    row = {"title": "Judul", "body": 'Beredar pesan berisi narasi:\n“Semua bank tutup besok karena libur nasional mendadak”\nFaktanya...'}
    assert claim_texts(row) == ("Judul", "Semua bank tutup besok karena libur nasional mendadak")


def test_vectors_are_stored_and_reused(seeded):
    fake = FakeEmbedder()
    EmbeddingIndex(model="fake", embed=fake).fit(_rows())
    first = fake.calls
    assert first == 2 * len(_rows())  # title + claim per fact-check
    EmbeddingIndex(model="fake", embed=fake).fit(_rows())
    assert fake.calls == first  # nothing re-embedded
    with get_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM fact_check_vectors WHERE model='fake'").fetchone()[0] == first


def test_hybrid_finds_the_right_fact_check(seeded):
    rows = _rows()
    index = HybridIndex(model="fake", embed=FakeEmbedder())
    index.fit(rows)
    scores = index.scores("kuota internet gratis 100GB dari pemerintah, daftar lewat tautan")
    assert rows[int(np.argmax(scores))]["label"] == "PENIPUAN"


def test_classifier_uses_configured_matcher_and_thresholds(seeded, monkeypatch):
    monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, matcher="hybrid"))
    monkeypatch.setattr(classifier, "matcher", classifier.Matcher(embed=FakeEmbedder()))
    assert classifier.thresholds() == classifier.THRESHOLDS["hybrid"]
    v = classifier.classify("Minum air garam hangat menyembuhkan demam berdarah dalam sehari")
    assert v.label == "HOAKS"
    monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, match_strong=0.99))
    assert classifier.thresholds()[0] == 0.99
