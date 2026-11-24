"""Decision rules with the same-claim check, using a fake checker (no model)."""
import dataclasses

import pytest

from antihoax import classifier, config, replies
from antihoax.claimcheck import ClaimCheck

HOAX = "Minum air garam hangat menyembuhkan demam berdarah dalam sehari"


class FakeChecker:
    """Returns a fixed (same, opposite) per fact-check title keyword."""

    def __init__(self, results):
        self.results = results
        self.calls = []

    def check(self, message, fc):
        self.calls.append(fc["title"])
        for key, (same, opposite) in self.results.items():
            if key in fc["title"]:
                return ClaimCheck(same, opposite, 1 - same - opposite)
        return ClaimCheck(0.0, 0.0, 1.0)


@pytest.fixture
def claim_on(monkeypatch, seeded):
    monkeypatch.setattr(config, "settings", dataclasses.replace(
        config.settings, claim_check=True, claim_floor=0.30, claim_same_min=0.7, claim_bypass=0.95))

    def use(results):
        fake = FakeChecker(results)
        monkeypatch.setattr(classifier, "checker", fake)
        return fake
    return use


def test_confirmed_same_claim_gets_verdict_and_confident_wording(claim_on):
    claim_on({"Air Garam": (0.98, 0.0)})
    v = classifier.classify(HOAX)
    assert v.label == "HOAKS" and v.claim_confirmed
    assert "memuat klaim" in replies.verdict_reply(v)


def test_same_topic_different_claim_gets_no_verdict(claim_on):
    claim_on({"Air Garam": (0.05, 0.3)})
    v = classifier.classify(HOAX)
    assert v.label == "BELUM_TERVERIFIKASI"
    assert v.needs_review  # similar but unconfirmed: a human decides


def test_opposite_claim_gets_no_verdict_but_is_still_reviewed(claim_on):
    # "Says the opposite" isn't proof the message is true ("resmi jadi" vs "digadang jadi")
    claim_on({"Air Garam": (0.0, 0.99)})
    v = classifier.classify(HOAX)
    assert v.label == "BELUM_TERVERIFIKASI" and v.needs_review
    assert "topik yang sama" in replies.verdict_reply(v)


def test_opposite_claim_blocks_the_high_similarity_shortcut(claim_on, monkeypatch):
    monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, claim_bypass=0.30))
    claim_on({"Air Garam": (0.0, 0.99)})
    assert classifier.classify(HOAX).label == "BELUM_TERVERIFIKASI"
    claim_on({"Air Garam": (0.1, 0.2)})  # neutral, as long forwards often read
    assert classifier.classify(HOAX).label == "HOAKS"


def test_second_candidate_can_confirm(claim_on):
    fake = claim_on({"Kuota": (0.95, 0.0)})
    v = classifier.classify("Bantuan kuota internet gratis 100GB dari pemerintah, daftar lewat tautan ini")
    assert v.fact_check["title"].startswith("Tautan Pendaftaran Bantuan Kuota")
    assert len(fake.calls) >= 1


def test_low_similarity_skips_the_check(claim_on):
    fake = claim_on({})
    classifier.classify("Selamat ulang tahun bu, semoga sehat selalu dan panjang umur")
    assert fake.calls == []
