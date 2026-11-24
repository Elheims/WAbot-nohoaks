"""Classification layers.

  A. Known-claim matching  - find the closest stored fact-check (matching.py:
                             TF-IDF, embeddings, or a hybrid of both).
  B. Evidence verification - not in the prototype (LLM + web search goes here).
  C. Hoax-style risk score - keyword/format heuristics. A signal for the review
                             queue, never a verdict on its own. Replace with a
                             fine-tuned IndoBERT when there is labelled data.

Rule: no source, no verdict. Without a matching fact-check the answer is
BELUM_TERVERIFIKASI, however hoax-like the message looks.
"""
import re
import threading
from dataclasses import dataclass, field

import numpy as np

from antihoax import config
from antihoax.claimcheck import ClaimCheck, NliChecker
from antihoax.db import get_conn
from antihoax.log import log
from antihoax.matching import build_index, normalize

# (strong, weak) per matcher, from `python -m antihoax.evaluate` on 300 TurnBackHoax
# fact-checks: strong keeps wrong verdicts on unchecked and same-topic messages
# near 5%; weak still sends ~90% of paraphrased known hoaxes to review.
THRESHOLDS = {
    "tfidf": (0.45, 0.30),
    "embedding": (0.85, 0.69),
    "hybrid": (0.61, 0.49),
}


def thresholds() -> tuple[float, float]:
    """Active (strong, weak) cutoffs: MATCH_STRONG/MATCH_WEAK if set, else the tuned defaults."""
    s = config.settings
    strong, weak = THRESHOLDS[s.matcher]
    return (s.match_strong if s.match_strong is not None else strong,
            s.match_weak if s.match_weak is not None else weak)

GREETINGS = {
    "p", "halo", "hai", "hi", "hello", "tes", "test", "ping", "pagi", "siang", "sore", "malam",
    "assalamualaikum", "terima kasih", "makasih", "thanks", "ok", "oke", "sip",
}
HELP_COMMANDS = {"bantuan", "help", "menu", "info", "start", "mulai", "/start", "/help"}
FEEDBACK_UP = {"👍", "benar", "membantu", "mantap"}
FEEDBACK_DOWN = {"👎", "keliru", "salah deteksi"}

_RISK_RULES: list[tuple[re.Pattern, float, str]] = [
    (re.compile(r"\b(sebarkan|viralkan|bagikan|share|teruskan|forward)\b", re.I), 0.25,
     "ajakan menyebarkan"),
    (re.compile(r"\b(segera|darurat|awas|waspada|hati-hati|penting|urgent)\b", re.I), 0.10,
     "nada mendesak"),
    (re.compile(r"\b(rahasia|dirahasiakan|ditutupi|tidak diberitakan|media diam)\b", re.I), 0.15,
     "klaim informasi disembunyikan"),
    (re.compile(r"\b(sembuh|menyembuhkan|obat|kanker|vaksin)\b", re.I), 0.10,
     "klaim kesehatan"),
    (re.compile(r"\b(bantuan|hadiah|gratis|transfer|klik|daftar sekarang|link)\b", re.I), 0.10,
     "pola penipuan berhadiah"),
]


def message_kind(text: str | None) -> str:
    """'empty' | 'help' | 'greeting' | 'feedback_up' | 'feedback_down' | 'claim'"""
    if not text or not text.strip():
        return "empty"
    raw = text.strip().lower()
    if raw in FEEDBACK_UP:
        return "feedback_up"
    if raw in FEEDBACK_DOWN:
        return "feedback_down"
    norm = normalize(text)
    if norm in HELP_COMMANDS or raw in HELP_COMMANDS:
        return "help"
    if norm in GREETINGS or len(norm.split()) < 3:
        return "greeting"
    return "claim"


def risk_score(text: str, forwarded: bool = False,
               frequently_forwarded: bool = False) -> tuple[float, list[str]]:
    score, reasons = 0.0, []
    for pattern, weight, reason in _RISK_RULES:
        if pattern.search(text):
            score += weight
            reasons.append(reason)
    letters = [c for c in text if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.3:
        score += 0.15
        reasons.append("banyak huruf kapital")
    if text.count("!") >= 3:
        score += 0.10
        reasons.append("banyak tanda seru")
    if frequently_forwarded:
        score += 0.20
        reasons.append("diteruskan berkali-kali")
    elif forwarded:
        score += 0.05
        reasons.append("pesan terusan")
    # Round so float sums like 0.25 + 0.1 + 0.05 compare cleanly against thresholds
    return round(min(score, 1.0), 2), reasons


class Matcher:
    """In-memory TF-IDF index over fact_checks; rebuilt when the table changes."""

    def __init__(self, embed=None):
        self._lock = threading.Lock()
        self._version: tuple | None = None
        self._rows: list[dict] = []
        self._index = None
        self._embed = embed  # injectable for tests; None = the real model

    def _current_version(self) -> tuple:
        with get_conn() as conn:
            return (config.settings.matcher,
                    *conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM fact_checks").fetchone())

    def _rebuild(self) -> None:
        with get_conn() as conn:
            self._rows = [dict(r) for r in conn.execute(
                "SELECT id, title, label, source_label, url, body FROM fact_checks")]
        self._index = None
        if self._rows:
            index = build_index(config.settings.matcher, embed=self._embed)
            index.fit(self._rows)  # embeds only fact-checks without stored vectors
            index.scores("pemanasan")  # loads the model now, not on the first user's message
            self._index = index
        log("matcher.rebuilt", matcher=config.settings.matcher, fact_checks=len(self._rows))

    def refresh(self) -> None:
        """Bring the index up to date now (e.g. after an ingest) instead of on the next message."""
        with self._lock:
            version = self._current_version()
            if version != self._version:
                self._rebuild()
                self._version = version

    def top(self, text: str, k: int = 2) -> list[tuple[dict, float]]:
        """The k most similar fact-checks, best first."""
        self.refresh()
        with self._lock:
            if self._index is None:
                return []
            sims = self._index.scores(text)
            return [(self._rows[i], float(sims[i])) for i in np.argsort(-sims)[:k]]


@dataclass
class Verdict:
    label: str  # HOAKS | MENYESATKAN | PENIPUAN | BENAR | TERKAIT | BELUM_TERVERIFIKASI
    confidence: float
    fact_check: dict | None = None
    match_score: float = 0.0
    risk: float = 0.0
    risk_reasons: list[str] = field(default_factory=list)
    possible_match: dict | None = None
    needs_review: bool = False
    # Closest fact-check at any score; shown to reviewers for comparison
    candidate: dict | None = None
    # Same-claim check against `fact_check` (or `candidate` when there is no verdict)
    claim: ClaimCheck | None = None
    # True when the verdict rests on a confirmed same claim, not on similarity alone
    claim_confirmed: bool = False


matcher = Matcher()
checker = None  # NliChecker, created on first use; tests swap in a fake


def get_checker():
    global checker
    if checker is None:
        checker = NliChecker()
    return checker


# Same-claim settings from `python -m antihoax.evaluate --claim-check` (hybrid matcher,
# 1,000 fact-checks): check the top-2 matches scoring at least `floor`; a "same"
# probability of `same_min` confirms the claim; at `bypass` similarity a match
# counts unless the check says the message states the opposite. Measured: 96% of
# exact forwards and 82% of paraphrases answered; 0% of same-topic true statements
# called hoaxes; 5% of hidden hoaxes given a verdict, most of them the same claim
# from a sibling article (~1-2% truly wrong on inspection). 0.7 was enough on 300
# fact-checks but let through confident mistakes on long news-like forwards
# ("Bandara Dubai lumpuh" -> "Jet tempur AS serang Iran", 0.98).
CLAIM_DEFAULTS = {"floor": 0.45, "same_min": 0.9, "bypass": 0.61}
OPPOSITE_MIN = 0.9  # message clearly states the opposite of the fact-checked claim


def claim_settings() -> tuple[float, float, float | None]:
    s = config.settings
    pick = lambda value, key: value if value is not None else CLAIM_DEFAULTS[key]  # noqa: E731
    return pick(s.claim_floor, "floor"), pick(s.claim_same_min, "same_min"), pick(s.claim_bypass, "bypass")


def classify(text: str, forwarded: bool = False, frequently_forwarded: bool = False) -> Verdict:
    strong, weak = thresholds()
    risk, reasons = risk_score(text, forwarded, frequently_forwarded)
    cands = matcher.top(text, 2)
    if not cands:
        return Verdict(label="BELUM_TERVERIFIKASI", confidence=0.0, risk=risk, risk_reasons=reasons,
                       needs_review=risk >= 0.4)
    top, score = cands[0]
    base = dict(risk=risk, risk_reasons=reasons, candidate=top)

    def verdict(fc, fc_score, claim=None, confirmed=False):
        return Verdict(label=fc["label"], confidence=fc_score, fact_check=fc, match_score=fc_score,
                       claim=claim, claim_confirmed=confirmed, needs_review=fc["label"] == "TERKAIT",
                       **{**base, "candidate": fc})

    if not config.settings.claim_check:
        if score >= strong:
            return verdict(top, score)
        if score >= weak:
            return Verdict(label="BELUM_TERVERIFIKASI", confidence=score, match_score=score,
                           possible_match=top, needs_review=True, **base)
        return Verdict(label="BELUM_TERVERIFIKASI", confidence=0.0, match_score=score,
                       needs_review=risk >= 0.4, **base)

    floor, same_min, bypass = claim_settings()
    checks = {}
    for fc, fc_score in cands:
        if fc_score < floor:
            break
        checks[fc["id"]] = get_checker().check(text, fc)
        if checks[fc["id"]].entailment >= same_min:
            return verdict(fc, fc_score, checks[fc["id"]], confirmed=True)
    top_claim = checks.get(top["id"])
    opposite = top_claim is not None and top_claim.contradiction >= OPPOSITE_MIN
    if bypass is not None and score >= bypass and not opposite:
        # Very similar and not the opposite claim. Long forwards often read as
        # "neutral" against a short headline-style title, so they pass here.
        return verdict(top, score, top_claim)
    if opposite:
        # States the opposite of the fact-checked claim. Often a true statement
        # ("MK tetap 40 tahun" vs the "jadi 33" hoax), but not always: "Purbaya resmi
        # jadi Ketua KPK" contradicts "Purbaya digadang jadi Ketua KPK" and is still
        # a hoax. So: never a verdict, the fact-check shown as related reading, and
        # a human looks at it when it's close.
        return Verdict(label="BELUM_TERVERIFIKASI", confidence=0.0, match_score=score, possible_match=top,
                       claim=top_claim, needs_review=score >= weak, **base)
    if score >= weak:
        return Verdict(label="BELUM_TERVERIFIKASI", confidence=score, match_score=score, possible_match=top,
                       claim=top_claim, needs_review=True, **base)
    return Verdict(label="BELUM_TERVERIFIKASI", confidence=0.0, match_score=score, claim=top_claim,
                   needs_review=risk >= 0.4, **base)
