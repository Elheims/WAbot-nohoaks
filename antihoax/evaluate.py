"""Measure the matchers on real fact-checks and suggest thresholds.

    python -m antihoax.evaluate                       # all matchers, current DB
    python -m antihoax.evaluate --matchers tfidf hybrid

Four test sets, all built from the fact-checks in the database:

  exact       Each article's quoted viral text, sent as-is (what a forward
              looks like). Must find that article.
  paraphrase  eval/paraphrases.jsonl: the same claims retold in casual words.
              Must find the article.
  unknown     20% of articles are hidden from the index and their quotes sent:
              hoaxes nobody has checked yet. Must NOT get a confident verdict.
  contrast    eval/contrast.jsonl: same topic as a fact-check but a different
              (mostly true) claim, plus everyday chatter. Must NOT get a verdict.

Outcomes use the bot's own rules: >= strong -> verdict, weak..strong ->
"possible match" + review queue, < weak -> unverified.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

from antihoax.db import get_conn, init_db
from antihoax.matching import DEFAULT_MODEL, MINILM, EmbeddingIndex, HybridIndex, TfidfIndex, claim_texts

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"


def candidates(names: list[str]) -> dict:
    make = {
        "tfidf": TfidfIndex,
        "embedding": lambda: EmbeddingIndex(DEFAULT_MODEL),
        "embedding-minilm": lambda: EmbeddingIndex(MINILM),
        "hybrid": lambda: HybridIndex(0.5, DEFAULT_MODEL),
        "hybrid-minilm": lambda: HybridIndex(0.5, MINILM),
    }
    return {n: make[n] for n in names}


def load_rows() -> list[dict]:
    with get_conn() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT id, external_id, title, label, body FROM fact_checks WHERE source='turnbackhoax'")]


def read_jsonl(name: str) -> list[dict]:
    path = EVAL_DIR / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_set(index, rows, queries):
    """queries: (text, expected_row_id or None). Returns (score, top_row, expected, rank of expected)."""
    out = []
    for text, expected in queries:
        s = index.scores(text)
        order = np.argsort(-s)
        i = int(order[0])
        rank = next((k + 1 for k, j in enumerate(order[:50]) if rows[j]["id"] == expected), None)
        out.append((float(s[i]), rows[i], expected, rank))
    return out


def outcomes_positive(results, strong, weak):
    n = len(results) or 1
    c = {"verdict, right article": 0, "verdict, WRONG article": 0, "possible match, right": 0,
         "possible match, wrong": 0, "missed": 0}
    for score, top, expected, _ in results:
        right = top["id"] == expected
        if score >= strong:
            c["verdict, right article" if right else "verdict, WRONG article"] += 1
        elif score >= weak:
            c["possible match, right" if right else "possible match, wrong"] += 1
        else:
            c["missed"] += 1
    return {k: v / n for k, v in c.items()}


def outcomes_negative(results, strong, weak):
    n = len(results) or 1
    scores = [r[0] for r in results]
    return {"WRONG verdict": sum(s >= strong for s in scores) / n,
            "possible match (review)": sum(weak <= s < strong for s in scores) / n,
            "unverified (correct)": sum(s < weak for s in scores) / n}


def suggest(para, neg, max_false=0.05, para_recall=0.9):
    """strong: lowest cutoff that keeps wrong verdicts on unknown+contrast <= max_false.
    weak: highest cutoff that still sends 90% of paraphrases (with the right top
    match) at least to the review queue."""
    neg_scores = np.array([r[0] for r in neg])
    grid = np.round(np.arange(0.20, 0.96, 0.01), 2)
    strong = float(next((t for t in grid if (neg_scores >= t).mean() <= max_false), 0.95))
    right = [r[0] for r in para if r[1]["id"] == r[2]]
    weak = float(np.floor(np.percentile(right, 100 * (1 - para_recall)) * 100) / 100) if right else strong
    return strong, min(weak, strong)


def separation(para, neg):
    """Chance that a paraphrase's score beats a non-match's score (ROC AUC)."""
    p = np.array([r[0] for r in para if r[1]["id"] == r[2]])
    n = np.array([r[0] for r in neg])
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean()) if len(p) and len(n) else 0.0


def pct(x):
    return f"{x:5.0%}"


# ---------- same-claim check (NLI) on top of a matcher ----------

def top_candidates(index, rows, queries, k=2, floor=0.30):
    """Per query: top-k (score, row) at or above the lowest floor in the sweep."""
    out = []
    for text, expected in queries:
        s = index.scores(text)
        order = np.argsort(-s)[:k]
        out.append((text, expected, [(float(s[i]), rows[i]) for i in order]))
    return out


def decide(cands, checks, floor, same_min, weak, bypass, opposite_min=0.9):
    """The bot's rule with the claim check. Returns ('verdict', row) | ('review', row) | ('none', row)."""
    top_score, top = cands[0]
    for score, row in cands:
        if score >= floor and checks[row["id"]].entailment >= same_min:
            return "verdict", row
    if bypass is not None and top_score >= bypass and checks[top["id"]].contradiction < opposite_min:
        return "verdict", top  # very similar and not the opposite claim (long forwards read "neutral")
    if top_score >= weak:
        return "review", top  # including "opposite claim": that isn't proof the message is true
    return "none", top


FLOORS = (0.35, 0.40, 0.45)


def gather_checks(checker, cands):
    """(set, query index) -> {fact_check_id: ClaimCheck} for every candidate at or
    above the lowest floor in the sweep."""
    checks = {}
    for name, items in cands.items():
        for qi, (text, _, cs) in enumerate(items):
            checks[(name, qi)] = {row["id"]: checker.check(text, row) for score, row in cs if score >= min(FLOORS)}
    return checks


def claim_check_report(make, rows, visible, sets, weak):
    from antihoax.claimcheck import NliChecker
    from antihoax.classifier import CLAIM_DEFAULTS
    full, part = make(), make()
    full.fit(rows)
    part.fit(visible)
    cands = {name: top_candidates(part if name == "unknown" else full, visible if name == "unknown" else rows, q)
             for name, q in sets.items()}
    checks = gather_checks(NliChecker(), cands)
    nochk = type("C", (), {"entailment": 0.0, "contradiction": 0.0})()
    current = (CLAIM_DEFAULTS["floor"], CLAIM_DEFAULTS["same_min"], CLAIM_DEFAULTS["bypass"])

    def line(f, s, b, m):
        return (f"{f:>6.2f}{s:>7.1f}{('-' if b is None else f'{b:.2f}'):>8}{pct(m['exact auto']):>12}"
                f"{pct(m['para auto']):>11}{pct(m['para found']):>12}{pct(m['wrong verdict']):>15}"
                f"{pct(m['contrast wrong']):>20}{pct(m['extra review']):>14}")

    def run(floor, same_min, bypass, details=False):
        res = {}
        for name, items in cands.items():
            outs = []
            for qi, (text, expected, cs) in enumerate(items):
                ch = {**{row["id"]: nochk for _, row in cs}, **checks[(name, qi)]}
                kind, row = decide(cs, ch, floor, same_min, weak, bypass)
                outs.append((kind, row["id"] == expected, text, row))
            res[name] = outs
        n = lambda name: max(len(res[name]), 1)  # noqa: E731
        auto = lambda name: sum(k == "verdict" and ok for k, ok, *_ in res[name]) / n(name)  # noqa: E731
        found = lambda name: sum(k in ("verdict", "review") and ok for k, ok, *_ in res[name]) / n(name)  # noqa: E731
        neg = res["unknown"] + res["contrast"]
        m = {"exact auto": auto("exact"), "para auto": auto("paraphrase"), "para found": found("paraphrase"),
             "wrong verdict": sum(k == "verdict" for k, *_ in neg) / max(len(neg), 1),
             "extra review": sum(k == "review" for k, *_ in neg) / max(len(neg), 1),
             "contrast wrong": sum(k == "verdict" for k, *_ in res["contrast"]) / n("contrast")}
        return (m, res) if details else m

    grid = [(f, s, b) for f in FLOORS for s in (0.5, 0.7, 0.9)
            for b in (None, 0.61, 0.65, 0.70, 0.75, 0.80)]
    results = [((f, s, b), run(f, s, b)) for f, s, b in grid]
    ok = sorted((r for r in results if r[1]["wrong verdict"] <= 0.05),
                key=lambda r: (-r[1]["para auto"], -r[1]["exact auto"], r[1]["extra review"]))
    now, res = run(*current, details=True)
    print(f"=== hybrid + same-claim check (top-2 candidates, review cutoff {weak:.2f})")
    print(f"{'floor':>6}{'same≥':>7}{'bypass':>8}{'exact auto':>12}{'para auto':>11}{'para found':>12}"
          f"{'wrong verdict':>15}{'  of which contrast':>20}{'extra review':>14}")
    print(line(*current, now) + "   <- the bot's current settings")
    for (f, s, b), m in ok[:6]:
        print(line(f, s, b, m))
    for kind, _, text, row in res["contrast"]:
        if kind == "verdict":
            print(f"  contrast given a verdict: {text[:60]!r} -> {row['title'][:50]!r}")
    missed = sum(not (kind == "verdict" and ok_) for kind, ok_, *_ in res["paraphrase"])
    print(f"  paraphrases not answered automatically: {missed}")
    return ok[0] if ok else None


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # "≥" in the tables; Windows uses cp1252 when output goes to a file
    ap = argparse.ArgumentParser()
    ap.add_argument("--matchers", nargs="+", default=["tfidf", "embedding", "hybrid"],
                    help="any of: tfidf embedding embedding-minilm hybrid hybrid-minilm")
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--claim-check", action="store_true",
                    help="also evaluate the hybrid matcher + NLI same-claim check (slow: ~1 GB model, up to an hour)")
    args = ap.parse_args()

    init_db()
    rows = load_rows()
    by_ext = {r["external_id"]: r for r in rows}
    exact = [(claim_texts(r)[1], r["id"]) for r in rows if claim_texts(r)[1] != (r.get("body") or "")[:400]]
    para = [(p["text"], by_ext[p["fc"]]["id"]) for p in read_jsonl("paraphrases.jsonl") if p["fc"] in by_ext]
    contrast = [(c["text"], None) for c in read_jsonl("contrast.jsonl")]
    random.seed(7)
    hidden = set(random.sample([r["id"] for r in rows], int(len(rows) * args.holdout)))
    visible = [r for r in rows if r["id"] not in hidden]
    unknown = [(claim_texts(r)[1], None) for r in rows if r["id"] in hidden and claim_texts(r)[1] != (r.get("body") or "")[:400]]
    print(f"{len(rows)} fact-checks | exact {len(exact)} | paraphrase {len(para)} | "
          f"unknown {len(unknown)} | contrast {len(contrast)}\n")

    summary = []
    for name, make in candidates(args.matchers).items():
        full, part = make(), make()
        full.fit(rows)
        part.fit(visible)
        res = {"exact": run_set(full, rows, exact), "paraphrase": run_set(full, rows, para),
               "unknown": run_set(part, visible, unknown), "contrast": run_set(full, rows, contrast)}
        neg = res["unknown"] + res["contrast"]
        strong, weak = suggest(res["paraphrase"], neg)
        ranks = [r[3] for r in res["paraphrase"]]
        top1 = sum(r == 1 for r in ranks) / max(len(ranks), 1)
        top3 = sum(r is not None and r <= 3 for r in ranks) / max(len(ranks), 1)
        auc = separation(res["paraphrase"], neg)
        print(f"=== {name}   suggested thresholds: strong {strong:.2f}, weak {weak:.2f}")
        print(f"  ranking    paraphrase right article #1 {pct(top1)}, in top 3 {pct(top3)};  "
              f"separation (paraphrase vs non-match) {auc:.2f}")
        for set_name in ("exact", "paraphrase"):
            o = outcomes_positive(res[set_name], strong, weak)
            print(f"  {set_name:<10} " + "  ".join(f"{k} {pct(v)}" for k, v in o.items()))
        for set_name in ("unknown", "contrast"):
            o = outcomes_negative(res[set_name], strong, weak)
            print(f"  {set_name:<10} " + "  ".join(f"{k} {pct(v)}" for k, v in o.items()))
        for (s, top, _, _), (text, _) in sorted(zip(res["contrast"], contrast), key=lambda x: -x[0][0])[:2]:
            print(f"  highest contrast {s:.2f}: {text[:55]!r} -> {top['title'][:50]!r}")
        for (s, top, _, _), (text, _) in sorted(zip(res["paraphrase"], para), key=lambda x: x[0][0])[:2]:
            print(f"  lowest paraphrase {s:.2f}: {text[:55]!r} -> {top['title'][:50]!r}")
        print()
        p = outcomes_positive(res["paraphrase"], strong, weak)
        u = outcomes_negative(neg, strong, weak)
        summary.append((name, strong, weak, top1, auc, p["verdict, right article"],
                        p["verdict, right article"] + p["possible match, right"],
                        u["WRONG verdict"], u["possible match (review)"]))

    print("Summary (at each matcher's suggested thresholds)")
    print(f"{'matcher':<16}{'strong':>7}{'weak':>6}{'#1 right':>10}{'separ.':>8}{'para auto':>11}"
          f"{'para found':>12}{'wrong verdict':>15}{'extra review':>14}")
    for name, st, wk, t1, auc, pa, pf, wv, rv in summary:
        print(f"{name:<16}{st:>7.2f}{wk:>6.2f}{pct(t1):>10}{auc:>8.2f}{pct(pa):>11}{pct(pf):>12}{pct(wv):>15}{pct(rv):>14}")
    print("\n#1 right = paraphrase ranks the right fact-check first; separ. = how well scores separate "
          "paraphrases from non-matches (1.0 perfect, 0.5 coin flip);\npara auto = bot answers a paraphrase "
          "correctly on its own; para found = auto + right suggestion in review;\nwrong verdict / extra review = "
          "share of unknown + contrast messages given a verdict / sent to review.")

    if args.claim_check:
        print()
        from antihoax.classifier import THRESHOLDS
        claim_check_report(candidates(["hybrid"])["hybrid"], rows, visible,
                           {"exact": exact, "paraphrase": para, "unknown": unknown, "contrast": contrast},
                           weak=THRESHOLDS["hybrid"][1])


if __name__ == "__main__":
    main()
