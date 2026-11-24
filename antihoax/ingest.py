"""Fact-check ingestion.

Pulls the TurnBackHoax.id (MAFINDO) RSS feed into `fact_checks`. The feed only
lists the latest ~10 articles, so the database grows by ingesting regularly
(the worker does this every INGEST_INTERVAL_MIN). Add more sources by writing
another `fetch_*` function that returns the same dicts.

Run once by hand:  python -m antihoax.ingest
"""
import html
import re
import time
import xml.etree.ElementTree as ET
from html.parser import HTMLParser

import httpx

from antihoax.db import get_conn, init_db
from antihoax.log import log

TURNBACKHOAX_FEED = "https://turnbackhoax.id/feed/"

# Source label in "[SALAH] Judul..." -> our label
LABEL_MAP = {
    "SALAH": "HOAKS",
    "HOAKS": "HOAKS",
    "HOAX": "HOAKS",
    "DISINFORMASI": "HOAKS",
    "FITNAH": "HOAKS",
    "MISINFORMASI": "MENYESATKAN",
    "MENYESATKAN": "MENYESATKAN",
    "KONTEN MENYESATKAN": "MENYESATKAN",
    "PARODI": "MENYESATKAN",          # satire passed around as if it were real
    "SATIR": "MENYESATKAN",
    "BELUM TERBUKTI": "MENYESATKAN",  # unproven (mostly health/cure claims)
    "PENIPUAN": "PENIPUAN",
    "BENAR": "BENAR",
    "FAKTA": "BENAR",
}
# "[SALAH] Judul". Some titles on the site drop the opening bracket ("PENIPUAN] ...").
TITLE_LABEL_RE = re.compile(r"^\s*\[?([A-Z][A-Z ]*[A-Z])\]\s*(.*)$")


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data):
        self.parts.append(data)

    def handle_starttag(self, tag, attrs):
        if tag in ("p", "br", "li", "div"):
            self.parts.append("\n")


def html_to_text(raw: str) -> str:
    parser = _TextExtractor()
    parser.feed(html.unescape(raw or ""))
    text = "".join(parser.parts).replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def split_label(title: str) -> tuple[str | None, str]:
    m = TITLE_LABEL_RE.match(title)
    if not m:
        return None, title.strip()
    return m.group(1).strip().upper(), m.group(2).strip()


def parse_turnbackhoax_rss(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    content_ns = "{http://purl.org/rss/1.0/modules/content/}encoded"
    items = []
    for item in root.iter("item"):
        source_label, title = split_label(item.findtext("title", ""))
        raw_body = item.findtext(content_ns) or item.findtext("description", "")
        items.append({
            "source": "turnbackhoax",
            "external_id": item.findtext("guid") or item.findtext("link"),
            "title": title,
            "source_label": source_label,
            "label": LABEL_MAP.get(source_label or "", "TERKAIT"),
            "url": item.findtext("link"),
            "body": html_to_text(raw_body)[:4000],
            "published_at": item.findtext("pubDate"),
        })
    return items


def fetch_turnbackhoax() -> list[dict]:
    resp = httpx.get(TURNBACKHOAX_FEED, timeout=20, follow_redirects=True,
                     headers={"User-Agent": "antihoax-bot-prototype/0.1"})
    resp.raise_for_status()
    return parse_turnbackhoax_rss(resp.text)


def store(items: list[dict]) -> int:
    inserted = 0
    now = time.time()
    with get_conn() as conn:
        for it in items:
            cur = conn.execute(
                "INSERT OR IGNORE INTO fact_checks (source, external_id, title, label, source_label,"
                " url, body, published_at, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (it["source"], it["external_id"], it["title"], it["label"], it["source_label"],
                 it["url"], it["body"], it["published_at"], now),
            )
            inserted += cur.rowcount
    return inserted


# --- cekfakta.com --------------------------------------------------------------
# The collaborative fact-check hub (MAFINDO, AJI, AMSI) also carries checks from
# partner newsrooms (Liputan6, tirto.id, ...). Its homepage reads a JSON list of
# the ~76 latest items from /api-index. Article ids are shared with
# TurnBackHoax.id (same backend), so ids we already have from there are skipped.
CEKFAKTA_API = "https://cekfakta.com/api-index"

CEKFAKTA_CLASSIFICATION = {
    "SATIRE": "MENYESATKAN",
    "MISLEADING CONTENT": "MENYESATKAN",
    "FALSE CONTEXT": "MENYESATKAN",
    "TRUE": "BENAR",
    "CLARIFICATION": "TERKAIT",
}
# Newsroom titles lead with the verdict ("Cek Fakta: Hoaks Link BSU", "Tidak Benar Dedi
# Mulyadi ..."). Strip it so the title is the claim itself, which the same-claim check
# compares messages against. "Salah satu ..." ("one of") is not a verdict.
TITLE_PREFIX_RE = re.compile(
    r"^\s*(?:cek fakta\s*[:,]?\s*)?(?:(?:hoaks|tidak benar|salah(?!\s+satu)|keliru|menyesatkan|benar)\b\s*[!:,.\-]*\s*)?",
    re.I)


def parse_cekfakta_json(data: list[dict], skip_ids: set[str] = frozenset()) -> list[dict]:
    items = []
    for x in data:
        art_id = str(x.get("id") or "")
        if not art_id or art_id in skip_ids or not x.get("title"):
            continue
        status = (x.get("status") or "").strip().upper()
        classification = (x.get("classification") or "").strip().upper()
        label = CEKFAKTA_CLASSIFICATION.get(classification) or LABEL_MAP.get(status, "TERKAIT")
        title = TITLE_PREFIX_RE.sub("", html_to_text(x["title"])).strip()
        body = "\n".join(p for p in (html_to_text(x.get("content") or ""),
                                     html_to_text(x.get("conclusion") or "")) if p)
        items.append({
            "source": "cekfakta",
            "external_id": art_id,
            "title": title,
            "source_label": x.get("status"),
            "label": label,
            "url": f"https://cekfakta.com/focus/{art_id}",
            "body": body[:4000],
            "published_at": x.get("tanggal"),
        })
    return items


def fetch_cekfakta() -> list[dict]:
    resp = httpx.get(CEKFAKTA_API, timeout=30, headers={"User-Agent": "antihoax-bot-prototype/0.1"})
    resp.raise_for_status()
    with get_conn() as conn:
        have = {r[0] for r in conn.execute("SELECT external_id FROM fact_checks WHERE source='turnbackhoax'")}
    return parse_cekfakta_json(resp.json(), skip_ids=have)


SOURCES = {"turnbackhoax": fetch_turnbackhoax, "cekfakta": fetch_cekfakta}


def run_ingest() -> dict:
    """Pull every source; one ingest_runs row each. Returns the totals."""
    total = {"fetched": 0, "inserted": 0, "error": None}
    errors = []
    for source, fetch in SOURCES.items():
        started = time.time()
        with get_conn() as conn:
            run_id = conn.execute(
                "INSERT INTO ingest_runs (source, started_at) VALUES (?, ?)", (source, started)
            ).lastrowid
        fetched = inserted = 0
        error = None
        try:
            items = fetch()
            fetched = len(items)
            inserted = store(items)
        except Exception as exc:  # recorded and surfaced on the dashboard, never fatal
            error = repr(exc)
            errors.append(f"{source}: {error}")
        with get_conn() as conn:
            conn.execute(
                "UPDATE ingest_runs SET finished_at=?, fetched=?, inserted=?, error=? WHERE id=?",
                (time.time(), fetched, inserted, error, run_id),
            )
        log("ingest.done", source=source, fetched=fetched, inserted=inserted, error=error,
            duration_ms=round((time.time() - started) * 1000))
        total["fetched"] += fetched
        total["inserted"] += inserted
    total["error"] = "; ".join(errors) or None
    return total


if __name__ == "__main__":
    init_db()
    print(run_ingest())
