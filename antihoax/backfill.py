"""Backfill older fact-checks from TurnBackHoax.id.

The RSS feed (ingest.py) only carries the latest ~10 articles. The site lists
every article at /articles?page=N (~10 per page, newest first) and each article
page has clean sections: Narasi (the viral text), Penjelasan, Kesimpulan, and
the verdict. This walks those pages politely and stores the same rows as the
RSS ingester, keyed by article id, so the two never duplicate each other.

Be gentle: this is a volunteer-run non-profit site. Requests are spaced out
(--delay), and when the site answers with its home page instead of the content
(it does this under load) we back off before retrying. For the full archive,
ask MAFINDO for access to their API instead of crawling everything.

Usage:
    python -m antihoax.backfill --pages 30            # newest 30 pages
    python -m antihoax.backfill --pages 30 --start 31 # the next 30
    python -m antihoax.backfill --pages 200 --titles-only   # fast: list pages only
"""
import argparse
import re
import time

import httpx

from antihoax.db import get_conn, init_db
from antihoax.ingest import LABEL_MAP, html_to_text, split_label, store
from antihoax.log import log

BASE = "https://turnbackhoax.id"
HEADERS = {"User-Agent": "antihoax-bot-prototype/0.1 (fact-check matching research)",
           "Accept": "text/html"}

ARTICLE_LINK_RE = re.compile(r'href="https://turnbackhoax\.id/articles/(\d+)-[^"#?]*"')
LIST_ITEM_RE = re.compile(
    r'<a href="(https://turnbackhoax\.id/articles/(\d+)-[^"]*)" class="flex flex-col[^"]*">'
    r'.*?<span class="hidden lg:block">(.*?)</span>'
    r'.*?<span class="hidden xl:block">(.*?)</span>'
    r'.*?<span class="text-light-black">([^<]*)</span>',
    re.S)
H1_RE = re.compile(r"<h1[^>]*>(.*?)</h1>", re.S)
TIME_RE = re.compile(r'<time datetime="([^"]+)"')
NARASI_RE = re.compile(r'<section class="article-origin[^"]*">(.*?)</section>', re.S)
EXPLANATION_RE = re.compile(r'<section class="article-explanation[^"]*">(.*?)</section>', re.S)
RESULT_RE = re.compile(r'<span class="factcheck-result">(.*?)</span>', re.S)
SECTION_HEADING_RE = re.compile(r'<strong class="block mb-4">[^<]*</strong>')


class ShellPage(Exception):
    """The site returned its generic home page instead of the requested content."""


def fetch(client: httpx.Client, url: str, marker: str, delay: float) -> str:
    """GET with spacing and backoff. `marker` must appear in a real response."""
    for attempt in range(4):
        time.sleep(delay if attempt == 0 else delay * 10 * attempt)
        try:
            resp = client.get(url)
            resp.raise_for_status()
            if marker in resp.text:
                return resp.text
            err = ShellPage(url)
        except httpx.HTTPError as exc:
            err = exc
        log("backfill.retry", level=30, url=url, attempt=attempt + 1, error=repr(err))
    raise err


def _text(fragment: str) -> str:
    return html_to_text(SECTION_HEADING_RE.sub("", fragment))


def parse_list_page(html: str) -> list[dict]:
    items = []
    for url, art_id, title, teaser, date in LIST_ITEM_RE.findall(html):
        source_label, clean_title = split_label(html_to_text(title))
        items.append({"id": art_id, "url": url, "title": clean_title,
                      "source_label": source_label, "teaser": html_to_text(teaser), "date": date.strip()})
    if not items:  # markup changed: fall back to bare links so we still find articles
        items = [{"id": i, "url": None} for i in dict.fromkeys(ARTICLE_LINK_RE.findall(html))]
    return items


def parse_article(html: str, url: str, art_id: str) -> dict:
    h1 = H1_RE.search(html)
    source_label, title = split_label(html_to_text(h1.group(1)) if h1 else "")
    result = RESULT_RE.search(html)
    if not source_label and result:
        source_label = html_to_text(result.group(1)).upper()
    narasi = NARASI_RE.search(html)
    explanations = [_text(x) for x in EXPLANATION_RE.findall(html)]
    # Narasi first: it holds the viral text people actually forward, which is
    # what the matcher compares against (it reads the first 800 characters).
    penjelasan, kesimpulan = (explanations + ["", ""])[:2]
    body = "\n".join(p for p in [_text(narasi.group(1)) if narasi else "", kesimpulan, penjelasan] if p)
    published = TIME_RE.search(html)
    return {
        "source": "turnbackhoax",
        "external_id": art_id,
        "title": title,
        "source_label": source_label,
        "label": LABEL_MAP.get(source_label or "", "TERKAIT"),
        "url": url,
        "body": body[:4000],
        "published_at": published.group(1) if published else None,
    }


def known_ids() -> set[str]:
    with get_conn() as conn:
        return {r[0] for r in conn.execute(
            "SELECT external_id FROM fact_checks WHERE source='turnbackhoax'")}


def run(pages: int, start: int = 1, delay: float = 1.5, titles_only: bool = False) -> dict:
    init_db()
    started = time.time()
    with get_conn() as conn:
        run_id = conn.execute("INSERT INTO ingest_runs (source, started_at) VALUES ('turnbackhoax-backfill', ?)",
                              (started,)).lastrowid
    have = known_ids()
    fetched = inserted = 0
    error = None
    try:
        with httpx.Client(headers=HEADERS, timeout=30, follow_redirects=True) as client:
            for page in range(start, start + pages):
                listing = parse_list_page(fetch(client, f"{BASE}/articles?page={page}", "news-card", delay))
                if not listing:
                    log("backfill.end", page=page)
                    break
                rows = []
                for item in listing:
                    if item["id"] in have:
                        continue
                    if titles_only and item.get("title"):
                        rows.append({"source": "turnbackhoax", "external_id": item["id"], "title": item["title"],
                                     "source_label": item["source_label"],
                                     "label": LABEL_MAP.get(item["source_label"] or "", "TERKAIT"),
                                     "url": item["url"], "body": item["teaser"], "published_at": item["date"]})
                        continue
                    url = item["url"] or f"{BASE}/articles/{item['id']}"
                    try:
                        rows.append(parse_article(fetch(client, url, "article-origin", delay), url, item["id"]))
                    except Exception as exc:  # one bad article shouldn't stop the run
                        log("backfill.article_failed", level=30, url=url, error=repr(exc))
                fetched += len(rows)
                added = store(rows)
                inserted += added
                have.update(r["external_id"] for r in rows)
                log("backfill.page", page=page, listed=len(listing), new=added, total_new=inserted)
    except Exception as exc:
        error = repr(exc)
        log("backfill.stopped", level=40, error=error)
    with get_conn() as conn:
        conn.execute("UPDATE ingest_runs SET finished_at=?, fetched=?, inserted=?, error=? WHERE id=?",
                     (time.time(), fetched, inserted, error, run_id))
    return {"fetched": fetched, "inserted": inserted, "error": error,
            "minutes": round((time.time() - started) / 60, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pages", type=int, default=10, help="how many list pages to walk (~10 articles each)")
    ap.add_argument("--start", type=int, default=1, help="first list page (1 = newest)")
    ap.add_argument("--delay", type=float, default=1.5, help="seconds between requests (be kind)")
    ap.add_argument("--titles-only", action="store_true", help="store title + teaser from list pages, skip article pages")
    args = ap.parse_args()
    print(run(args.pages, args.start, args.delay, args.titles_only))
