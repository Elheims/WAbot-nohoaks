"""Anti-Timpa verification engine for uploaded news screenshots and text claims.

Combines three layers:
  1. Local image forensics (EXIF editing-app check + JPEG Error Level Analysis)
     and Vision LLM inspection (via OpenRouter / OpenAI-compatible API) to detect
     visual "berita timpaan" (altered headlines, pasted meme faces, satire edits)
     vs "berita forge" (fabricated news graphics).
  2. Grounded local fact-check matching (classifier.classify: hybrid TF-IDF +
     multilingual mpnet + fp32 mDeBERTa NLI against TurnBackHoax & CekFakta).
  3. Free Google News Indonesia RSS cross-checking to verify whether the claimed
     media outlet actually published the headline or a different original article.

Results are cached by SHA-256 content hash in `web_checks` (only rows made by the
current `VERDICT_LOGIC_VERSION` are reused), and paid Vision API calls are guarded
by a hard daily limit (`VISION_DAILY_LIMIT`).
"""
import base64
import hashlib
import io
import json
import re
import secrets
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote_plus

import httpx
import numpy as np
from PIL import Image, UnidentifiedImageError

from antihoax import classifier, config
from antihoax.claimcheck import CORRECTION_TITLE_RE
from antihoax.db import get_conn
from antihoax.log import log
from antihoax.matching import normalize

# Bump whenever a change to the verdict logic (fuse_verdict, _evaluate_news_evidence,
# the classifier's thresholds, ...) can give a different label for the same input.
# Cached web_checks rows made by another version are not reused, so a deploy takes
# effect at once instead of after VERDICT_CACHE_HOURS. Rows from before this column
# existed have NULL and are never reused.
# 2: HOAKS from confirmed debunks of the same claim (e8aa95b).
# 3: outlet-free news retry, related-coverage pointer, ELA only on JPEG uploads,
#    no chat-message warning signs on authentic-looking images.
# 4: more debunk headline formats ("Salah, ...", "Menyesatkan: ...", "[KLARIFIKASI]",
#    "Bantah"), so a debunk is never counted as news confirming the hoax.
# 5: no FORGE when a credible outlet reports the same subject.
# 6: DIBERITAKAN for authentic-looking news graphics whose subject credible outlets report.
# 7: claims about a hoax aren't debunked by news of that hoax; Kompasiana isn't credible.
VERDICT_LOGIC_VERSION = 7

MAX_IMAGE_BYTES = 8 * 1024 * 1024  # 8 MB raw upload limit
MAX_IMAGE_DIM = 1024               # Keeps vision tokens low while headlines stay crisp

EDITING_APPS = (
    "photoshop", "picsart", "canva", "pixellab", "snapseed", "gimp",
    "capcut", "inshot", "lightroom", "affinity", "corel", "figma",
    "phonto", "mematic", "polish", "ibispaint",
)

CREDIBLE_OUTLETS = (
    "kompas", "detik", "tempo", "cnn indonesia", "liputan6", "antara",
    "tirto", "bbc", "republika", "cnbc indonesia", "bisnis.com", "tribun",
    "kumparan", "katadata", "suara.com", "idn times", "merdeka", "okezone",
    "sindonews", "viva", "jpnn", "metrotvnews", "tvonenews", "turnbackhoax",
    "cekfakta", "mediaindonesia", "jawapos", "pikiran-rakyat",
)

_CREDIBLE_KEYS = tuple(re.sub(r"[^a-z0-9]", "", c) for c in CREDIBLE_OUTLETS)


# Not newsrooms, though their names contain one: Kompasiana is Kompas's public blog.
NOT_CREDIBLE_KEYS = ("kompasiana",)


def _is_credible_publisher(publisher: str) -> bool:
    """Match outlet names however they are spaced or punctuated: "Jawa Pos" is
    "jawapos", "CNN Indonesia" is "cnnindonesia". The name must start a word ("Entertainment
    - KOMPAS.com", "20detik" count; "trawlmediaindonesia.id" is not Media Indonesia)."""
    words = re.findall(r"[a-z0-9]+", (publisher or "").lower())
    key = "".join(words)
    if not key or any(x in key for x in NOT_CREDIBLE_KEYS):
        return False
    starts, pos = {0}, 0
    for w in words:
        starts.add(pos)
        pos += len(w)
    for c in _CREDIBLE_KEYS:
        i = key.find(c)
        while i != -1:
            if i in starts or key[i - 1].isdigit():
                return True
            i = key.find(c, i + 1)
    return False


FLAG_TEMPLATES = {
    "meme_face": "Terdapat tempelan wajah atau elemen meme yang tidak wajar pada foto.",
    "text_overlay": "Kotak teks judul tampak menimpa atau menutupi teks asli.",
    "font_mismatch": "Jenis, ukuran, atau posisi huruf tidak konsisten dengan template media resmi.",
    "crop_artifact": "Tepi potongan gambar atau latar tampak kasar dan tidak menyatu.",
    "fake_outlet": "Nama atau logo media tidak dikenal atau menyerupai tiruan media resmi.",
    "fake_promo": "Tampilan menyerupai selebaran hadiah, bantuan, atau promo palsu.",
    "clickbait_caps": "Judul menggunakan huruf kapital berlebihan atau bahasa provokatif khas hoaks.",
    "satire_parody": "Konten berbentuk meme atau parodi yang mudah disalahpahami sebagai berita asli.",
    "no_source": "Tidak mencantumkan sumber, tanggal, atau tautan berita yang jelas.",
}

VISION_SYSTEM_PROMPT = """Analis verifikasi tangkapan layar berita Indonesia (Anti-Timpa).
Kembalikan HANYA JSON ringkas tanpa teks lain:
{
  "claim": "judul/klaim utama pada gambar (Bahasa Indonesia)",
  "outlet": "nama media jika ada, atau null",
  "a": "timpaan" | "forge" | "satire_meme" | "authentic" | "uncertain",
  "c": 0.0,
  "flags": ["kode dari daftar"],
  "note": "maksimal 15 kata alasan spesifik dari gambar ini",
  "q": "3-6 kata kunci pencarian Google News Indonesia"
}
Kode flags: meme_face, text_overlay, font_mismatch, crop_artifact, fake_outlet, fake_promo, clickbait_caps, satire_parody, no_source.
Penilaian `a`:
- timpaan: grafis/tangkapan layar berita yang diedit/diubah judul atau fotonya
- satire_meme: meme/parodi visual yang bisa mengecoh orang tua
- forge: berita/selebaran palsu yang dibuat-buat dari nol
- authentic: tampilan grafis berita wajar tanpa tanda editan mencolok
- uncertain: gambar buram/terpotong/bukan berita
Jangan mengarang sumber atau fakta."""


class TimpaError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def uploads_dir() -> Path:
    db_path = config.settings.db_path
    base = Path("data") if db_path == ":memory:" else Path(db_path).resolve().parent
    path = base / "uploads"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _today_start_ts() -> float:
    lt = time.localtime()
    return time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, lt.tm_wday, lt.tm_yday, lt.tm_isdst))


def vision_usage_today() -> dict:
    since = _today_start_ts()
    with get_conn() as conn:
        today = conn.execute(
            "SELECT COUNT(*) n, COALESCE(SUM(total_tokens), 0) tok, COALESCE(SUM(cost_usd), 0.0) cost"
            " FROM web_checks WHERE cached=0 AND vision_model IS NOT NULL AND created_at>=?",
            (since,),
        ).fetchone()
        total = conn.execute(
            "SELECT COUNT(*) n, COALESCE(SUM(total_tokens), 0) tok, COALESCE(SUM(cost_usd), 0.0) cost"
            " FROM web_checks WHERE cached=0 AND vision_model IS NOT NULL",
        ).fetchone()
    used = today["n"]
    limit = config.settings.vision_daily_limit
    return {
        "used_today": used,
        "daily_limit": limit,
        "remaining": max(0, limit - used) if limit > 0 else None,
        "tokens_today": int(today["tok"] or 0),
        "cost_today_usd": round(float(today["cost"] or 0.0), 5),
        "calls_total": int(total["n"] or 0),
        "tokens_total": int(total["tok"] or 0),
        "cost_total_usd": round(float(total["cost"] or 0.0), 5),
        "configured": bool(config.settings.vision_api_key.strip()),
        "model": config.settings.vision_model,
    }


def _decode_image_base64(image_base64: str) -> bytes:
    raw_str = (image_base64 or "").strip()
    if not raw_str:
        raise TimpaError("Gambar kosong.", 400)
    if raw_str.startswith("data:"):
        _, _, raw_str = raw_str.partition(",")
    try:
        raw_bytes = base64.b64decode(raw_str, validate=True)
    except Exception as exc:
        raise TimpaError("Format gambar tidak valid.", 400) from exc
    if not raw_bytes:
        raise TimpaError("Gambar kosong.", 400)
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise TimpaError("Ukuran gambar terlalu besar (maksimal 8 MB).", 413)
    return raw_bytes


def _ela_metrics(img_rgb: Image.Image) -> dict:
    """Simple Error Level Analysis (ELA) on a 512px copy: localized bright diffs
    often indicate pasted text boxes or spliced images (supporting signal only)."""
    sample = img_rgb.copy()
    sample.thumbnail((512, 512), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    sample.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")
    diff = np.abs(np.asarray(sample, dtype=np.int16) - np.asarray(resaved, dtype=np.int16))
    per_pixel = diff.max(axis=2)
    mean_diff = float(per_pixel.mean())
    p99_diff = float(np.percentile(per_pixel, 99))
    max_diff = float(per_pixel.max())
    hotspot = bool(p99_diff >= 18.0 and max_diff >= 45.0 and (p99_diff / max(mean_diff, 1.0)) >= 3.5)
    return {
        "ela_mean": round(mean_diff, 2),
        "ela_p99": round(p99_diff, 2),
        "ela_max": round(max_diff, 1),
        "ela_hotspot": hotspot,
    }


def _perceptual_dhash(img_rgb: Image.Image) -> str | None:
    """64-bit horizontal difference hash (dHash) so WhatsApp re-compressed copies
    of the same viral screenshot hit the cache. Returns None for low-contrast/blank images."""
    gray = np.asarray(img_rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    if float(gray.std()) < 8.0:
        return None
    bits = (gray[:, 1:] > gray[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return f"dhash:{val:016x}"


def prepare_image(image_base64: str) -> tuple[str, str, bytes, dict]:
    """Decode, run local forensics, resize for Vision API, and save thumbnail.
    Returns (content_hash, filename, jpeg_bytes, forensics_dict)."""
    raw_bytes = _decode_image_base64(image_base64)
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise TimpaError("File bukan gambar yang didukung (gunakan JPG, PNG, atau WEBP).", 400) from exc

    orig_format = (img.format or "unknown").upper()
    orig_size = list(img.size)
    software = ""
    try:
        exif = img.getexif()
        software = str(exif.get(305) or exif.get(11) or "").strip()
    except Exception:
        software = ""
    edited_app = next((app for app in EDITING_APPS if app in software.lower()), None)

    rgb = img.convert("RGB")
    ela = _ela_metrics(rgb)
    # ELA reads leftover JPEG compression. A PNG/WEBP upload (a phone screenshot) has
    # none, so sharp text banners light up as "pasted" areas: don't report a hotspot.
    ela["ela_applicable"] = orig_format in ("JPEG", "MPO")
    if not ela["ela_applicable"]:
        ela["ela_hotspot"] = False
    dhash = _perceptual_dhash(rgb)
    content_hash = dhash or raw_sha

    resized = rgb.copy()
    resized.thumbnail((MAX_IMAGE_DIM, MAX_IMAGE_DIM), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    resized.save(out, format="JPEG", quality=85, optimize=True)
    jpeg_bytes = out.getvalue()

    file_key = hashlib.sha256(content_hash.encode("ascii")).hexdigest()[:24]
    filename = f"{file_key}.jpg"
    dest = uploads_dir() / filename
    if not dest.exists():
        dest.write_bytes(jpeg_bytes)

    forensics = {
        "orig_format": orig_format,
        "orig_size": orig_size,
        "exif_software": software or None,
        "editing_app_detected": edited_app,
        "perceptual_hash": dhash,
        **ela,
    }
    return content_hash, filename, jpeg_bytes, forensics


def _extract_json_object(text: str) -> dict:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    raise TimpaError("Respons Vision AI tidak dapat dibaca. Coba lagi sebentar.", 503)


# Output cap per Vision call; the model's hidden thinking counts toward it (about 800
# tokens on a simple screenshot), so 1200 cut busy posters off mid-JSON. Only tokens
# used are billed. A cut-off answer is retried once with the larger cap.
VISION_MAX_TOKENS = (3000, 6000)


def _post_vision(url: str, headers: dict, payload: dict) -> dict:
    """POST to the Vision endpoint. Failures are 503, not 502: Cloudflare in front of
    the site replaces a 502 with its own page, so the visitor would lose our message."""
    try:
        resp = httpx.post(url, headers=headers, json=payload, timeout=60)
        # Fallback if a provider/model rejects optional `reasoning` or `response_format`
        if resp.status_code == 400:
            fallback_payload = {k: v for k, v in payload.items() if k not in ("reasoning", "response_format")}
            resp = httpx.post(url, headers=headers, json=fallback_payload, timeout=60)
        if resp.status_code == 402:
            raise TimpaError("Saldo/limit kredit API Vision sudah habis.", 402)
        if resp.status_code == 429:
            raise TimpaError("Server AI sedang padat (rate limit). Coba lagi beberapa detik.", 429)
        resp.raise_for_status()
        return resp.json()
    except TimpaError:
        raise
    except Exception as exc:
        log("timpa.vision_error", level=40, error=repr(exc))
        raise TimpaError("Gagal menghubungi layanan Vision AI. Coba lagi sebentar.", 503) from exc


def inspect_image_with_vision(jpeg_bytes: bytes, user_note: str = "") -> dict:
    """Call OpenRouter / OpenAI-compatible Vision endpoint and return parsed JSON."""
    s = config.settings
    if not s.vision_api_key.strip():
        raise TimpaError(
            "API Vision belum dikonfigurasi (isi VISION_API_KEY di .env untuk memeriksa gambar).",
            503,
        )
    usage = vision_usage_today()
    if s.vision_daily_limit > 0 and usage["used_today"] >= s.vision_daily_limit:
        raise TimpaError(
            f"Batas harian pemeriksaan gambar ({s.vision_daily_limit}/hari) sudah tercapai. Coba lagi besok.",
            429,
        )

    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    prompt_text = "Periksa gambar ini. Apakah ini berita timpaan (diedit/meme), berita palsu/forge, atau tangkapan layar berita yang wajar?"
    if user_note.strip():
        prompt_text += f"\nCatatan pengirim: {user_note.strip()[:300]}"

    payload = {
        "model": s.vision_model,
        "temperature": 0.1,
        "max_tokens": VISION_MAX_TOKENS[0],
        "reasoning": {"effort": "minimal"},
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": VISION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            },
        ],
    }
    headers = {
        "Authorization": f"Bearer {s.vision_api_key.strip()}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://anti-timpa.local",
        "X-Title": "Anti-Timpa",
    }
    url = f"{s.vision_base_url.rstrip('/')}/chat/completions"
    usages = []
    for attempt, cap in enumerate(VISION_MAX_TOKENS):
        payload["max_tokens"] = cap
        data = _post_vision(url, headers, payload)
        usages.append(data.get("usage") or {})
        content = ""
        finish_reason = None
        try:
            choice = data["choices"][0]
            finish_reason = choice.get("finish_reason")
            msg_content = choice["message"].get("content")
            if isinstance(msg_content, list):
                content = "\n".join(p.get("text", "") for p in msg_content if isinstance(p, dict))
            else:
                content = str(msg_content or "")
        except (KeyError, IndexError, TypeError) as exc:
            raise TimpaError("Respons Vision AI kosong. Coba lagi sebentar.", 503) from exc

        try:
            parsed = _extract_json_object(content)
            break
        except TimpaError:
            log("timpa.vision_parse_failed", level=40, model=data.get("model") or s.vision_model,
                finish_reason=finish_reason, max_tokens=cap, preview=content[:400])
            # Cut off before the JSON ended (its thinking counts toward the cap): once more, with room.
            if finish_reason != "length" or attempt == len(VISION_MAX_TOKENS) - 1:
                raise
    raw_assess = str(parsed.get("a") or parsed.get("assessment") or "uncertain").strip().lower()
    if raw_assess == "authentic":
        raw_assess = "authentic_looking"
    assessment = raw_assess if raw_assess in ("timpaan", "forge", "satire_meme", "authentic_looking", "uncertain") else "uncertain"
    try:
        raw_conf = parsed.get("c") if parsed.get("c") is not None else parsed.get("confidence", 0.5)
        conf = max(0.0, min(1.0, float(raw_conf)))
    except (TypeError, ValueError):
        conf = 0.5

    # Expand compact template flag codes into consistent Indonesian phrasing
    raw_flags = parsed.get("flags") or parsed.get("visual_signals") or []
    if isinstance(raw_flags, str):
        raw_flags = [raw_flags]
    signals: list[str] = []
    for item in raw_flags:
        key = str(item).strip()
        if not key:
            continue
        expanded = FLAG_TEMPLATES.get(key.lower(), key)
        if expanded not in signals:
            signals.append(expanded)
    signals = signals[:6]

    note = str(parsed.get("note") or parsed.get("explanation_id") or "").strip()[:300]
    if note and not note.endswith((".", "!", "?")):
        note += "."

    # A retried call was billed for both attempts: count both.
    p_tok = sum(int(u.get("prompt_tokens") or 0) for u in usages)
    c_tok = sum(int(u.get("completion_tokens") or 0) for u in usages)
    t_tok = sum(int(u.get("total_tokens") or 0) for u in usages) or (p_tok + c_tok)
    try:
        costs = [float(u["cost"]) for u in usages if u.get("cost") is not None]
        cost_usd = sum(costs) if len(costs) == len(usages) else None
    except (TypeError, ValueError):
        cost_usd = None
    if cost_usd is None and (p_tok or c_tok):
        # Fallback estimate using Gemini 4 Hydrogen rate ($1.50/1M in, $7.50/1M out)
        cost_usd = (p_tok * 1.50 + c_tok * 7.50) / 1_000_000

    raw_outlet = parsed.get("outlet") if "outlet" in parsed else parsed.get("claimed_outlet")
    return {
        "is_news_or_claim": bool(parsed.get("is_news_or_claim", True)),
        "extracted_claim": str(parsed.get("claim") or parsed.get("extracted_claim") or "").strip()[:600],
        "claimed_outlet": (str(raw_outlet).strip()[:80] if raw_outlet else None),
        "assessment": assessment,
        "confidence": conf,
        "visual_signals": signals,
        "explanation_id": note,
        "search_keywords": str(parsed.get("q") or parsed.get("search_keywords") or "").strip()[:160],
        "model": data.get("model") or s.vision_model,
        "prompt_tokens": p_tok or None,
        "completion_tokens": c_tok or None,
        "total_tokens": t_tok or None,
        "cost_usd": round(cost_usd, 6) if cost_usd is not None else None,
    }


def search_google_news_id(query: str, limit: int = 5) -> list[dict]:
    """Search Google News Indonesia RSS ($0, no API key). Returns [] on network error."""
    q = re.sub(r"\s+", " ", (query or "").strip())
    if len(q) < 4:
        return []
    url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=id&gl=ID&ceid=ID:id"
    try:
        resp = httpx.get(
            url,
            timeout=8,
            follow_redirects=True,
            headers={"User-Agent": "anti-timpa-checker/0.2"},
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
    except Exception as exc:
        log("timpa.news_error", level=30, query=q[:80], error=repr(exc))
        return []

    items = []
    for item in root.iter("item"):
        raw_title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        source_el = item.find("source")
        publisher = (source_el.text or "").strip() if source_el is not None else ""
        # Google News titles often end with " - Publisher Name"
        clean_title = raw_title
        if publisher and raw_title.endswith(f" - {publisher}"):
            clean_title = raw_title[: -(len(publisher) + 3)].strip()
        if not clean_title or not link:
            continue
        items.append({
            "title": clean_title,
            "publisher": publisher or "Berita",
            "url": link,
            "published_at": (item.findtext("pubDate") or "").strip(),
            "credible": _is_credible_publisher(publisher),
        })
        if len(items) >= limit:
            break
    return items


def _token_overlap(a: str, b: str, of_longer: bool = False) -> float:
    """Shared words as a share of the shorter text (of_longer: of the longer one, so a
    short claim inside a long, different headline scores low)."""
    sa = {w for w in normalize(a).split() if len(w) >= 3}
    sb = {w for w in normalize(b).split() if len(w) >= 3}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / (max if of_longer else min)(len(sa), len(sb))


# A headline that reports a claim as false repeats the claim word for word, so it must
# never count as confirming it ("[SALAH] Vaksin mengandung chip" is not "vaksin
# mengandung chip"). Newsrooms write the verdict several ways: "[SALAH]", "[SALAH
# KONTEKS]", "[KLARIFIKASI]", or as a leading label: "Salah, Video ..." (Tirto),
# "Menyesatkan: Video ..." (Tempo), "Hoaks! ..." (Antara). "Salah satu ..." (one of)
# has no punctuation after it, so it is not a label.
DEBUNK_RE = re.compile(
    r"\[[^\]]{0,30}\b(salah|hoaks|hoax|keliru|disinformasi|misinformasi|penipuan|menyesatkan"
    r"|klarifikasi|manipulasi|dimanipulasi|satire)\b[^\]]{0,30}\]"
    r"|^\s*(salah|keliru|menyesatkan|hoaks|hoax|disinformasi|misinformasi|klarifikasi)\s*[,:!|\-–—]"
    r"|\b(hoaks|hoax|cek\s*fakta|fakta\s*atau\s*hoaks|tidak\s*benar|bukan\s*fakta|keliru|disinformasi"
    r"|misinformasi|dibantah|membantah|bantah|bantahan)\b",
    re.I,
)
# Fact-checkers publish debunks, not news: their headlines never corroborate a claim.
FACT_CHECKERS = ("turnbackhoax", "cekfakta", "mafindo", "cek fakta")


def _is_fact_checker(item: dict) -> bool:
    return any(f in (item.get("publisher") or "").lower() for f in FACT_CHECKERS)


def _is_debunk(item: dict) -> bool:
    return bool(DEBUNK_RE.search(item.get("title") or "")) or _is_fact_checker(item)


def _debunk_core(title: str) -> str:
    """The claim a debunk headline reports, without its verdict words:
    "[Hoaks] Asap Rokok Mampu Membunuh Virus Corona" -> "Asap Rokok Mampu Membunuh Virus Corona"."""
    core = DEBUNK_RE.sub(" ", title or "")
    core = re.sub(r"\s+", " ", core)
    return re.sub(r"^[\s:;,.!?|\-–—]+|[\s:;,.!?|\-–—]+$", "", core)


DEBUNK_SAME_MIN = 0.85   # same-claim check must be this sure the debunked claim is the visitor's
DEBUNK_NLI_BUDGET = 3    # at most this many extra model runs per check, for debunk headlines


def _evaluate_news_evidence(claim: str, claimed_outlet: str | None, news_items: list[dict]) -> dict:
    """Compare extracted claim against retrieved Indonesian news headlines.

    A credible outlet corroborates only with a headline that states the same claim and
    is not a debunk: the same-claim check must agree when it is on; without it, the
    headline must be a near-exact match both ways. Shared words alone never confirm.

    Debunk headlines that match the claim are kept as `debunks` (a reason to warn).
    One `refutes` the claim when, without its verdict words, it states the SAME claim:
    the same-claim check agrees (or, without it, a near-exact match both ways), and it
    is not a correction-style headline ("Video Ini Bukan ..."), which the model misreads.
    `debunked` needs a refuting headline from a fact-checker, or from two outlets.

    A claim that is itself about a hoax ("1 Hoaks, 62 Nyawa: hoaks 18 mahasiswa tewas
    memicu kerusuhan") agrees with headlines that mention the hoax ("Polri tangkap
    penyebar hoaks 18 mahasiswa"): those are ordinary news then, not debunks of it.
    Fact-checkers' headlines still never confirm, and nothing refutes such a claim."""
    if not claim or not news_items:
        return {"corroborated": False, "outlet_contradicted": False, "debunks": [],
                "debunked": False, "refuting": [], "related": [], "items": news_items}

    outlet_low = (claimed_outlet or "").lower()
    corroborated = False
    outlet_contradicted = False
    debunks = []
    enriched = []

    use_nli = config.settings.claim_check
    checker = classifier.get_checker() if use_nli else None
    debunk_budget = DEBUNK_NLI_BUDGET
    about_hoax = bool(DEBUNK_RE.search(claim))

    for idx, item in enumerate(news_items):
        overlap = _token_overlap(claim, item["title"])
        both_ways = _token_overlap(claim, item["title"], of_longer=True)  # every word of both, not just the shorter
        debunk = _is_fact_checker(item) if about_hoax else _is_debunk(item)
        same = opposite = None
        refutes = False
        if debunk and not about_hoax:
            core = _debunk_core(item["title"])
            if overlap >= 0.5 and core and not CORRECTION_TITLE_RE.search(core):
                if checker is None:
                    refutes = _token_overlap(claim, core, of_longer=True) >= 0.8
                elif debunk_budget > 0:
                    debunk_budget -= 1
                    try:
                        cc = checker.check(claim, {"title": core, "body": ""})
                        same, opposite = round(cc.entailment, 3), round(cc.contradiction, 3)
                        refutes = same >= DEBUNK_SAME_MIN and opposite < 0.5
                    except Exception:
                        same = opposite = None
        elif not debunk and checker is not None and idx < 3 and overlap >= 0.25:
            try:
                cc = checker.check(claim, {"title": item["title"], "body": ""})
                same, opposite = round(cc.entailment, 3), round(cc.contradiction, 3)
            except Exception:
                same = opposite = None

        row = {**item, "overlap": round(overlap, 2), "same_claim": same, "opposite_claim": opposite,
               "debunk": debunk, "refutes": refutes}
        enriched.append(row)

        if debunk:
            if overlap >= 0.5:
                debunks.append(row)
            continue
        if item["credible"]:
            if checker is not None:
                agrees = same is not None and same >= 0.85 and (opposite or 0) < 0.5
            else:
                agrees = both_ways >= 0.8
            if agrees:
                corroborated = True
            if outlet_low and outlet_low in item["publisher"].lower():
                if opposite is not None and opposite >= 0.85 and (same or 0) < 0.5:
                    outlet_contradicted = True

    # Credible headlines on the same subject that did not confirm the claim, best first:
    # worth pointing to when the verdict stays unverified, never a confirmation.
    related = [r for r in enriched
               if r["credible"] and not r["debunk"] and r["overlap"] >= 0.5
               and (r["opposite_claim"] or 0) < 0.5]
    related.sort(key=lambda r: (r["same_claim"] or 0, r["overlap"]), reverse=True)

    refuting = [r for r in debunks if r["refutes"]]
    outlets = {(r.get("publisher") or "").strip().lower() for r in refuting}
    debunked = bool(refuting) and (any(_is_fact_checker(r) for r in refuting) or len(outlets) >= 2)
    # Fact-checkers first, so the summary names the most authoritative source.
    refuting.sort(key=lambda r: not _is_fact_checker(r))
    return {
        "corroborated": corroborated,
        "outlet_contradicted": outlet_contradicted,
        "debunks": debunks,
        "debunked": debunked,
        "refuting": refuting if debunked else [],
        "related": related,
        "items": enriched,
    }


def fuse_verdict(
    claim_text: str,
    fc_verdict: classifier.Verdict | None,
    vision: dict | None,
    forensics: dict | None,
    news_eval: dict,
) -> tuple[str, float, str, list[str]]:
    """Combine Vision AI + local forensics + TurnBackHoax/CekFakta + Google News into
    (verdict_label, confidence, summary_id, visual_signals)."""
    signals: list[str] = []
    if vision:
        signals.extend(vision.get("visual_signals") or [])
    if forensics:
        if forensics.get("editing_app_detected"):
            signals.append(f"Metadata file mencatat aplikasi edit: {forensics['editing_app_detected']}")
        if forensics.get("ela_hotspot"):
            signals.append("Analisis kompresi (ELA) mendeteksi area tempelan/kotak editan yang kontras")

    # 1. Authoritative fact-check match from TurnBackHoax / CekFakta
    if fc_verdict and fc_verdict.fact_check:
        fc = fc_verdict.fact_check
        v_assess = (vision or {}).get("assessment")
        label = fc["label"]
        conf = max(fc_verdict.confidence, (vision or {}).get("confidence", 0.0))
        if v_assess in ("timpaan", "satire_meme") and label in ("HOAKS", "MENYESATKAN"):
            summary = (
                f"Gambar ini terdeteksi sebagai berita editan/timpaan dan klaimnya sudah dinyatakan "
                f"{label} oleh pemeriksa fakta (\"{fc['title']}\"). Sebaiknya jangan disebarkan."
            )
            return "TIMPAAN", conf, summary, signals
        extra = f" {vision['explanation_id']}" if vision and vision.get("explanation_id") else ""
        summary = (
            f"Klaim ini cocok dengan hasil cek fakta resmi yang dinyatakan {label}: "
            f"\"{fc['title']}\".{extra}"
        ).strip()
        return label, conf, summary, signals

    # 2. Visual "Berita Timpaan" or satire/meme or claimed-outlet headline contradiction
    if vision:
        assess = vision.get("assessment")
        conf = float(vision.get("confidence") or 0.5)
        expl = vision.get("explanation_id") or ""
        if assess in ("timpaan", "satire_meme") and conf >= 0.55:
            prefix = (
                "Gambar ini terdeteksi sebagai meme/parodi berita yang bisa mengecoh pembaca."
                if assess == "satire_meme"
                else "Gambar ini terdeteksi sebagai BERITA TIMPAAN (grafis berita yang diubah/diedit)."
            )
            return "TIMPAAN", conf, f"{prefix} {expl}".strip(), signals
        if news_eval.get("outlet_contradicted"):
            return (
                "TIMPAAN",
                max(conf, 0.8),
                f"Judul pada gambar berbeda/bertentangan dengan berita asli dari media yang dicatut. {expl}".strip(),
                signals,
            )
        # "Forge" means made up, with no official source. Gemini also says it of any
        # graphic without an outlet logo; when a credible outlet reports the same subject
        # ("Rektor UGM akui ijazah Jokowi beda", Kompas.com), it isn't made up: unverified.
        if assess == "forge" and conf >= 0.55 and not (news_eval.get("corroborated") or news_eval.get("related")):
            return (
                "FORGE",
                conf,
                f"Gambar ini terdeteksi sebagai BERITA PALSU / BUATAN (tidak ditemukan sumber media resmi). {expl}".strip(),
                signals,
            )

    # 3. Already debunked: the same claim, refuted by a fact-checker or by two outlets.
    #    Checked before corroboration: a debunk outweighs a matching news headline.
    if news_eval.get("debunked"):
        refuting = news_eval["refuting"]
        first = refuting[0]
        others = len({(r.get("publisher") or "").strip().lower() for r in refuting}) - 1
        also = f" (dan {others} sumber lain)" if others > 0 else ""
        expl = (vision or {}).get("explanation_id") or ""
        summary = (
            f"Klaim ini sudah dibantah sebagai hoaks oleh {first['publisher']}{also}: "
            f"\"{first['title']}\". {expl} Sebaiknya jangan disebarkan."
        )
        return "HOAKS", 0.8, re.sub(r"\s+", " ", summary).strip(), signals

    # 4. Corroborated by credible Indonesian news outlets (and no strong edit signals)
    if news_eval.get("corroborated"):
        expl = (vision or {}).get("explanation_id") or ""
        summary = (
            "Klaim ini sesuai dengan pemberitaan dari media resmi Indonesia yang ditemukan. "
            f"{expl}".strip()
        )
        return "BENAR", 0.8, summary, signals

    # 5. A genuine-looking news graphic whose subject credible outlets report, with no
    #    debunk in sight: say so, without claiming the exact claim is verified. Only for
    #    images: a chain message about a real topic ("bansos cair besok") is how hoaxes
    #    work, so text stays unverified with a pointer.
    authentic_image = (vision or {}).get("assessment") == "authentic_looking"
    if authentic_image and news_eval.get("related") and not news_eval.get("debunks"):
        rel = news_eval["related"][0]
        summary = (
            f"Topik ini diberitakan media resmi: {rel['publisher']}, \"{rel['title']}\". "
            "Isi klaim di gambar belum terbukti sama persis, jadi baca beritanya sebelum membagikan. "
            f"{(vision or {}).get('explanation_id') or ''}"
        )
        return "DIBERITAKAN", 0.5, re.sub(r"\s+", " ", summary).strip(), signals

    # 6. Honest fallback: unverified (with a pointer when a debunk article looks related)
    parts = ["Kami belum menemukan bukti pasti atau cek fakta resmi untuk memastikan kebenaran informasi ini."]
    if news_eval.get("debunks"):
        d = news_eval["debunks"][0]
        parts.append(f"Ada artikel yang membantah klaim serupa: {d['publisher']}, \"{d['title']}\". Periksa apakah sama.")
    elif news_eval.get("related"):
        rel = news_eval["related"][0]
        parts.append(f"Media resmi memberitakan hal terkait: {rel['publisher']}, \"{rel['title']}\". "
                     "Periksa apakah isinya sama.")
    if vision and vision.get("explanation_id"):
        parts.append(vision["explanation_id"])
    # The warning-sign rules are for chain messages ("sebarkan!", "segera!"). A news
    # headline in an image that looks authentic uses those words innocently
    # ("resmi bagikan poster", "segera rilis").
    if fc_verdict and fc_verdict.risk_reasons and not authentic_image:
        parts.append("Ciri yang perlu diwaspadai: " + ", ".join(fc_verdict.risk_reasons) + ".")
    parts.append("Sebaiknya jangan disebarkan dulu sebelum ada konfirmasi dari media resmi.")
    return "BELUM_TERVERIFIKASI", 0.0, " ".join(parts), signals


def format_wa_channel_post(row: dict) -> str:
    """Format a `web_checks` row as a ready-to-paste WhatsApp Channel update."""
    headers = {
        "TIMPAAN": "🎭 *WASPADA BERITA TIMPAAN (DIEDIT)*",
        "FORGE": "🚫 *WASPADA BERITA PALSU (DIBUAT-BUAT)*",
        "HOAKS": "🚫 *HOAKS TERVERIFIKASI*",
        "MENYESATKAN": "⚠️ *INFO MENYESATKAN*",
        "PENIPUAN": "🚨 *WASPADA PENIPUAN*",
        "BENAR": "✅ *BERITA TERVERIFIKASI*",
        "DIBERITAKAN": "📰 *TOPIK DIBERITAKAN MEDIA RESMI*",
        "BELUM_TERVERIFIKASI": "❔ *BELUM TERVERIFIKASI*",
    }
    label = row.get("verdict_label") or "BELUM_TERVERIFIKASI"
    claim = (row.get("extracted_claim") or row.get("input_text") or "").strip()
    lines = [headers.get(label, "📢 *HASIL CEK ANTI-TIMPA*"), ""]
    if claim:
        lines.append(f"*Klaim yang beredar:*\n\"{claim[:260]}\"")
        lines.append("")
    if row.get("summary_id"):
        lines.append(f"*Hasil pengecekan:*\n{row['summary_id']}")
    signals = row.get("visual_signals")
    if isinstance(signals, str):
        try:
            signals = json.loads(signals)
        except json.JSONDecodeError:
            signals = []
    if signals:
        lines.append("\n*Tanda yang ditemukan:*")
        for s in signals[:4]:
            lines.append(f"• {s}")
    if row.get("fc_url"):
        lines.append(f"\n🔗 Sumber cek fakta: {row['fc_url']}")
    news = row.get("news_evidence")
    if isinstance(news, str):
        try:
            news = json.loads(news)
        except json.JSONDecodeError:
            news = []
    refuting = [n for n in (news or []) if n.get("refutes")][:2]
    if refuting and label == "HOAKS" and not row.get("fc_url"):
        lines.append("\n🔗 *Sudah dibantah oleh:*")
        for n in refuting:
            lines.append(f"• {n['publisher']}: {n['title']}\n  {n['url']}")
    credible_news = [n for n in (news or []) if n.get("credible") and not n.get("refutes")][:2]
    if credible_news:
        lines.append("\n📰 *Pembanding berita resmi:*")
        for n in credible_news:
            lines.append(f"• {n['publisher']}: {n['title']}\n  {n['url']}")
    lines.append("\n_Ingin cek gambar atau pesan mencurigakan lainnya? Kirim lewat website Anti-Timpa kami._")
    return "\n".join(lines)


def _hydrate_row(conn, row) -> dict:
    d = dict(row)
    for field in ("visual_signals", "forensics", "news_evidence", "vision_raw"):
        raw = d.get(field)
        if isinstance(raw, str):
            try:
                d[field] = json.loads(raw)
            except json.JSONDecodeError:
                d[field] = None
    fc = None
    if d.get("fact_check_id"):
        r = conn.execute("SELECT id, title, label, url, source, body FROM fact_checks WHERE id=?",
                         (d["fact_check_id"],)).fetchone()
        if r:
            fc = dict(r)
    d["fact_check"] = fc
    d["fc_title"] = fc["title"] if fc else None
    d["fc_url"] = fc["url"] if fc else None
    d["image_url"] = f"/api/uploads/{d['image_file']}" if d.get("image_file") else None
    d["wa_post_text"] = format_wa_channel_post(d)
    return d


CACHE_CLEARED_KEY = "verdict_cache_cleared_at"


def _cache_cleared_at(conn) -> float:
    row = conn.execute("SELECT value FROM app_state WHERE key=?", (CACHE_CLEARED_KEY,)).fetchone()
    try:
        return float(row["value"]) if row else 0.0
    except ValueError:
        return 0.0


def clear_verdict_cache() -> dict:
    """Stop reusing every result made so far: the next check of the same image or text
    is computed again. History is kept; only results newer than this are reused."""
    now = time.time()
    with get_conn() as conn:
        since = max(now - config.settings.verdict_cache_hours * 3600, _cache_cleared_at(conn))
        dropped = conn.execute(
            "SELECT COUNT(*) FROM web_checks WHERE cached=0 AND verdict_logic=? AND created_at>=?",
            (VERDICT_LOGIC_VERSION, since),
        ).fetchone()[0]
        conn.execute("INSERT OR REPLACE INTO app_state (key, value) VALUES (?, ?)",
                     (CACHE_CLEARED_KEY, repr(now)))
    log("timpa.cache_cleared", dropped=dropped)
    return {"cleared_at": now, "dropped": dropped}


def _cached_web_check(conn, content_hash: str):
    since = max(time.time() - config.settings.verdict_cache_hours * 3600, _cache_cleared_at(conn))
    exact = conn.execute(
        "SELECT * FROM web_checks WHERE content_hash=? AND created_at>=? AND cached=0"
        " AND verdict_logic=? ORDER BY id DESC LIMIT 1",
        (content_hash, since, VERDICT_LOGIC_VERSION),
    ).fetchone()
    if exact or not content_hash.startswith("dhash:"):
        return exact
    target = int(content_hash.split(":", 1)[1], 16)
    rows = conn.execute(
        "SELECT * FROM web_checks WHERE content_hash LIKE 'dhash:%' AND created_at>=? AND cached=0"
        " AND verdict_logic=? ORDER BY id DESC LIMIT 200",
        (since, VERDICT_LOGIC_VERSION),
    ).fetchall()
    for r in rows:
        try:
            other = int(r["content_hash"].split(":", 1)[1], 16)
        except ValueError:
            continue
        if (target ^ other).bit_count() <= 4:
            return r
    return None


def analyze_web_submission(
    *,
    text: str | None = None,
    image_base64: str | None = None,
    vision_fn=None,
    news_fn=None,
) -> dict:
    """Analyze an uploaded image and/or text claim, store in `web_checks`, return result dict."""
    started = time.time()
    clean_text = (text or "").strip()
    has_image = bool((image_base64 or "").strip())
    if not has_image and len(normalize(clean_text).split()) < 3:
        raise TimpaError("Masukkan gambar berita atau teks klaim minimal 3 kata untuk diperiksa.", 400)

    input_kind = "image" if has_image else "text"
    image_file = None
    forensics = None
    jpeg_bytes = None

    if has_image:
        content_hash, image_file, jpeg_bytes, forensics = prepare_image(image_base64 or "")
    else:
        content_hash = hashlib.sha256(normalize(clean_text).encode("utf-8")).hexdigest()

    # Reuse recent identical check (saves Vision API credits!)
    with get_conn() as conn:
        cached = _cached_web_check(conn, content_hash)
        if cached:
            ms = round((time.time() - started) * 1000, 1)
            cur = conn.execute(
                "INSERT INTO web_checks (content_hash, input_kind, image_file, input_text,"
                " extracted_claim, claimed_outlet, verdict_label, confidence, summary_id,"
                " visual_signals, forensics, fact_check_id, match_score, same_claim,"
                " opposite_claim, news_evidence, vision_model, vision_raw, cached,"
                " verdict_logic, processing_ms, created_at, publish_token)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)",
                (content_hash, input_kind, cached["image_file"] or image_file,
                 clean_text or cached["input_text"], cached["extracted_claim"],
                 cached["claimed_outlet"], cached["verdict_label"], cached["confidence"],
                 cached["summary_id"], cached["visual_signals"], cached["forensics"],
                 cached["fact_check_id"], cached["match_score"], cached["same_claim"],
                 cached["opposite_claim"], cached["news_evidence"], cached["vision_model"],
                 cached["vision_raw"], VERDICT_LOGIC_VERSION, ms, time.time(),
                 secrets.token_urlsafe(16)),
            )
            row = conn.execute("SELECT * FROM web_checks WHERE id=?", (cur.lastrowid,)).fetchone()
            log("timpa.cache_hit", check_id=row["id"], kind=input_kind, label=row["verdict_label"])
            return _hydrate_row(conn, row)

    vision = None
    vision_model = None
    if has_image:
        call_vision = vision_fn or inspect_image_with_vision
        vision = call_vision(jpeg_bytes, clean_text)
        vision_model = vision.get("model") or config.settings.vision_model

    claim_text = (vision or {}).get("extracted_claim") or clean_text
    claimed_outlet = (vision or {}).get("claimed_outlet")

    # Local TurnBackHoax / CekFakta hybrid + NLI check
    fc_verdict = None
    if claim_text and len(normalize(claim_text).split()) >= 3:
        fc_verdict = classifier.classify(claim_text)

    # Free Google News Indonesia RSS cross-check
    search_q = (vision or {}).get("search_keywords") or " ".join(normalize(claim_text).split()[:7])
    if claimed_outlet and claimed_outlet.lower() not in search_q.lower():
        search_q = f"{claimed_outlet} {search_q}".strip()
    call_news = news_fn or search_google_news_id
    raw_news = call_news(search_q, 5) if search_q else []
    # The outlet name narrows the search to that outlet. When it is a social account
    # ("USS Feed") Google News has almost nothing: search again without it.
    if claimed_outlet and len(raw_news) < 3:
        plain_q = re.sub(re.escape(claimed_outlet), " ", search_q, flags=re.I)
        plain_q = re.sub(r"\s+", " ", plain_q).strip()
        if plain_q and plain_q != search_q:
            seen = {(n.get("title") or "").strip().lower() for n in raw_news}
            for n in call_news(plain_q, 5):
                if len(raw_news) >= 5:
                    break
                key = (n.get("title") or "").strip().lower()
                if key not in seen:
                    seen.add(key)
                    raw_news.append(n)
    news_eval = _evaluate_news_evidence(claim_text, claimed_outlet, raw_news)

    label, confidence, summary_id, visual_signals = fuse_verdict(
        claim_text, fc_verdict, vision, forensics, news_eval,
    )
    processing_ms = round((time.time() - started) * 1000, 1)

    fc_id = None
    if fc_verdict:
        if fc_verdict.fact_check:
            fc_id = fc_verdict.fact_check["id"]
        elif fc_verdict.possible_match:
            fc_id = fc_verdict.possible_match["id"]

    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO web_checks (content_hash, input_kind, image_file, input_text,"
            " extracted_claim, claimed_outlet, verdict_label, confidence, summary_id,"
            " visual_signals, forensics, fact_check_id, match_score, same_claim,"
            " opposite_claim, news_evidence, vision_model, vision_raw,"
            " prompt_tokens, completion_tokens, total_tokens, cost_usd, cached,"
            " verdict_logic, processing_ms, created_at, publish_token)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)",
            (
                content_hash, input_kind, image_file, clean_text or None,
                claim_text or None, claimed_outlet, label, round(confidence, 3), summary_id,
                json.dumps(visual_signals, ensure_ascii=False),
                json.dumps(forensics, ensure_ascii=False) if forensics else None,
                fc_id,
                fc_verdict.match_score if fc_verdict else None,
                fc_verdict.claim.entailment if (fc_verdict and fc_verdict.claim) else None,
                fc_verdict.claim.contradiction if (fc_verdict and fc_verdict.claim) else None,
                json.dumps(news_eval["items"], ensure_ascii=False),
                vision_model,
                json.dumps(vision, ensure_ascii=False) if vision else None,
                (vision or {}).get("prompt_tokens"),
                (vision or {}).get("completion_tokens"),
                (vision or {}).get("total_tokens"),
                (vision or {}).get("cost_usd"),
                VERDICT_LOGIC_VERSION,
                processing_ms,
                time.time(),
                secrets.token_urlsafe(16),
            ),
        )
        row = conn.execute("SELECT * FROM web_checks WHERE id=?", (cur.lastrowid,)).fetchone()
        log("timpa.checked", check_id=row["id"], kind=input_kind, label=label,
            model=vision_model, tokens=(vision or {}).get("total_tokens"), ms=processing_ms)
        return _hydrate_row(conn, row)


def request_publish(check_id: int, note: str | None = None, token: str | None = None) -> dict:
    """User opts in to submit a check result to the WhatsApp Channel review queue.
    Only the person who ran the check can: it needs the check's own publish token,
    which is returned with the result (check ids just count up, so anyone could
    guess them)."""
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM web_checks WHERE id=?", (check_id,)).fetchone()
        if not row:
            raise TimpaError("Data pengecekan tidak ditemukan.", 404)
        if not (token and row["publish_token"] and secrets.compare_digest(token, row["publish_token"])):
            raise TimpaError("Pengajuan tidak sah untuk hasil pengecekan ini.", 403)
        new_status = row["publish_status"] if row["publish_status"] == "published" else "pending"
        conn.execute(
            "UPDATE web_checks SET publish_requested=1, publish_status=?, publish_note=COALESCE(?, publish_note)"
            " WHERE id=?",
            (new_status, (note or "").strip()[:300] or None, check_id),
        )
        updated = conn.execute("SELECT * FROM web_checks WHERE id=?", (check_id,)).fetchone()
        log("timpa.publish_requested", check_id=check_id, status=new_status)
        return _hydrate_row(conn, updated)


def list_channel_queue(status: str = "pending", limit: int = 50) -> list[dict]:
    with get_conn() as conn:
        if status == "all":
            rows = conn.execute(
                "SELECT * FROM web_checks WHERE publish_requested=1 ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        elif status == "recent":
            rows = conn.execute(
                "SELECT * FROM web_checks ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM web_checks WHERE publish_status=? ORDER BY id DESC LIMIT ?",
                (status, limit),
            ).fetchall()
        return [_hydrate_row(conn, r) for r in rows]


def update_channel_status(check_id: int, status: str) -> dict:
    if status not in ("pending", "published", "dismissed"):
        raise TimpaError("Status tidak valid.", 400)
    now = time.time() if status == "published" else None
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM web_checks WHERE id=?", (check_id,)).fetchone()
        if not row:
            raise TimpaError("Data pengecekan tidak ditemukan.", 404)
        conn.execute(
            "UPDATE web_checks SET publish_status=?, published_at=COALESCE(?, published_at) WHERE id=?",
            (status, now, check_id),
        )
        updated = conn.execute("SELECT * FROM web_checks WHERE id=?", (check_id,)).fetchone()
        log("timpa.channel_status", check_id=check_id, status=status)
        return _hydrate_row(conn, updated)


def cleanup_old_uploads(private_ttl_s: float = 3600, finished_ttl_s: float = 7 * 86400) -> int:
    """Delete uploaded screenshots that no longer need to be kept on disk:
    - Private checks (publish_status='none') older than `private_ttl_s` (default 1h).
    - Published/dismissed checks older than `finished_ttl_s` (default 7d).
    Never deletes a file still referenced by an active `pending` Channel WA item.
    Returns the number of files deleted."""
    now = time.time()
    private_cutoff = now - private_ttl_s
    finished_cutoff = now - finished_ttl_s
    with get_conn() as conn:
        conn.execute(
            "UPDATE web_checks SET image_file=NULL"
            " WHERE image_file IS NOT NULL AND ("
            "   (publish_status='none' AND created_at < ?)"
            "   OR (publish_status IN ('published', 'dismissed') AND COALESCE(published_at, created_at) < ?)"
            " )",
            (private_cutoff, finished_cutoff),
        )
        still_used = {
            r[0] for r in conn.execute("SELECT DISTINCT image_file FROM web_checks WHERE image_file IS NOT NULL")
        }

    removed = 0
    up_dir = uploads_dir()
    for path in up_dir.glob("*.jpg"):
        if path.name not in still_used:
            try:
                path.unlink()
                removed += 1
            except OSError:
                pass
    if removed:
        log("timpa.uploads_cleaned", removed=removed)
    return removed
