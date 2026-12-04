# Anti-Timpa

Web-based Indonesian news screenshot & hoax checker paired with a manually curated
**WhatsApp Channel**, built especially to help older adults spot **berita timpaan**
(edited/meme news graphics) and **berita forge** (fabricated news).

Upload a news screenshot or paste a suspicious WhatsApp forward at `/` (or `/cek`) to
get a clear verdict (**TIMPAAN / FORGE / HOAKS / MENYESATKAN / PENIPUAN / BENAR /
BELUM TERVERIFIKASI**), visual warning signs, source links, Indonesian read-aloud, and
an optional button to submit the finding to the admin **Channel WA** queue.

**Try it live: [hoax.ferla.id](https://hoax.ferla.id)**

## How to use

The site is in Bahasa Indonesia and made for phones first. It opens in any browser
(Chrome, Safari, or straight from a link in WhatsApp): nothing to install, no account needed.

### Check a news picture someone sent you

1. In WhatsApp, open the picture and save it to your gallery (or take a screenshot of it).
2. Open [hoax.ferla.id](https://hoax.ferla.id). The **Cek gambar berita** tab is already selected.
3. Tap the big box **Pilih gambar atau tempel tangkapan layar** and choose the picture from
   your gallery (JPG, PNG or WEBP, up to 8 MB).
4. Optional: in **Catatan tambahan**, write where you got it, e.g. *"Dapat dari grup
   keluarga, katanya berita hari ini"*.
5. Tap **Periksa sekarang** and wait a few seconds.

### Check a forwarded message

1. In WhatsApp, press and hold the message, then tap **Salin** (Copy).
2. Open [hoax.ferla.id](https://hoax.ferla.id) and tap the **Cek teks pesan** tab.
3. Press and hold in the box **Tempel pesan yang ingin diperiksa**, then tap **Tempel**
   (Paste). The message needs at least 3 words.
4. Tap **Periksa sekarang**.

**On a computer** it works the same way; you can also drag the picture onto the box or
press `Ctrl+V` to paste a screenshot.

**Tip:** add the site to your home screen (Chrome: ⋮ menu → *Tambahkan ke layar utama*;
Safari: Share → *Add to Home Screen*) so it's one tap away next time.

### Read the result

| Verdict | Meaning | What to do |
|---|---|---|
| 🎭 **TIMPAAN** | A real-looking news graphic whose headline or photo was edited, or a meme that passes for news | Don't share it |
| 🚫 **FORGE** | News or a flyer made up from scratch; no real outlet published it | Don't share it |
| 🚫 **HOAKS** | Already ruled false by a fact-checker (TurnBackHoax.id, CekFakta.com) | Don't share it; open the fact-check link |
| ⚠️ **MENYESATKAN** | Partly true but misleading, or out of context | Don't share it as it is |
| 🚨 **PENIPUAN** | A known scam | Don't click links or send money or data |
| ✅ **BENAR** | Matches a fact-check or credible Indonesian news | Check the linked source before sharing |
| ❔ **BELUM TERVERIFIKASI** | Not enough evidence either way yet | Wait for official news before sharing |

Scroll down under the verdict for the explanation, the warning signs found in the picture,
links to the fact-check and related news, and these buttons:

- **Bacakan hasil**: reads the result aloud in Indonesian; handy if the text is hard to read.
- **Bagikan ke WhatsApp**: opens WhatsApp with the result ready to send back to the group
  or person who forwarded it. **Salin teks** copies it instead.
- **Ajukan ke Channel WA**: suggest the finding for the Anti-Timpa WhatsApp Channel.
  Results stay private unless you press this; the team reviews every submission before
  posting.

### Make it easier to read

Tap **Aksesibilitas** at the top of the page to set:

- **Ukuran huruf**: text size, 90% to 150%
- **Tema layar**: Otomatis, Terang (light) or Gelap (dark)
- **Font ramah disleksia**: the OpenDyslexic font
- **Kontras tinggi**: high contrast
- **Spasi baca lega**: more space between lines
- **Bacakan hasil otomatis**: read every result aloud automatically

**Kembalikan ke standar** resets everything. Your choices are remembered on that device.

### Good to know

- **The checker can be wrong.** It points out warning signs and sources; it doesn't replace
  official news or a fact-checker. When in doubt, don't share.
- **Privacy:** screenshots are analysed by an AI model (Gemini, via OpenRouter) and deleted
  from the server after 1 hour unless you submit them to the Channel. Text checks are
  matched on the server and searched on Google News.
- **Limits:** up to 20 checks per 15 minutes per visitor, and a daily cap on image checks
  to keep costs down. If you hit one, try again later; text checks keep working.
- **For a WhatsApp chatbot,** use MAFINDO's Kalimasada at 0859-2160-0500.

The **Admin console** link at the bottom of the page is for the Anti-Timpa team only
(it needs the admin password); see [Run locally](#run-locally).

## How it works

```
Visitor (/, /cek) ─► POST /api/public/check ─► timpa.analyze_web_submission
                                                 1. Image cache (64-bit dHash / SHA-256)
                                                 2. Local forensics (EXIF editing apps + ELA)
                                                 3. Vision AI (Gemini via OpenRouter)
                                                    -> extracts claim, outlet, visual flags
                                                 4. Local fact-check matcher (TurnBackHoax + CekFakta)
                                                    -> hybrid TF-IDF + mpnet + fp32 mDeBERTa NLI
                                                 5. Google News Indonesia RSS cross-check
                                                 6. Fused verdict + senior-friendly explanation

Visitor opt-in ("Ajukan ke Channel WA") ─► /dashboard#channel ─► team copies & posts to WA Channel
worker (every 60 min) ─► TurnBackHoax.id RSS + cekfakta.com JSON ─► fact_checks
worker (every 15 min) ─► cleanup_old_uploads() ─► removes expired private screenshots
```

| File | Role |
|---|---|
| `antihoax/app.py` | FastAPI web app: public `/cek` API, admin `/dashboard` API, `/api/uploads/*`, `/metrics` |
| `antihoax/timpa.py` | Anti-Timpa engine: EXIF/ELA forensics, OpenRouter Vision AI, Google News cross-check, Channel WA queue, upload cleanup |
| `antihoax/classifier.py` | Risk heuristics, similarity thresholds, and live fact-check matcher |
| `antihoax/matching.py` | TF-IDF / multilingual mpnet embedding / hybrid similarity indexes |
| `antihoax/claimcheck.py` | Local multilingual NLI (`mDeBERTa-v3`) same-claim check |
| `antihoax/ingest.py` | TurnBackHoax.id RSS + cekfakta.com JSON → `fact_checks` |
| `antihoax/backfill.py` | Older TurnBackHoax archive pages → `fact_checks` |
| `antihoax/worker.py` | Background loop: hourly feed ingest, model warmup, upload cleanup |
| `antihoax/metrics.py` | Console stats, timeseries, alerts, and Prometheus `/metrics` |
| `antihoax/evaluate.py` | Offline benchmark for matchers + NLI on `eval/` test sets |
| `antihoax/static/checker.html` | Public senior-friendly Anti-Timpa checker with **Aksesibilitas** menu |
| `antihoax/static/dashboard.html` | Password-protected admin console (**Monitor** + **Channel WA**) |

## Run locally

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

Patch two packages flagged by `pip-audit` (fastembed 0.9 pins `pillow<13` for image
models we don't use; pip will print an expected dependency warning):

```bash
.venv/Scripts/python -m pip install --upgrade "pillow>=13.0.0" "setuptools>=83.0.0"
```

Copy `.env.example` to `.env` and fill in your Vision API key and admin password:

```ini
VISION_BASE_URL=https://openrouter.ai/api/v1
VISION_API_KEY=<OpenRouter API key>
VISION_MODEL=google/gemini-4-hydrogen
VISION_DAILY_LIMIT=50
ADMIN_TOKEN=<admin password>
WA_CHANNEL_URL=<optional WhatsApp Channel link>
TRUST_PROXY=0   # set to 1 ONLY behind Caddy / nginx / Cloudflare
```

Start the app:

```bash
.venv/Scripts/python run.py
```

Open:
- **Public checker:** `http://localhost:8000` (or `/cek`) — image upload (drag/drop, gallery, or `Ctrl+V`), text paste, **Aksesibilitas** menu (text size stepper `90%–150%`, light/dark theme, OpenDyslexic font toggle, high contrast, relaxed spacing, auto Indonesian read-aloud), WhatsApp share button, and opt-in **Ajukan ke Channel WA**.
- **Admin console:** `http://localhost:8000/dashboard` (sign in with `ADMIN_TOKEN`):
  - **Monitor:** check volume, verdicts over time, response latency, Vision API calls/tokens/cost, recent checks (click for full drawer details), and fact-check source status.
  - **Channel WA:** visitor-submitted findings with thumbnail preview, ready-to-paste WhatsApp Channel post, and publish/dismiss controls.

Tests:

```bash
.venv/Scripts/python -m pytest -q
```

## Anti-Timpa verification & safety rules

1. **Image analysis:** Checks EXIF editing-app tags and JPEG Error Level Analysis (ELA) locally, then sends a resized (max 1024px) JPEG to the configured Gemini Vision model (`google/gemini-4-hydrogen` via OpenRouter by default) using compact flag codes expanded into consistent Indonesian phrasing.
2. **Fact-check matching:** Matches the extracted or pasted claim against stored TurnBackHoax.id + cekfakta.com articles using a 50/50 hybrid index (char 3–5-gram TF-IDF + `paraphrase-multilingual-mpnet-base-v2`) confirmed by bidirectional multilingual NLI (`mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`).
3. **Google News Indonesia cross-check:** Queries free Google News ID RSS to verify whether credible Indonesian outlets published the claim. Debunk headlines (`[SALAH] ...`, `"Cek Fakta: Hoaks ..."`) and fact-checker outlets never corroborate a claim as `BENAR`. A debunk whose headline, without its verdict words, states the same claim (claim check ≥ 85%, or a near-exact match when it is off) gives `HOAKS` when it comes from a fact-checker or from two different outlets; correction-style headlines (`"Video Ini Bukan ..."`) never count.
4. **Cost & abuse guardrails:**
   - **Perceptual cache (64-bit dHash, Hamming distance ≤ 4):** Re-uploads and WhatsApp re-compressed copies of the same screenshot reuse the cached result for **\$0**.
   - **Hard daily cap (`VISION_DAILY_LIMIT`):** Stops paid Vision calls once the daily cap is reached.
   - **Per-visitor rate limit:** 20 checks / 15 min per IP (`X-Forwarded-For` is ignored unless `TRUST_PROXY=1`).
   - **Publish token:** Channel WA opt-in requires the check's own `publish_token`, preventing ID guessing.
5. **Upload privacy & retention:**
   - `/api/uploads/{filename}` requires `ADMIN_TOKEN`, and public responses never expose internal filenames.
   - Automatic cleanup runs on startup and every 15 minutes: private screenshots (`publish_status='none'`) are deleted after **1 hour**, published/dismissed screenshots after **7 days**, while `pending` Channel WA items stay until handled.

## Local matcher benchmarks

Measure matcher + NLI accuracy on your database:

```bash
.venv/Scripts/python -m antihoax.evaluate --claim-check
```

Measured on 1,000 TurnBackHoax fact-checks (988 exact forwards, 55 paraphrases, 197 hidden hoaxes, 24 same-topic contrasts):

| Metric | Hybrid alone | Hybrid + NLI same-claim check |
|---|---|---|
| Exact forwards answered automatically | 98% | 96% |
| Paraphrases answered automatically | 56% | **82%** |
| Same-topic true statements called hoax | 8% | **0%** |
| Hidden hoaxes given a verdict | 4% | 5% (~1–2% truly wrong; rest sibling articles) |

## Fact-check sources & backfill

- **TurnBackHoax.id (MAFINDO):** RSS every hour (~10 latest) + `antihoax.backfill` for older archive pages (`python -m antihoax.backfill --pages 30`).
- **cekfakta.com (MAFINDO, AJI, AMSI + partner newsrooms):** JSON at `/api-index` every hour (~76 latest; duplicates with TurnBackHoax skipped by shared article ID).

## Deploy on Pelican (or VPS)

[deploy/pelican/egg-antihoax-bot.yaml](deploy/pelican/egg-antihoax-bot.yaml) packages the app, background worker, and SQLite DB for Pelican/Pterodactyl.

| Profile | Peak RAM | Recommended RAM | Disk | Notes |
|---|---|---|---|---|
| Default (`MATCHER=hybrid`, `CLAIM_CHECK=1`) | 3.5 GB | **5 GB** | **6 GB** | Full local embeddings + NLI + OpenRouter Vision |
| Medium (`CLAIM_CHECK=0`) | 2.0 GB | **3 GB** | **4 GB** | Hybrid retrieval + OpenRouter Vision |
| Lightweight (`MATCHER=tfidf`, `CLAIM_CHECK=0`) | 0.2 GB | **1 GB** | **2 GB** | Small VPS friendly; **OpenRouter Vision + Google News cross-check still work at full quality** |

Without Pelican, `python run.py` works anywhere (`SERVER_PORT`, `PORT`, or `8000`; `python run.py --prefetch` downloads local models; `python run.py --backfill 30` loads fact-checks). Put Caddy, nginx, or a Cloudflare Tunnel in front for HTTPS and set `TRUST_PROXY=1`.

## Fact-check films (optional, `video/`)

Short vertical 3D story films (1080×1920, ~40 s) built from story files such as
[video/stories/1042.json](video/stories/1042.json) using ElevenLabs narration
(`video/narrate.py`), Blender 5.x (`video/shots_blender.py`), and ffmpeg:

```bash
.venv/Scripts/python video/make_video.py video/stories/1042.json --stills 110,460,995 --scale 50
.venv/Scripts/python video/make_video.py video/stories/1042.json
```

## Keeping dependencies patched

```bash
.venv/Scripts/python -m pip install pip-audit
.venv/Scripts/python -m pip_audit
```

Last run (29 Nov 2026): clean on `opentelemetry-api>=1.45.2`, `pillow>=13.0.0`, and `setuptools>=84.2.1`.
