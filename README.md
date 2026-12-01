# Anti-Timpa (web checker & anti-hoax prototype)

Upload a news screenshot or paste a suspicious WhatsApp forward on the public web
checker (`/` or `/cek`) to see whether the image looks edited (**TIMPAAN**), made up
(**FORGE**), or already fact-checked (**HOAKS / MENYESATKAN / PENIPUAN / BENAR**), with
sources and an opt-in queue to share warnings on your **WhatsApp Channel**.

> **Status (1 Dec 2026):** Meta's business verification blocked the WhatsApp Cloud API,
> and an unofficial WhatsApp Web link got the test number restricted, so the project
> now runs as the **Anti-Timpa web checker** paired with a **manually curated WhatsApp
> Channel** (managed from `/dashboard#channel`). The WhatsApp Cloud API bot code stays
> in the repo as a prototype, and the sample film in `video/stories/1042.json` still
> credits MAFINDO's Kalimasada (`+62 859-2160-0500`) on its closing card.

## How it works

For the full explanation (message flow, decision rules, sources, review loop, monitoring,
evaluation and limits) see **[docs/how-it-works.md](docs/how-it-works.md)**. Short version:

```
WhatsApp ─► POST /webhook ─► jobs table (queue) ─► worker ─► outbox ─► WhatsApp
            verify signature     durable,            │        retries,
            dedupe by msg id     retried             │        delivery status
            return 200 fast                          ▼
                                      pipeline.process_message
                                        1. kind: greeting / help / feedback / claim
                                        2. verdict cache (same text seen recently?)
                                        3. classifier
                                           A. match against fact_checks (hybrid)
                                           C. hoax-style risk score (heuristics)
                                        4. reply text (Bahasa Indonesia)

worker (every 60 min) ─► TurnBackHoax.id RSS ─► fact_checks
reviewer (dashboard)  ─► decision + source URL ─► fact_checks
```

Rule: **no source, no verdict.** Without a matching fact-check the bot says
BELUM TERVERIFIKASI, and if the message looks hoax-like it is sent to the
review queue.

| File | Role |
|---|---|
| `antihoax/app.py` | FastAPI: webhook, dev simulator, dashboard API, `/metrics` |
| `antihoax/whatsapp.py` | Cloud API payload parsing, signature check, sending |
| `antihoax/jobs.py` | Queue on SQLite (enqueue/claim/retry with backoff) |
| `antihoax/worker.py` | Runs jobs, flushes outbox, schedules ingestion |
| `antihoax/pipeline.py` | One message → verdict → reply text |
| `antihoax/classifier.py` | Risk score, decision thresholds, live matcher |
| `antihoax/matching.py` | TF-IDF / embedding / hybrid similarity indexes |
| `antihoax/claimcheck.py` | NLI same-claim check on the top matches |
| `antihoax/evaluate.py` | Measures the matchers on `eval/` test sets |
| `antihoax/backfill.py` | Older TurnBackHoax articles → `fact_checks` |
| `antihoax/replies.py` | Reply templates |
| `antihoax/ingest.py` | TurnBackHoax RSS + cekfakta.com JSON → `fact_checks` |
| `antihoax/metrics.py` | Health/quality metrics (WhatsApp + web checks + vision usage) |
| `antihoax/timpa.py` | Anti-Timpa engine: image forensics, Vision AI, Google News cross-check, Channel WA queue, upload cleanup |
| `antihoax/static/checker.html` | Public senior-friendly Anti-Timpa web checker (`/` and `/cek`) |
| `antihoax/static/dashboard.html` | Password-protected admin console (`/dashboard`: Monitor, Channel WA, Review, Simulator) |

SQLite stands in for Postgres + Redis so the prototype runs with only Python.

## Run locally

```bash
python -m venv .venv
```

```bash
.venv/Scripts/python -m pip install -r requirements.txt
```

Then patch two packages that `pip-audit` flags (October 2026). fastembed 0.9 pins
`pillow<13`, but it only uses Pillow for image models, which the bot doesn't use; text
embeddings and the claim check are tested on Pillow 13. pip will print a dependency
warning about this, which is expected:

```bash
.venv/Scripts/python -m pip install --upgrade "pillow>=13.0.0" "setuptools>=83.0.0"
```

```bash
.venv/Scripts/python run.py
```

Open http://localhost:8000 for the public **Anti-Timpa** web checker (image upload,
text paste, accessibility menu, Indonesian read-aloud, and Channel WA submission), and
http://localhost:8000/dashboard for the admin console. The worker ingests the
TurnBackHoax and cekfakta.com feeds on startup. The console has four views:

- **Monitor**: health numbers (WhatsApp + web checks), Vision API calls/tokens, alerts,
  verdicts over time, recent checks (click one for details), fact-check sources.
- **Channel WA**: findings visitors opted to share from `/cek`, with thumbnail preview,
  formatted WhatsApp Channel copy, and publish/dismiss controls.
- **Review**: messages the bot couldn't verify, ranked by how many people sent
  them, shown next to the closest fact-check. Keys: `J`/`K` move, `1`–`5` pick a
  verdict, `F` copies the fact-check's verdict and link, `Enter` saves.
- **Simulator**: chat with the bot as three test users (fake mode only).

(On macOS/Linux use `.venv/bin/python`.)

Tests:

```bash
.venv/Scripts/python -m pytest -q
```

## How matching works and how well

`MATCHER` in `.env` picks how a message is compared with stored fact-checks
([matching.py](antihoax/matching.py)):

| Matcher | Compares | Notes |
|---|---|---|
| `hybrid` (default) | letter patterns + meaning, 50/50 | `paraphrase-multilingual-mpnet-base-v2` via fastembed (ONNX, no PyTorch). ~1 GB, downloaded to `data/models` on first start; ~150 ms per message on CPU |
| `tfidf` | letter patterns (char 3–5-grams) | no model; good on forwarded text, weak on retold claims |
| `embedding` | meaning only | rates same-topic statements too high on its own |

Each fact-check is embedded twice, once for its title (the clean claim) and once for the
quoted viral text, and stored in `fact_check_vectors`, so new fact-checks are the only
ones embedded after an ingest.

Measure on your own data with:

```bash
.venv/Scripts/python -m antihoax.evaluate
```

It sends four kinds of messages through each matcher: exact viral texts, the hand-written
paraphrases in [eval/paraphrases.jsonl](eval/paraphrases.jsonl), hoaxes with no fact-check
(20% of articles hidden), and same-topic-but-different claims in
[eval/contrast.jsonl](eval/contrast.jsonl). Results on 1,000 TurnBackHoax fact-checks,
with cutoffs set so that about 5% of non-matching messages get a verdict:

| Matcher | Paraphrase: right fact-check ranked #1 | Paraphrase answered automatically | Paraphrase found (auto + suggested in review) | Exact forward answered automatically | Non-matches sent to review |
|---|---|---|---|---|---|
| tfidf | 93% | 36% | 85% | 86% | 33% |
| **hybrid (mpnet)** | 95% | **56%** | **87%** | **98%** | **27%** |

(On the first 300 fact-checks the small MiniLM model was also tried and was no better
than tfidf, so it isn't the default.)

Finding the right fact-check is nearly solved; the hard part is deciding whether the
message makes the **same claim**. "Tarif parkir motor tetap Rp2.000" scores 0.68 against
the "parkir jadi Rp60.000" hoax under every matcher, so no similarity cutoff can fix it.

### Same-claim check

[claimcheck.py](antihoax/claimcheck.py) reads the message next to its top two matches
with a multilingual NLI model (`mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, trained on
27 languages including Indonesian; local ONNX, ~1.1 GB, 130–600 ms per check). It
answers "does the message make this claim, the opposite claim, or neither?" in both
directions and keeps the stronger:

- **Same claim** (≥ 90%) on a match with similarity ≥ 0.45 → verdict, worded
  "Pesan ini memuat klaim yang dinyatakan HOAKS…".
- **Very similar** (≥ 0.61) and **not the opposite** → verdict, worded "mirip dengan…"
  (long forwards often read as neutral against a short headline-style title).
- **Opposite claim** (≥ 90%) → never a verdict; the fact-check is shown as related
  reading and, if similar enough, it goes to review. Opposite isn't proof of truth:
  "Purbaya *resmi* jadi Ketua KPK" contradicts the fact-checked "Purbaya *digadang* jadi
  Ketua KPK" and is still a hoax.
- Otherwise similar (≥ 0.49) → unverified + review queue with the match suggested.

```bash
.venv/Scripts/python -m antihoax.evaluate --claim-check
```

On 1,000 fact-checks (988 exact forwards, 55 paraphrases, 197 hidden hoaxes, 24 contrast):

| | Hybrid alone | Hybrid + same-claim check |
|---|---|---|
| Exact forwards answered automatically | 98% | 96% |
| Paraphrases answered automatically | 56% | **82%** |
| Paraphrases found (auto + review) | 87% | **91%** |
| Same-topic true statements called hoax | 8% | **0%** |
| Hidden hoaxes given a verdict | 4% | 5% (see below) |
| Non-matches sent to review | 27% | 27% |

Reading these numbers:
- "Hidden hoaxes given a verdict" counts as wrong whenever the matched article isn't the
  hidden one. TurnBackHoax re-checks the same hoax often (scam templates, "Gibran mundur"),
  so most of those verdicts are the *same claim* from a sibling article; on inspection
  about 1–2% are truly wrong. The evaluation doesn't group duplicate articles yet.
- The NLI model is weakest on **long, multi-statement forwards about related news**: it
  scored "Bandara Dubai lumpuh akibat serangan Iran" 0.98 "same" as "Jet tempur AS serang
  situs rudal Iran". That's why a claim needs 90% "same" (70% was enough on 300 fact-checks
  but not on 1,000).
- The full-precision model matters: the int8 version blurred paraphrase vs same-topic
  pairs badly.
- The hand-written sets are still small (55 paraphrases, 24 contrast), and the settings
  were tuned on the same data. Add real messages to `eval/` and re-run before changing cutoffs.

## Fact-check sources

| Source | What | How |
|---|---|---|
| TurnBackHoax.id (MAFINDO) | MAFINDO's own checks; titles state the hoax claim (`[SALAH] ...`) | RSS every hour (latest ~10) + `antihoax.backfill` for the archive |
| cekfakta.com (MAFINDO, AJI, AMSI) | Same database plus partner newsrooms: Liputan6, tirto.id, ... | JSON at `/api-index` every hour (latest ~76); ids shared with TurnBackHoax, so duplicates are skipped |
| Reviewers | Decisions saved in the Review tab | stored as `source='reviewer'` |

About half of cekfakta.com's recent items aren't on TurnBackHoax. Newsroom titles lead
with the verdict ("Hoaks Link BSU…", "Tidak Benar …"), which ingestion strips so the title
is the claim. Some state the correction instead ("Video Ini Bukan Penangkapan …"); for those
the same-claim check compares with the article's quoted viral text instead of the title.

Not used: the older Kaggle sets built from TurnBackHoax (e.g. ~10k hoaxes from 2015–2023)
are labelled hoax-vs-real *news articles*, useful for training a style classifier rather
than for matching messages. MAFINDO's own API (`yudistira.turnbackhoax.id/api/antihoax`)
needs a key; ask them for one before crawling the full archive.

## Load older fact-checks (backfill)

The RSS feed only has the latest ~10 fact-checks. TurnBackHoax.id lists its
whole archive (~1,500 pages, ~15,000 articles) at `/articles?page=N`, so
`antihoax.backfill` walks those pages and reads each article's sections
(Narasi = the viral text, Kesimpulan, Penjelasan, and the verdict):

```bash
.venv/Scripts/python -m antihoax.backfill --pages 30
```

`--start 31` continues from page 31, `--titles-only` stores just the title and
teaser from the list pages (about 10x fewer requests, weaker matching). It
waits 1.5 s between requests and backs off when the site is busy. It's a
volunteer-run non-profit, so keep it gentle. For the full archive, ask
MAFINDO for access to their API (`yudistira.turnbackhoax.id/api`, key required)
instead of crawling all 1,500 pages.

## Connect to real WhatsApp (Cloud API)

1. Create an app at developers.facebook.com → add the **WhatsApp** product.
   Note the test phone number ID, a temporary access token, and the app secret.
2. Create a file named `.env` in the project folder (Git ignores it) with:

   ```ini
   WA_MODE=cloud
   WA_ACCESS_TOKEN=<temporary access token>
   WA_PHONE_NUMBER_ID=<test phone number ID>
   WA_APP_SECRET=<app secret>
   WA_VERIFY_TOKEN=<any secret word, entered again in step 4>
   ADMIN_TOKEN=<long random value; the server will be reachable from the internet>
   PHONE_HASH_SALT=<long random value; set once and keep it>
   ```

   Every other setting (matcher, claim check, ingest interval, database path) has a
   default; [antihoax/config.py](antihoax/config.py) lists them all.
3. Expose the server, e.g. `ngrok http 8000`.
4. In the app's WhatsApp → Configuration, set the callback URL to
   `https://<ngrok-host>/webhook`, the verify token to your `WA_VERIFY_TOKEN`,
   and subscribe to the `messages` field.
5. Add your own number as a test recipient and message the test number.

Admin console: open `http://localhost:8000/dashboard` and enter `ADMIN_TOKEN` on the sign-in screen.

## Why not an unofficial WhatsApp link

We tried linking the bot to a normal WhatsApp account as a linked device (WhatsApp
Web, through the third-party neonize/whatsmeow library) for a one-time demo. It
worked (a forwarded hoax got a HOAKS reply in about 3 seconds), but within the hour
WhatsApp logged the device out, and the number was then restricted for several hours.
It breaks WhatsApp's terms, so the code was removed. Use the Cloud API above, or the
console's Simulator (`WA_MODE=fake`) for a demo.

## Anti-Timpa web checker

A public page at `/` (also `/cek`, [antihoax/static/checker.html](antihoax/static/checker.html))
where anyone uploads a news screenshot or pastes a claim, no WhatsApp needed.
[antihoax/timpa.py](antihoax/timpa.py) combines:

1. **The image**: editing apps in the file's metadata, a compression check (ELA) for
   pasted-in boxes, and a vision model that reads the headline and calls it *timpaan*
   (edited), *forge* (made up), a satire meme, or normal-looking.
2. **The fact-check matcher** above, on the claim read from the image or pasted.
3. **Google News Indonesia** (free RSS): did real outlets publish this headline?

Verdicts add TIMPAAN and FORGE to the usual labels. A news headline confirms a claim
(BENAR) only when a credible outlet states the same claim: the same-claim check must
agree, or, with `CLAIM_CHECK=0`, the headline must match nearly word for word. Debunk
headlines (`[SALAH] ...`, "Cek Fakta: Hoaks ...") and fact-checkers' own articles never
confirm a claim, since they repeat it to refute it; a matching one is mentioned in the
result as a reason to hold off.

In `.env`:

```ini
VISION_API_KEY=<OpenRouter or other OpenAI-compatible key>
VISION_MODEL=google/gemini-4-hydrogen      # default
VISION_DAILY_LIMIT=50                      # hard cap on paid vision calls per day
WA_CHANNEL_URL=<optional link shown on the page>
TRUST_PROXY=1                              # only behind nginx / ngrok / Cloudflare
```

Costs stay bounded: a result is reused for `VERDICT_CACHE_HOURS` (re-compressed copies
of the same screenshot included), vision calls stop at the daily limit, and each visitor
gets 20 checks per 15 minutes. The visitor is identified by their connection's address;
`X-Forwarded-For` is read only with `TRUST_PROXY=1`, and then only the last entry, the
one your proxy adds (anything before it is the visitor's to fake).

A visitor can ask for their result to be shared on the WhatsApp Channel. It needs the
result's own `publish_token`, returned with it, so nobody can queue other people's
checks by guessing ids. Requests land in the console's **Channel WA** queue, which
formats a ready-to-paste post; posting stays manual.

The public page includes an **Aksesibilitas** menu tailored for older readers (text
size, light/dark theme, high contrast, wider line/letter spacing, and automatic
Indonesian read-aloud), and the console tracks Vision API token usage and estimated
cost per check.

Uploaded screenshots (resized JPEGs in `data/uploads/`) are served only to signed-in
admins (`/api/uploads/{filename}` requires `ADMIN_TOKEN`, and `/api/public/check`
strips internal filenames). A background cleanup runs on startup and every 15 minutes
in the worker: private checks (`publish_status='none'`) are deleted from disk after
**1 hour**, and published/dismissed checks after **7 days**, while `pending` Channel
WA items stay until handled.

## Deploy on Pelican (or Pterodactyl)

The bot runs as one Pelican "server": a Docker container with the web app, the worker
and the SQLite database. [deploy/pelican/egg-antihoax-bot.yaml](deploy/pelican/egg-antihoax-bot.yaml)
is the egg for it, adapted from the official *Python generic* egg. Unlike that egg, it
installs packages once (instead of `pip install -U` on every start), downloads the models
during install, and marks the server online when uvicorn logs "Application startup complete".

**Resources** (measured on the running bot):

| | Default (hybrid + claim check) | `CLAIM_CHECK=0` | `MATCHER=tfidf`, `CLAIM_CHECK=0` |
|---|---|---|---|
| Measured peak memory | 3.5 GB | 2.0 GB | 0.2 GB |
| **Memory to allocate** | **5 GB** | 3 GB | 1 GB |
| **Disk to allocate** | **6 GB** (models 2.4 GB, packages 0.4 GB) | 4 GB | 2 GB |
| CPU | 2 cores or more | 2 cores | 1 core |
| Paraphrased hoaxes answered automatically | 82% | 56% | 36% |

The memory limit is a hard cap: a server set below the peak is killed when it loads
the models. The lighter settings save resources but answer far fewer retold hoaxes.

**Set up**

1. Put the project in a Git repository (GitHub, GitLab…). A private repo is fine.
2. In the Pelican admin panel: **Eggs → Import**, choose `egg-antihoax-bot.yaml`.
3. **Create a server** with that egg: the resources above, one port allocation, and the
   variables:
   - **Git Repo Address** (and **Git Username** + **Git Access Token** for a private repo);
   - **Admin Token** and **Phone Hash Salt**: long random values, required;
   - **WhatsApp Mode** `fake` to start; switch to `cloud` and fill in the four WhatsApp
     values when you connect a number;
   - **Backfill Pages**: TurnBackHoax pages to load during install (30 ≈ 300 fact-checks,
     about half an hour). Set 0 if you'll upload an existing database instead.
4. The install clones the repo, installs packages, downloads the models (~2.4 GB) and runs
   the backfill. Follow it in the server's console. Then **Start**.
5. Open `http://<node-address>:<port>/` for the public checker, and
   `http://<node-address>:<port>/dashboard` (sign in with **Admin Token**) for the console.

**HTTPS for WhatsApp.** Meta only calls an `https://` webhook with a valid certificate,
and a Pelican server is a plain `address:port`. Put a reverse proxy in front, on the node
or another machine, for example Caddy (it gets the certificate automatically):

```
bot.example.com {
    reverse_proxy 127.0.0.1:25565
}
```

(use your server's allocation port), or a Cloudflare Tunnel to the same address. Then use
`https://bot.example.com/webhook` as the callback URL in Meta's WhatsApp configuration.

**Bring your existing data (optional).** `data/` isn't in Git, so a new server starts with
an empty database. To keep your fact-checks, reviews and history, stop the server and
upload your `data/bot.db` to `data/` with the file manager or SFTP, then start it again.
Copying `data/models/` the same way saves the model download.

**Updating.** Set **Auto Update** to 1 to `git pull` and update packages on every start,
or click **Reinstall**, which keeps `data/`.

**Without Pelican.** The same entry point works anywhere: `python run.py` serves on
`SERVER_PORT`, `PORT` or 8000 (`--port` to choose), `python run.py --prefetch` downloads
the models, and `python run.py --backfill 30` loads fact-checks.

## Monitoring

- **Logs**: JSON lines on stdout; every line about a message carries
  `trace_id` (the WhatsApp message id): `webhook.queued → pipeline.verdict →
  job.done → outbox.sent`.
- **Metrics**: `GET /metrics` (Prometheus format; send
  `Authorization: Bearer <ADMIN_TOKEN>`): queue depth and age, failed jobs and
  sends, verdicts by label, cache hit rate, unverified rate, p95 latencies,
  feedback, open reviews, fact-check count.
- **Dashboard**: the same numbers plus recent messages, the review queue and
  ingestion runs.

## Fact-check films (work in progress)

Short vertical films (1080×1920, ~40 s) that tell a fact-check as a story: a hook, the
rumour acted out with 3D props, the twist, the result, the verdict. Each line of
narration gets its own shot, and things happen on the spoken word.

A film starts from a story file, e.g. [video/stories/1042.json](video/stories/1042.json):
the narration line by line (`say` is spoken, `show` is the caption), the shot for each
line, and cues (the word where a label pops, the knife cuts, the stamp lands, a sound
plays). Its `facts` list holds the fact-check's claims the story may use; every line
must trace back to one of them.

```bash
.venv/Scripts/python video/make_video.py video/stories/1042.json --stills 110,460,995 --scale 50
.venv/Scripts/python video/make_video.py video/stories/1042.json
```

1. **Narration** ([video/narrate.py](video/narrate.py)): ElevenLabs reads the whole script
   in one go and returns the time of every word. Set `ELEVENLABS_API_KEY` in `.env`, and
   optionally `ELEVENLABS_VOICE_ID` for an Indonesian narrator. Without a key you get an
   animatic: silent, with estimated timing, to review the visuals first. Sound effects are
   generated by ElevenLabs once and cached in `data/videos/sfx/`.
2. **Shots** ([video/shots_blender.py](video/shots_blender.py)): Blender, run in the
   background, builds a small studio set per line (backdrop, lights, props made in code)
   and renders every frame. `--stills` renders a few frames to check the look.
3. **Assembly**: ffmpeg burns in word-by-word captions (kept above the apps' buttons)
   and mixes the voice and effects into `data/videos/<id>/video.mp4`.

The last shot is a card pointing to a checker people can use themselves, read from the
story's `checker` field (name, number, who runs it); today that is Kalimasada by MAFINDO.

Narration uses ElevenLabs' free premade voice Brian (`voice_id` in the story file). The
Indonesian library voices need a paid plan; to switch, upgrade, put the voice's id in
`voice_id` and run the film again (the narration is re-made only when the script or
voice changes).

Rules: every shot is marked "Ilustrasi 3D", no real people are shown, and nothing
looks like evidence that doesn't exist. Watch the film and set `checked_by_a_person` to
`true` in the story file before posting. Needs Blender 5.x (set `BLENDER` if it isn't in
the default Windows folder) and ffmpeg; fonts are Bahnschrift and Segoe UI from Windows.

## Keeping dependencies patched

The bot is Python only (no PHP). Check installed packages against known vulnerabilities
now and then, and before deploying:

```bash
.venv/Scripts/python -m pip install pip-audit
```

```bash
.venv/Scripts/python -m pip_audit
```

Last run (29 Nov 2026): clean after upgrading opentelemetry-api 1.45.1 → 1.45.2
(CVE-2026-126360, pulled in by FastAPI). Earlier (21 Oct 2026): Pillow 12.3.0 → 13.0.0
(8 CVEs) and setuptools 79.0.1 → 84.2.1. When fastembed releases a version that allows
Pillow 13, drop the manual upgrade step above.

## Known limitations / next steps

1. **Same-claim check is a small model.** It handles clear cases well, but slang,
   sarcasm and multi-claim broadcasts are harder; an LLM could replace it
   (`NliChecker.check` is the one method to swap) at a cost per message and
   with messages leaving the server.
2. Images are handled on the web checker (Vision AI + forensics); WhatsApp stays text
   only. Next: article extraction for links and Whisper for voice notes.
3. Fact-check coverage comes from TurnBackHoax.id (~10 latest via RSS + archive
   backfill) and cekfakta.com (~76 latest via `/api-index`), plus Google News Indonesia
   RSS for cross-checking. Next: MAFINDO's Yudistira API and Google Fact Check Tools API.
4. Vectors live in SQLite and are compared in memory; fine for tens of thousands of
   fact-checks, move to pgvector with Postgres.
5. Risk heuristics → fine-tuned IndoBERT once reviewed data exists.
6. Labelled evaluation set (precision/recall per label) to tune thresholds.
7. Move to Postgres + Redis + Grafana/Langfuse via docker-compose.
