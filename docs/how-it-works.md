# How the Anti-Timpa checker works

Someone opens the Anti-Timpa website, uploads a screenshot of a news graphic or pastes a
suspicious WhatsApp forward, and gets a verdict in Bahasa Indonesia within a few seconds:
whether the image looks edited (**TIMPAAN**), made up (**FORGE**), already fact-checked
(**HOAKS**, **MENYESATKAN**, **PENIPUAN**, **BENAR**), or can't be verified yet. The page is
built for older readers: large text, read-aloud, and a plain explanation of the warning
signs. If they want, they can send the finding to the team, who post it on the WhatsApp
Channel.

This document explains the whole system: what happens to one check, how the verdict is
reached, where the fact-checks come from, how the team monitors it and publishes to the
Channel, what it costs, and how well the matching works. For setup commands see the
[README](../README.md).

---

## 1. The big picture

```mermaid
flowchart TB
    U([Visitor on /cek])
    subgraph web["Web app (app.py)"]
        API["POST /api/public/check"]
        CON["Admin console (/dashboard)"]
    end
    subgraph engine["Anti-Timpa engine (timpa.py)"]
        F[Local forensics: EXIF + ELA]
        V[Vision AI via OpenRouter]
        C[Local fact-check matcher + claim check]
        G[Google News Indonesia cross-check]
        FU[Fused verdict]
    end
    subgraph db["SQLite"]
        WC[("web_checks")]
        FC[("fact_checks + vectors")]
    end
    subgraph sources["Fact-check sources"]
        S1[TurnBackHoax.id]
        S2[cekfakta.com]
    end
    CH([WhatsApp Channel])
    U -->|screenshot or text| API
    API --> F --> V --> C --> G --> FU
    FU -->|verdict| U
    FU --> WC
    C --- FC
    S1 --> FC
    S2 --> FC
    U -.->|opt-in: Ajukan ke Channel WA| WC
    CON -.-> WC
    CON -.->|team copies the post| CH
```

Four ideas shape everything else:

1. **No source, no "true".** The checker only says **BENAR** when a credible Indonesian
   outlet published the same claim, and only says **HOAKS** when a fact-checker already
   ruled on it. Everything else is honestly **BELUM TERVERIFIKASI**.
2. **Look at the picture, not just the words.** Most "berita timpaan" are real news
   templates with the headline or photo swapped. A vision model reads the image for those
   signs; cheap local forensics back it up.
3. **Find, then confirm.** Matching a claim to a fact-check is a two-step job: find similar
   fact-checks, then confirm with a second model that the claim is really the *same*.
4. **Pay only once per screenshot.** Viral images arrive many times, re-compressed by
   WhatsApp. A perceptual hash recognises them, so a repeat costs nothing.

| Part | File | Job |
|---|---|---|
| Web app | `antihoax/app.py` | Public checker API, admin console API, uploads, metrics |
| Anti-Timpa engine | `antihoax/timpa.py` | Forensics, Vision AI, news cross-check, verdict, Channel queue, upload clean-up |
| Classifier | `antihoax/classifier.py` | Fact-check decision rules, hoax-style risk score |
| Matcher | `antihoax/matching.py` | "Which fact-checks is this similar to?" |
| Claim check | `antihoax/claimcheck.py` | "Does it make the same claim?" |
| Sources | `antihoax/ingest.py`, `antihoax/backfill.py` | Fact-checks in |
| Worker | `antihoax/worker.py` | Hourly ingest, model warm-up, upload clean-up |
| Metrics | `antihoax/metrics.py` | Console numbers, alerts, Prometheus `/metrics` |
| Measurement | `antihoax/evaluate.py`, `eval/` | How well matching works |
| Public page | `antihoax/static/checker.html` | Upload, result, read-aloud, Aksesibilitas menu |
| Console | `antihoax/static/dashboard.html` | Monitor and Channel WA tabs |

---

## 2. The life of one check

### 2.1 Sending it in

The visitor drops, picks or pastes (`Ctrl+V`) an image, or pastes text, on `/` or `/cek`.
The page sends it to `POST /api/public/check`. Before any work:

- **Rate limit.** Each visitor can run 20 checks per 15 minutes. The visitor is recognised
  by IP address; `X-Forwarded-For` is only trusted when `TRUST_PROXY=1`, so nobody can dodge
  the limit by faking that header.
- **Input checks.** Images up to 8 MB (JPG, PNG, WEBP); text needs at least 3 words.

### 2.2 The steps

`timpa.analyze_web_submission` runs these in order:

1. **Prepare the image.** Read the EXIF "software" tag (Photoshop, PicsArt, Canva, PixelLab,
   Snapseed, CapCut…), run Error Level Analysis, compute a 64-bit perceptual hash (dHash),
   and save a 1024 px JPEG copy.
2. **Cache.** If the same text, or an image whose hash differs by 4 bits or fewer, was
   checked in the last 24 hours (`VERDICT_CACHE_HOURS`), the earlier result is reused for $0.
3. **Vision AI** (images only). The 1024 px copy goes to the vision model (section 3.1),
   which returns the headline claim, the outlet it pretends to be, its judgement and the
   visual warning signs.
4. **Fact-check match.** The claim (read from the image, or the pasted text) is matched
   against stored TurnBackHoax and cekfakta.com articles (section 3.2).
5. **News cross-check.** Google News Indonesia is searched for the claim (section 3.3).
6. **Verdict.** All of it is combined into one label and a plain-language explanation
   (section 3.4), stored in `web_checks`, and returned.

A check with an image usually takes a few seconds, mostly waiting for the vision model.
Text-only checks skip it and take well under a second plus the news search.

### 2.3 What the visitor sees

The verdict with its colour and icon, the explanation, the warning signs found, links to
the matching fact-check and to related news, a WhatsApp share button, and Indonesian
read-aloud. The **Aksesibilitas** menu sets text size (90–150%), light or dark theme, high
contrast, relaxed spacing, the OpenDyslexic font, and automatic read-aloud.

Public responses never include the stored file name or the raw model output.

---

## 3. How the verdict is reached

### 3.1 Vision AI

The image goes to an OpenAI-compatible endpoint (OpenRouter by default, model
`google/gemini-4-hydrogen`) with a short Indonesian instruction asking for compact JSON:
the claim, the outlet, one judgement, a confidence, flag codes, a note of at most 15 words,
and 3–6 search keywords.

| Judgement | Meaning |
|---|---|
| `timpaan` | A real news graphic or screenshot with the headline or photo changed |
| `satire_meme` | A meme or parody that older readers could mistake for news |
| `forge` | A news item or flyer made up from scratch |
| `authentic` | Looks like a normal news graphic, no obvious edits |
| `uncertain` | Blurry, cropped, or not news |

Flag codes are expanded into fixed Indonesian sentences, so the wording stays consistent:
pasted face or meme element, text box over the original text, font mismatch with the
outlet's template, rough crop edges, unknown or imitation outlet logo, fake prize or aid
flyer, excessive capitals, satire, no source or date.

Asking for codes instead of sentences, with minimal reasoning, keeps each call cheap (see
section 6).

### 3.2 Fact-check matching

The claim is checked against the stored fact-checks in two steps.

**Find similar fact-checks.** The default **hybrid** matcher averages two kinds of
similarity:

- **Letter patterns (TF-IDF).** Both texts are cut into overlapping 3–5 letter chunks
  ("meny", "enye", "nyem"…), with rare chunks counting more. This copes well with
  Indonesian word forms and typos (*menyembuhkan* / *sembuhkan* / *sembuhin*) and is very
  good at recognising a forward that reuses the original wording.
- **Meaning (sentence embeddings).** A multilingual model
  (`paraphrase-multilingual-mpnet-base-v2`, run locally) turns each text into 768 numbers so
  that sentences with similar meaning end up close together, even with no words in common.

Each fact-check is stored as two meaning-vectors: its **title** (the clean claim) and its
**quoted viral text** (the *Narasi* section). A claim is compared with whichever is closer.

**Confirm it's the same claim.** Similarity can't tell these apart:

- "Parkir mobil di Jakarta jadi Rp60.000" (*the hoax, retold*)
- "Tarif parkir motor di Jakarta tetap Rp2.000" (*same topic, true*)

So a **natural-language inference (NLI)** model
(`mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, run locally) checks the top two matches in
both directions: does the claim say the same thing (**same claim**), the **opposite**, or
neither?

| Situation | Result |
|---|---|
| Confirmed as the same claim (≥ 90%) | The fact-check's label |
| Very similar (≥ 0.61) and not the opposite claim | The fact-check's label |
| Says the opposite of a fact-checked claim | No verdict; the article is shown as related |
| Similar (≥ 0.49) but not confirmed | No verdict; the article is shown as related |
| Nothing similar | No verdict |

"Opposite" never proves a claim true: it only blocks the fact-check's label. The cutoffs can
be changed in `.env` (`CLAIM_FLOOR`, `CLAIM_SAME_MIN`, `CLAIM_BYPASS`, `MATCH_WEAK`,
`MATCH_STRONG`); the defaults come from the evaluation in section 8. With `CLAIM_CHECK=0`
the NLI step is skipped to save memory.

Separately, simple rules score how much a text *looks* like a hoax (asks to share, urgent
tone, "media diam", lots of capitals, cure claims, prizes, many exclamation marks). This
score **never decides a verdict**; it only adds "Ciri yang perlu diwaspadai" to an
unverified result.

### 3.3 Google News Indonesia cross-check

The free Google News RSS search (Indonesian edition, no API key) is queried with the vision
model's keywords, or the first words of the text, plus the claimed outlet's name. Each
headline is marked credible when its publisher is on a list of Indonesian newsrooms (Kompas,
Detik, Tempo, Antara, Liputan6, Tirto, CNN Indonesia…).

A credible headline **corroborates** the claim only when it states the same claim:

- with the claim check on, the NLI model must say "same claim" at ≥ 85% and "opposite" below 50%;
- with it off, the headline and the claim must share at least 80% of the words of the longer one.

Sharing a few words is never enough. **Debunk headlines** (`[SALAH] …`, "Cek Fakta: Hoaks
…", "tidak benar", "dibantah"…) and fact-checker outlets never corroborate.

A debunk can instead **refute** the claim. Its verdict words are removed ("[Hoaks] Asap Rokok
Mampu Membunuh Virus Corona" → "Asap Rokok Mampu Membunuh Virus Corona"), and what is left
must state the same claim: "same claim" ≥ 85% and "opposite" below 50% with the claim check
on, or 80% of the words of the longer one with it off. A headline that states the
correction ("Video Ini Bukan …", "Vaksin Tidak Aman") never refutes, because the model reads
those badly and they may debunk the opposite of the visitor's claim. The claim counts as
**debunked** when a fact-checker refutes it, or two different outlets do. A debunk that only
looks related is kept and mentioned in the explanation.

If the outlet named on the image publishes a headline that the NLI model says states the
**opposite**, that is evidence the graphic was altered.

### 3.4 The fused verdict

`timpa.fuse_verdict` takes the first rule that applies:

```mermaid
flowchart TD
    A[Check] --> B{"Confirmed fact-check match?"}
    B -->|"yes, and the image looks edited<br/>(label HOAKS or MENYESATKAN)"| T1[TIMPAAN]
    B -->|yes| L["The fact-check's label<br/>HOAKS / MENYESATKAN / PENIPUAN / BENAR"]
    B -->|no| C{"Vision: timpaan or satire,<br/>confidence ≥ 0.55?"}
    C -->|yes| T2[TIMPAAN]
    C -->|no| D{"Claimed outlet published<br/>the opposite?"}
    D -->|yes| T3[TIMPAAN]
    D -->|no| E{"Vision: forge ≥ 0.55<br/>and no credible news?"}
    E -->|yes| FG[FORGE]
    E -->|no| DB{"Debunked: a fact-checker<br/>or two outlets refute it?"}
    DB -->|yes| HK["HOAKS<br/>+ who debunked it"]
    DB -->|no| N{"Credible news states<br/>the same claim?"}
    N -->|yes| BN[BENAR]
    N -->|no| U["BELUM TERVERIFIKASI<br/>+ related debunk, warning signs"]
```

The EXIF editing-app tag and a strong ELA hotspot are added to the warning signs shown to
the visitor. They **support** the vision model's reading but never decide a verdict on
their own: plenty of honest images pass through editing apps.

| Label | Shown as |
|---|---|
| TIMPAAN | 🎭 Berita timpaan (edited news graphic or misleading meme) |
| FORGE | 🚫 Berita palsu, dibuat-buat |
| HOAKS | 🚫 Hoaks, already fact-checked |
| MENYESATKAN | ⚠️ Misleading |
| PENIPUAN | 🚨 Scam |
| BENAR | ✅ Matches credible news or a fact-check |
| BELUM TERVERIFIKASI | ❔ Not enough evidence yet; don't share it until there is |

---

## 4. Where the fact-checks come from

| Source | What it adds | How |
|---|---|---|
| **TurnBackHoax.id** (MAFINDO) | MAFINDO's own fact-checks; titles state the hoax claim (`[SALAH] …`) | RSS feed every hour (latest ~10) and `antihoax.backfill` for the archive |
| **cekfakta.com** (MAFINDO, AJI, AMSI) | The same database plus partner newsrooms such as Liputan6 and tirto.id | Its public JSON list (`/api-index`, latest ~76) every hour |

- **Backfill.** TurnBackHoax lists its archive at `/articles?page=N`. The backfill walks those
  pages one request every 1.5 seconds, reads each article's sections (Narasi = the viral
  text, Kesimpulan, Penjelasan, verdict), and backs off when the site is busy. It skips
  articles already stored, so it can be resumed (`--start 101`).
- **No duplicates.** Both sites share article ids, so cekfakta.com items already stored from
  TurnBackHoax are skipped.
- **Cleaning.** Newsroom titles lead with the verdict ("Hoaks Link BSU…", "Tidak Benar …");
  that prefix is removed so the title is the claim itself.

| Source label | Checker label |
|---|---|
| SALAH, HOAKS, DISINFORMASI, FITNAH | **HOAKS** |
| MISINFORMASI, MENYESATKAN, PARODI, SATIR, BELUM TERBUKTI; cekfakta "Misleading", "False Context", "Satire" | **MENYESATKAN** |
| PENIPUAN | **PENIPUAN** |
| BENAR; cekfakta "TRUE" | **BENAR** |
| anything else | **TERKAIT** (related) |

When new fact-checks arrive, the matcher notices the table changed and embeds only the new
ones. The worker does this right after each ingest, so a visitor never waits for it.

---

## 5. The WhatsApp Channel and the console

```mermaid
flowchart LR
    V[Visitor gets a verdict] -->|"Ajukan ke Channel WA"<br/>+ publish token| Q[(Channel WA queue)]
    Q --> T[Team reviews in /dashboard]
    T -->|copy ready-made post| CH([WhatsApp Channel])
    T -->|mark published or dismissed| Q
```

**Opt-in.** Nothing is shared unless the visitor presses **Ajukan ke Channel WA**. Each
result comes with its own random `publish_token`; the opt-in must send it back, so nobody
can push other people's checks into the queue by guessing check numbers. Opt-ins are limited
to 10 per 15 minutes per visitor.

**Console** (`/dashboard`, signed in with `ADMIN_TOKEN`):

- **Monitor:** checks over time by verdict, response time, cache hits, Vision API calls,
  tokens and cost (today and in total), recent checks with full details, and the
  fact-check sources with a button to update them now.
- **Channel WA:** submitted findings with the screenshot, the verdict, and a ready-to-paste
  WhatsApp post (header, claim, result, warning signs, fact-check link, credible news). The
  team posts it to the Channel by hand and marks it **published** or **dismissed**.

There is no automatic posting: a person always reads a finding before it goes out.

---

## 6. Cost, limits and monitoring

Fact-check matching, the claim check and the forensics run locally for free; Google News RSS
is free. Only the vision call costs money, about **$0.008 per new screenshot** with the
default model.

| Guardrail | What it does |
|---|---|
| Perceptual cache | Repeats and re-compressed copies of a screenshot reuse the earlier result for $0 |
| `VISION_DAILY_LIMIT` (default 50) | No more paid calls once the day's limit is reached; visitors are told to try tomorrow |
| Per-visitor rate limit | 20 checks per 15 minutes |
| OpenRouter credit limit | Set on the key itself; a 402 "credit used up" is shown as a clear message |

| Tool | Answers |
|---|---|
| **Structured logs** (one JSON line per event) | What happened to one check? `timpa.checked`, `timpa.cache_hit`, `timpa.vision_error`, `timpa.publish_requested`… |
| **Console → Monitor** | Is it healthy and what does it cost? |
| **Alerts** (top of Monitor) | No fact-checks loaded, 10+ findings waiting for the Channel, a failed source update |
| **`/metrics`** (Prometheus format, admin token) | Checks by label, cache hit rate, unverified rate, latency, Channel queue, Vision calls and tokens |

---

## 7. Data stored

| Table | Holds |
|---|---|
| `web_checks` | Each check: input kind, text, extracted claim, outlet, verdict, explanation, warning signs, forensics, fact-check match, news evidence, model, tokens, cost, timing, Channel status, publish token |
| `fact_checks` | Fact-checks from TurnBackHoax and cekfakta.com |
| `fact_check_vectors` | Meaning-vectors per fact-check (title and viral text) |
| `ingest_runs` | Each source update: fetched, new, errors |

**Uploaded screenshots** are kept on disk under `data/uploads/` and are only served to the
admin console. The worker deletes them automatically:

- checks nobody submitted: after **1 hour**;
- published or dismissed findings: after **7 days**;
- findings still waiting in the Channel queue: kept until handled.

---

## 8. How well the matching works

`python -m antihoax.evaluate --claim-check` sends four kinds of test claims through the
fact-check matcher (section 3.2), using the fact-checks in the database:

- **Exact forwards:** each article's quoted viral text, as people forward it.
- **Paraphrases:** 55 hand-written retellings in casual Indonesian (`eval/paraphrases.jsonl`).
- **Hidden hoaxes:** 20% of articles are removed from the index and their texts sent, to
  stand in for hoaxes nobody has checked yet.
- **Contrast:** 24 claims on the same topic as a hoax but saying something different, mostly
  true, plus everyday chatter (`eval/contrast.jsonl`).

Results on 1,000 fact-checks:

| | Similarity only | With the claim check (current) |
|---|---|---|
| Exact forwards answered automatically | 98% | 96% |
| Paraphrases answered automatically | 56% | **82%** |
| Same-topic true statements called hoaxes | 8% | **0%** |
| Hidden hoaxes given a verdict | 4% | 5%* |

\* Mostly the same claim from a sibling article (TurnBackHoax re-checks recurring hoaxes and
scam templates); about 1–2% were truly wrong when inspected.

The hand-written sets are small and the cutoffs were tuned on the same data. There is no
benchmark yet for the vision step (TIMPAAN / FORGE); a set of known edited and genuine news
graphics would be the next thing to build.

---

## 9. Privacy and security

- Screenshots are sent to the vision provider (OpenRouter → Google) for analysis. Text-only
  checks never leave the server except as a Google News search query.
- Matching and the claim check run on your own server.
- Uploaded files are served only with the admin token, never by name to the public, and
  deleted on the schedule above.
- `ADMIN_TOKEN` protects the console API, uploads and `/metrics`. Set it before the server is
  reachable from the internet.
- Only trust `X-Forwarded-For` (`TRUST_PROXY=1`) behind your own reverse proxy.
- Everything fetched from fact-check and news sites is treated as text, never run as code.
- Dependencies are checked with `pip-audit` (clean as of 29 November 2026).

---

## 10. Limits and next steps

- **The vision model can be wrong.** It is confident on obvious edits and weaker on careful
  ones; a benchmark set of real and edited graphics is needed to measure it.
- **Coverage depends on sources.** A brand-new hoax stays "unverified" until someone checks
  it, or until credible news covers the topic.
- **Google News is a search, not an archive.** Results change over time and the RSS feed
  can be rate-limited; a failed search just means no news evidence.
- **The risk score is keyword rules.** A fine-tuned model could replace it once enough
  reviewed data exists.
- **For a WhatsApp chatbot,** point people to MAFINDO's Kalimasada (0859-2160-0500); this
  project focuses on the website and the Channel.

---

## Glossary

| Term | Meaning |
|---|---|
| **Berita timpaan** | A real-looking news graphic with the headline or photo changed |
| **Berita forge** | A news item or flyer made up from scratch |
| **Fact-check** | An article by a fact-checker (TurnBackHoax, Liputan6…) that rules on one claim, with sources |
| **Claim** | One statement that can be true or false |
| **EXIF** | Data saved inside an image file, sometimes including the app that last saved it |
| **ELA** | Error Level Analysis: re-saving a JPEG and looking for areas that change differently, a hint of pasted parts |
| **dHash** | A 64-bit fingerprint of how an image looks, so near-identical copies can be recognised |
| **Similarity** | 0–1 score for how alike two texts are |
| **TF-IDF** | Similarity from shared letter chunks, weighting rare chunks more |
| **Embedding** | A list of numbers representing a text's meaning; close numbers ≈ similar meaning |
| **NLI** | Natural-language inference: does sentence A imply, contradict, or neither, sentence B |
| **Publish token** | A random code returned with each result; only its holder can submit it to the Channel queue |
| **Backfill** | Loading older fact-checks from a site's archive |
