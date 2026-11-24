# How the anti-hoax WhatsApp bot works

Someone forwards a suspicious WhatsApp message to the bot. Within about half a second the
bot replies in Bahasa Indonesia, saying either that the claim has already been fact-checked
(with the verdict and the source link) or that it can't be verified yet and shouldn't be
shared. Messages it can't answer go to a human review queue, and every reviewed message
teaches the bot the answer for the next person.

This document explains the whole system: where messages come in, how they are processed
and classified, how replies go out, where the fact-checks come from, how people review and
monitor it, and how well it works. For setup commands see the [README](../README.md).

---

## 1. The big picture

```mermaid
flowchart TB
    U([WhatsApp user])
    subgraph web["Web app (app.py)"]
        WH[Webhook]
        CON[Console]
    end
    subgraph db["SQLite"]
        Q[("messages + jobs")]
        O[("outbox")]
        FC[("fact_checks + vectors")]
    end
    subgraph worker["Worker (worker.py)"]
        P[Pipeline] --> C[Classifier]
        C --> M["Matcher: similar?"]
        C --> N["Claim check: same claim?"]
    end
    subgraph sources["Fact-check sources"]
        S1[TurnBackHoax.id]
        S2[cekfakta.com]
        R[Reviewers]
    end
    U -->|1 message| WH
    WH -->|2 store + queue| Q
    Q -->|3 job| P
    P -->|4 reply| O
    O -->|5 send| U
    M --- FC
    N --- FC
    S1 --> FC
    S2 --> FC
    R --> FC
    CON -.-> Q
```

Four ideas shape everything else:

1. **No source, no verdict.** The bot never decides on its own that something is true or
   false. It only passes on verdicts that a fact-checker (TurnBackHoax, a newsroom, or your
   reviewers) has already published, with the link.
2. **Receive fast, think later.** The webhook only stores the message and answers WhatsApp
   immediately; the slow work happens in a worker, so a burst of forwards never times out.
3. **Find, then confirm.** First find the most similar fact-checks, then confirm with a
   second model that the message really makes the *same claim* before giving a verdict.
4. **Humans close the gap.** What the bot can't confirm goes to a review queue, ranked by
   how many people sent it. A reviewed message becomes a new fact-check.

| Part | File | Job |
|---|---|---|
| Web app | `antihoax/app.py` | WhatsApp webhook, console API, metrics |
| WhatsApp | `antihoax/whatsapp.py` | Parse incoming payloads, check signatures, send replies |
| Queue | `antihoax/jobs.py` | Durable job queue in SQLite, retries |
| Worker | `antihoax/worker.py` | Runs jobs, sends replies, schedules ingestion |
| Pipeline | `antihoax/pipeline.py` | One message → kind → cache → verdict → reply |
| Classifier | `antihoax/classifier.py` | Decision rules, risk score |
| Matcher | `antihoax/matching.py` | "Which fact-checks is this similar to?" |
| Claim check | `antihoax/claimcheck.py` | "Does it make the same claim?" |
| Replies | `antihoax/replies.py` | Reply texts |
| Sources | `antihoax/ingest.py`, `antihoax/backfill.py` | Fact-checks in |
| Measurement | `antihoax/evaluate.py`, `eval/` | How well matching works |
| Console | `antihoax/static/dashboard.html` | Monitor, Review, Simulator |

---

## 2. The life of one message

### 2.1 Receiving (webhook)

WhatsApp (Meta's Cloud API) sends each incoming message as an HTTPS `POST /webhook`.
The web app:

1. **Checks the signature.** Meta signs every request with your app secret
   (`X-Hub-Signature-256`). Requests without a valid signature are rejected, so nobody
   else can inject fake messages.
2. **Removes duplicates.** Meta retries a webhook if it doesn't get a quick answer, so the
   same message can arrive twice. Each WhatsApp message id is stored once; repeats are ignored.
3. **Stores and queues.** The message goes into `messages` (the phone number is stored
   only as a salted hash) and a job goes into `jobs`. The raw number is kept only on the
   job, long enough to send the reply, then wiped.
4. **Answers 200 immediately.** No classification happens here.

The same endpoint also receives delivery receipts (sent, delivered, read, failed) for the
bot's own replies; they're recorded on the outbox row so the console can show them.

In test mode (`WA_MODE=fake`) the console's Simulator builds the same payload and sends it
through the same path, so testing exercises the real code.

### 2.2 Processing (worker)

The worker loops: claim the oldest pending job, run the pipeline, put the reply in the
outbox, mark the job done, send what's in the outbox.

- A job that fails is retried with growing delays (2 s, 4 s), then marked failed after 3
  attempts. Jobs left "running" by a crashed worker are put back after 5 minutes.
- A reply that can't be sent stays in the outbox and is retried, up to 5 times.
- The worker also refreshes the fact-check sources every 60 minutes and loads both models
  at start-up, so the first user doesn't wait for them.

In development the worker runs inside the web process; in production you run it
separately (`python -m antihoax.worker`) and can run several.

### 2.3 The pipeline

`pipeline.process_message` decides what kind of message it is before any classification:

| Message | What happens |
|---|---|
| Voice note, sticker, location… | "I can only check text for now" (image and video captions are checked as text) |
| Empty, under 3 words, or a greeting ("halo", "p", "makasih") | Help text explaining the bot |
| "menu", "bantuan", "help" | Help text |
| 👍 / 👎 | Recorded as feedback on that person's last answer |
| Anything else | Treated as a **claim** and checked |

For a claim:

1. **Cache.** The text is normalised (lower-case, links and punctuation removed) and hashed.
   If the same text was answered in the last 24 hours, by this running instance, since the
   last new fact-check arrived, that answer is reused. Viral hoaxes arrive hundreds of
   times, so this saves work and keeps answers consistent.
2. **Classify** (section 3).
3. **Write the reply** (section 6) and store the verdict with all its scores.

---

## 3. How the bot decides

### 3.1 Step one: find similar fact-checks

The matcher compares the message with every stored fact-check and returns the two most
similar, each with a similarity score from 0 to 1. The default **hybrid** matcher averages
two different kinds of similarity:

- **Letter patterns (TF-IDF).** Both texts are cut into overlapping 3–5 letter chunks
  ("meny", "enye", "nyem"…). Rare chunks count more than common ones. This copes well with
  Indonesian word forms and typos (*menyembuhkan* / *sembuhkan* / *sembuhin* share most
  chunks) and is very good at recognising a forwarded text that reuses the original wording.
- **Meaning (sentence embeddings).** A multilingual model
  (`paraphrase-multilingual-mpnet-base-v2`, run locally) turns each text into a list of 768
  numbers so that sentences with similar meaning end up close together, even with no words
  in common ("WEF mau masukin vaksin ke air minum" ↔ "WEF mau campurkan vaksin ke pasokan
  air dunia").

Each fact-check is stored as two meaning-vectors: its **title** (the clean claim, e.g.
"Vaksin HPV Bikin Anak Laki-Laki Impoten") and its **quoted viral text** (the message people
actually forwarded, taken from the article's *Narasi* section). A message is compared with
whichever is closer. Vectors are computed once and stored in `fact_check_vectors`.

Why both halves: letter patterns alone miss retold claims; meaning alone rates any
statement on the same *topic* as very similar ("Vaksin HPV mencegah kanker serviks" scored
0.85 against the "impoten" hoax). The mix ranks the right fact-check first for 95% of
paraphrased hoaxes.

### 3.2 Step two: confirm it's the same claim

Similarity can't tell these apart:

- "Parkir mobil di Jakarta jadi Rp60.000" — *the hoax, retold*
- "Tarif parkir motor di Jakarta tetap Rp2.000" — *same topic, true*

So the bot runs a second model on the top two matches: a **natural-language inference
(NLI)** model (`mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, trained on 27 languages
including Indonesian, run locally). Given two sentences, NLI answers: does the first imply
the second (**same claim**), contradict it (**opposite claim**), or neither?

- It checks **both directions** and keeps the stronger answer. A short retelling
  ("honda cabut dari indonesia") is often only recognisable from the claim's side.
- It compares with the fact-check's title and, if the article quotes the viral text, with
  that too.
- Newsroom titles sometimes state the correction instead of the claim ("Video Ini *Bukan*
  Penangkapan Nusron Wahid"). For those, only the quoted viral text is used.

The check takes 0.1–0.6 seconds and is the main reason a reply takes ~0.2–0.7 s.

### 3.3 The decision rules

```mermaid
flowchart TD
    A[Claim message] --> B{"Top-2 matches with<br/>similarity ≥ 0.45"}
    B -->|"NLI: same claim ≥ 90%"| V1["VERDICT<br/>the fact-check's label<br/>(memuat klaim…)"]
    B -->|not confirmed| D{"Top match similarity ≥ 0.61<br/>and not the opposite claim?"}
    D -->|yes| V2["VERDICT<br/>(mirip dengan… compare yourself)"]
    D -->|no| E{"Opposite claim ≥ 90%?"}
    E -->|yes| X1["UNVERIFIED<br/>fact-check shown as related<br/>review if similarity ≥ 0.49"]
    E -->|no| F{"Similarity ≥ 0.49?"}
    F -->|yes| X2["UNVERIFIED<br/>(mungkin terkait + link)<br/>review queue"]
    F -->|no| X3["UNVERIFIED<br/>hoax signals listed<br/>review if risk ≥ 40%"]
```

| Situation | Reply | Review queue? |
|---|---|---|
| A match is confirmed as the same claim | The fact-check's verdict, firm wording | Only if the label is "Terkait" |
| Very similar (≥ 0.61) and not the opposite claim | The verdict, "mirip dengan… bandingkan isinya" | No |
| Says the opposite of a fact-checked claim | Unverified; the fact-check shown as related reading | Yes, if similarity ≥ 0.49 |
| Similar (≥ 0.49) but not confirmed | Unverified, "mungkin terkait" with the link | Yes |
| Nothing similar | Unverified, with any hoax signals listed | Yes, if the risk score ≥ 40% |

Two cases deserve explaining:

- **The 0.61 shortcut.** A long forward compared with a short headline-style title usually
  reads as "neither" to the NLI model, even when it is exactly the viral text. Very similar
  messages therefore get the verdict unless the model says they state the **opposite**.
- **"Opposite" is not proof of truth.** "MK tetap 40 tahun" contradicts the "MK ubah jadi
  33 tahun" hoax and is true, but "Purbaya *resmi* jadi Ketua KPK" contradicts "Purbaya
  *digadang* jadi Ketua KPK" and is still a hoax. So "opposite" blocks a verdict but still
  goes to a human.

All cutoffs can be changed in `.env` (`CLAIM_FLOOR`, `CLAIM_SAME_MIN`, `CLAIM_BYPASS`,
`MATCH_WEAK`); the defaults come from the evaluation in section 9.

### 3.4 The hoax-style risk score

Separately, simple rules score how much a message *looks* like a hoax:

| Signal | Adds |
|---|---|
| Asks to share ("sebarkan", "viralkan", "teruskan"…) | 25% |
| WhatsApp's "forwarded many times" flag | 20% |
| Claims information is hidden ("rahasia", "media diam"…) | 15% |
| Lots of capital letters | 15% |
| Urgent tone ("awas", "segera", "darurat"…) | 10% |
| Health or cure claim | 10% |
| Prize, free stuff, "klik link" | 10% |
| Three or more exclamation marks | 10% |
| Ordinary forwarded message | 5% |

This score **never decides a verdict**. It only lists warning signs in the reply and decides
whether an unmatched message is worth a reviewer's time.

---

## 4. Where the fact-checks come from

| Source | What it adds | How |
|---|---|---|
| **TurnBackHoax.id** (MAFINDO) | MAFINDO's own fact-checks; titles state the hoax claim (`[SALAH] …`) | RSS feed every hour (latest ~10) and `antihoax.backfill` for the archive |
| **cekfakta.com** (MAFINDO, AJI, AMSI) | The same database plus partner newsrooms such as Liputan6 and tirto.id | Its public JSON list (`/api-index`, latest ~76) every hour |
| **Your reviewers** | Answers to messages no one had checked yet | Saved from the Review tab |

The database currently holds about 1,000 TurnBackHoax articles (February–October 2026),
plus cekfakta.com and reviewer entries.

- **Backfill.** TurnBackHoax lists its archive at `/articles?page=N` (~1,500 pages). The
  backfill walks those pages one request every 1.5 seconds, reads each article's sections
  (Narasi = the viral text, Kesimpulan, Penjelasan, verdict), and backs off when the site
  is busy. It skips articles already stored, so it can be resumed (`--start 101`).
- **No duplicates.** Both sites share article ids, so cekfakta.com items already stored from
  TurnBackHoax are skipped.
- **Cleaning.** Newsroom titles lead with the verdict ("Hoaks Link BSU…", "Tidak Benar …");
  that prefix is removed so the title is the claim itself.

Source labels are mapped to the bot's labels:

| Source label | Bot label |
|---|---|
| SALAH, HOAKS, DISINFORMASI, FITNAH | **HOAKS** |
| MISINFORMASI, MENYESATKAN, PARODI, SATIR, BELUM TERBUKTI; cekfakta "Misleading", "False Context", "Satire" | **MENYESATKAN** |
| PENIPUAN | **PENIPUAN** |
| BENAR; cekfakta "TRUE" | **BENAR** |
| anything else | **TERKAIT** (related; goes to review) |

When new fact-checks arrive, the matcher notices that the table changed, embeds only the
new ones, and the cache stops reusing answers given before they arrived.

---

## 5. The human review loop

```mermaid
flowchart LR
    Q[Message the bot<br/>couldn't confirm] --> RQ[Review queue<br/>most-forwarded first]
    RQ --> REV[Reviewer compares<br/>message vs closest fact-check]
    REV -->|verdict + source link| NEW[(New fact-check<br/>source = reviewer)]
    NEW --> NEXT[Next person who sends it<br/>gets an answer automatically]
```

The Review tab shows each message next to its closest fact-check, with the similarity bar,
the claim-check result ("same claim 95% sure", "says the opposite"), the hoax signals, and
how many different people sent it. The queue is sorted by that count, so the rumours
spreading fastest come first.

The reviewer picks a verdict and pastes the source link. Keyboard shortcuts: `J`/`K` to move,
`1`–`5` to pick, `F` to copy the matched fact-check's verdict and link when it's the same
claim, `Enter` to save. A saved verdict with a link becomes a new fact-check, so the queue
also slowly teaches the bot.

---

## 6. The replies

Replies use WhatsApp formatting (`*bold*`, `_italic_`) and end with an invitation to rate
the answer 👍 or 👎.

**Confirmed same claim:**

> 🚫 **HOAKS**
>
> Pesan ini memuat klaim yang dinyatakan **HOAKS** oleh pencek fakta:
> **"Daun Kenikir Mampu Sembuhkan Kanker"**
>
> Beredar gambar dari akun Threads … yang menampilkan klaim jika mengonsumsi daun kenikir
> bisa menyembuhkan penyakit kanker…
>
> 🔗 Sumber: https://turnbackhoax.id/articles/37262-…
> _Jangan disebarkan._

**Very similar but not confirmed:** the same, but "Pesan ini *mirip dengan* klaim…" and
"_Bandingkan isinya. Jika klaimnya sama, jangan disebarkan._"

**Nothing confirmed:**

> ❔ **BELUM TERVERIFIKASI**
>
> Saya belum menemukan cek fakta untuk pesan ini.
>
> Mungkin terkait: **"…"** 🔗 …
>
> Pesan ini punya ciri yang sering muncul pada hoaks: ajakan menyebarkan, nada mendesak.
>
> 💡 Sebaiknya **jangan disebarkan dulu** sampai ada sumber resmi.
> Pesan ini sudah kami teruskan ke tim peninjau.

Labels and their headers: 🚫 HOAKS, ⚠️ MENYESATKAN, 🚨 PENIPUAN, ✅ BENAR,
📰 ADA CEK FAKTA TERKAIT, ❔ BELUM TERVERIFIKASI.

---

## 7. Monitoring

| Tool | Answers |
|---|---|
| **Structured logs** (one JSON line per event) | What happened to one message? Every line carries its WhatsApp id as `trace_id`: `webhook.queued → pipeline.verdict → job.done → outbox.sent` |
| **Console → Monitor** | Is it healthy? Messages, matched vs unverified, reply time, queue, failures, open reviews, helpful ratings; a chart of verdicts over time; recent messages with a full timeline per message |
| **Alerts** (top of Monitor) | What needs fixing? No fact-checks loaded, failed jobs, unsent replies, a stuck or growing queue, a review backlog, a failed source update |
| **`/metrics`** (Prometheus format) | The same numbers for Grafana or any monitoring system |
| **Console → Simulator** | Does it behave as expected? Chat as three test users and see each score |

Quality signals to watch: the unverified rate (are sources keeping up?), the review queue
size, 👎 ratings, and how often reviewers disagree with the bot.

---

## 8. Data stored

| Table | Holds |
|---|---|
| `messages` | Incoming messages; sender as a salted hash, never the raw number |
| `jobs` | The queue; the raw number only until the reply is queued |
| `outbox` | Replies to send, attempts, delivery status; the number wiped once sent |
| `verdicts` | Label, similarity, claim-check scores, risk, reply, timing, review decision |
| `fact_checks` | Fact-checks from all sources |
| `fact_check_vectors` | Meaning-vectors per fact-check (title and viral text) |
| `feedback` | 👍 / 👎 per verdict |
| `ingest_runs` | Each source update: fetched, new, errors |

SQLite stands in for Postgres (data) and Redis (queue) so the prototype runs with Python
alone; the tables map directly onto Postgres.

---

## 9. How well it works

`python -m antihoax.evaluate --claim-check` sends four kinds of test messages through the
bot's own rules, using the fact-checks in the database:

- **Exact forwards:** each article's quoted viral text, as people forward it.
- **Paraphrases:** 55 hand-written retellings in casual Indonesian (`eval/paraphrases.jsonl`).
- **Hidden hoaxes:** 20% of articles are removed from the index and their texts sent, to
  stand in for hoaxes nobody has checked yet.
- **Contrast:** 24 messages on the same topic as a hoax but making a different, mostly true
  claim, plus everyday chatter (`eval/contrast.jsonl`).

Results on 1,000 fact-checks:

| | Similarity only | With the claim check (current) |
|---|---|---|
| Exact forwards answered automatically | 98% | 96% |
| Paraphrases answered automatically | 56% | **82%** |
| Paraphrases answered or sent to review with the right match | 87% | **91%** |
| Same-topic true statements called hoaxes | 8% | **0%** |
| Hidden hoaxes given a verdict | 4% | 5%* |
| Non-matching messages sent to review | 27% | 27% |

\* Mostly the same claim from a sibling article (TurnBackHoax re-checks recurring hoaxes and
scam templates); about 1–2% were truly wrong when inspected.

How much to trust these numbers: the improvement on paraphrases is clearly real, but the
hand-written sets are small, the cutoffs were tuned on the same data, and real WhatsApp
messages are messier (typos, mixed languages, several claims in one broadcast). Reviewed
real messages are the best way to grow the test sets.

---

## 10. Privacy and security

- Phone numbers are stored only as salted hashes; raw numbers live only as long as it takes
  to reply.
- Both models run on your own server: message text is never sent to an outside AI service.
- WhatsApp requests are verified by signature; the console API and metrics require an admin
  token whenever the server is reachable from the internet.
- Everything fetched from fact-check sites is treated as text, never run as code.
- Dependencies are checked with `pip-audit` (clean as of 21 October 2026).

---

## 11. Limits and next steps

- **Text only.** Images (OCR), links (fetch the article) and voice notes (speech-to-text)
  are the next inputs to add.
- **The claim-check model is small.** It handles clear cases well but is weakest on long,
  multi-statement forwards about related news, which is why it needs 90% confidence. An LLM
  could replace it at a cost per message and with messages leaving the server.
- **Coverage depends on sources.** A brand-new hoax is always "unverified" until someone
  checks it. MAFINDO's API (key required) would give the full archive.
- **The risk score is keyword rules.** A fine-tuned IndoBERT model could replace it once
  enough reviewed data exists.
- **Evaluation:** group duplicate articles, split tuning and reporting data, and add real
  reviewed messages.
- **Production:** Postgres + Redis, separate workers, HTTPS hosting, and a WhatsApp Business
  number.

---

## Glossary

| Term | Meaning |
|---|---|
| **Fact-check** | An article by a fact-checker (TurnBackHoax, Liputan6…) that rules on one claim, with sources |
| **Claim** | One statement that can be true or false ("BMKG: tidak ada hujan sepanjang 2027") |
| **Similarity** | 0–1 score for how alike two texts are |
| **TF-IDF** | Similarity from shared letter chunks, weighting rare chunks more |
| **Embedding** | A list of numbers representing a text's meaning; close numbers ≈ similar meaning |
| **NLI** | Natural-language inference: does sentence A imply, contradict, or neither, sentence B |
| **Verdict** | The label the bot replies with: HOAKS, MENYESATKAN, PENIPUAN, BENAR, TERKAIT, or BELUM TERVERIFIKASI |
| **Backfill** | Loading older fact-checks from a site's archive |
| **Webhook** | The URL WhatsApp calls when a message arrives |
| **Outbox** | Replies waiting to be sent, kept until delivered |
