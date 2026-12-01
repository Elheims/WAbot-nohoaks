"""Narration and word timing for a story.

With ELEVENLABS_API_KEY set, the whole script is read in one request (so the
narrator keeps one natural flow across lines) through ElevenLabs'
text-to-speech "with-timestamps" endpoint, which returns the time of every
character. Those become word times, so cues and captions land on the spoken word.

Without a key it makes an animatic: silent audio with estimated word times, so
the visuals can be built and reviewed before any voice exists.

Sound effects come from ElevenLabs' sound-generation endpoint and are cached in
data/videos/sfx/ (one file per effect, reused by every video).
"""
import base64
import json
import os
import re
import wave
from pathlib import Path

import httpx

API = "https://api.elevenlabs.io/v1"
# Override with ELEVENLABS_VOICE_ID; pick an Indonesian narrator from the voice library.
DEFAULT_VOICE = "EXAVITQu4vr4xnSDxMaL"
MODEL = os.environ.get("ELEVENLABS_MODEL", "eleven_multilingual_v2")
LINE_GAP = 0.25          # pause inserted between lines in the animatic
WORDS_PER_SECOND = 2.7   # brisk explainer pace, for the animatic
LEAD_IN = 0.3

SFX_PROMPTS = {
    "whoosh": ("quick soft whoosh transition", 0.6),
    "pop": ("small cartoon pop, clean", 0.5),
    "ticks": ("rapid soft counter ticks, digital", 1.0),
    "riser": ("short tense riser, subtle", 1.2),
    "slice": ("knife slicing through soft ice cream block", 0.7),
    "ding": ("bright positive ding, single", 0.7),
    "stamp": ("heavy rubber stamp thud on paper", 0.6),
}


def key() -> str:
    return os.environ.get("ELEVENLABS_API_KEY", "").strip()


def words_of(text: str) -> list[str]:
    return text.split()


def match_word(word: str) -> str:
    return re.sub(r"[^\w-]", "", word).lower()


def _line_offsets(lines: list[dict]) -> tuple[str, list[tuple[int, int]]]:
    text, spans = "", []
    for line in lines:
        if text:
            text += " "
        spans.append((len(text), len(text) + len(line["say"])))
        text += line["say"]
    return text, spans


def eleven(story: dict, out: Path) -> dict:
    """One request for the whole script; returns {line_id: [{word, start, end}]}."""
    text, spans = _line_offsets(story["lines"])
    voice = story.get("voice_id") or os.environ.get("ELEVENLABS_VOICE_ID", DEFAULT_VOICE)
    r = httpx.post(f"{API}/text-to-speech/{voice}/with-timestamps", params={"output_format": "mp3_44100_128"},
                   headers={"xi-api-key": key()}, timeout=120,
                   json={"text": text, "model_id": MODEL,
                         "voice_settings": {"stability": 0.45, "similarity_boost": 0.8, "style": 0.25, "speed": 1.05}})
    if r.status_code != 200:
        raise SystemExit(f"ElevenLabs text-to-speech failed: HTTP {r.status_code} {r.text[:300]}")
    body = r.json()
    (out / "voice.mp3").write_bytes(base64.b64decode(body["audio_base64"]))
    a = body["alignment"]
    chars, starts, ends = a["characters"], a["character_start_times_seconds"], a["character_end_times_seconds"]
    timing = {}
    for line, (lo, hi) in zip(story["lines"], spans):
        words, cur = [], None
        for i in range(lo, min(hi, len(chars))):
            ch = chars[i]
            if ch.isspace():
                cur = None
                continue
            if cur is None:
                cur = {"word": "", "start": starts[i] + LEAD_IN, "end": ends[i] + LEAD_IN}
                words.append(cur)
            cur["word"] += ch
            cur["end"] = ends[i] + LEAD_IN
        timing[line["id"]] = words
    return timing


def animatic(story: dict, out: Path) -> dict:
    t, timing = LEAD_IN, {}
    for line in story["lines"]:
        words = []
        for w in words_of(line["say"]):
            d = max(0.18, len(w) / 6.2 / WORDS_PER_SECOND * 1.6)
            words.append({"word": w, "start": round(t, 3), "end": round(t + d, 3)})
            t += d + 0.04
        t += LINE_GAP + (0.25 if line["say"].endswith(".") else 0)
        timing[line["id"]] = words
    total = t + 0.8
    with wave.open(str(out / "voice.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"\0\0" * int(total * 24000))
    return timing


def sfx(name: str, cache: Path) -> Path | None:
    path = cache / f"{name}.mp3"
    if path.exists() or not key() or name not in SFX_PROMPTS:
        return path if path.exists() else None
    prompt, seconds = SFX_PROMPTS[name]
    r = httpx.post(f"{API}/sound-generation", headers={"xi-api-key": key()}, timeout=120,
                   json={"text": prompt, "duration_seconds": seconds, "prompt_influence": 0.6})
    if r.status_code != 200:
        print(f"Sound effect {name} failed: HTTP {r.status_code}")
        return None
    cache.mkdir(parents=True, exist_ok=True)
    path.write_bytes(r.content)
    return path


def narrate(story: dict, out: Path, timing: dict | None = None) -> dict:
    """Writes the voice file and returns the timeline: per line its words and
    start/end, per cue its time. With `timing` (word times from an earlier run with
    the same script and voice), nothing is spoken again: only the cues are re-placed."""
    use_voice = bool(key())
    if timing is None:
        timing = eleven(story, out) if use_voice else animatic(story, out)
    lines, cues = [], []
    for i, line in enumerate(story["lines"]):
        words = timing[line["id"]]
        start, end = words[0]["start"], words[-1]["end"]
        nxt = timing[story["lines"][i + 1]["id"]][0]["start"] if i + 1 < len(story["lines"]) else end + 1.2
        lines.append({"id": line["id"], "start": start, "end": end, "until": nxt, "words": words})
        for cue in line.get("cues", []) + [{"word": c["word"], "event": f"check{k}"}
                                           for k, c in enumerate(line["shot"].get("checks", []))]:
            hit = next((w for w in words if match_word(w["word"]) == match_word(cue["word"])), None)
            if hit is None:
                raise SystemExit(f"Cue word {cue['word']!r} is not in line {line['id']!r}.")
            cues.append({"line": line["id"], "time": hit["start"], **{k: v for k, v in cue.items() if k != "word"}})
    return {"voice": "voice.mp3" if use_voice else "voice.wav", "animatic": not use_voice,
            "duration": lines[-1]["until"], "lines": lines, "cues": cues}
