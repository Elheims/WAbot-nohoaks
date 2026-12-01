"""Turn a fact-check story into a short vertical film (1080x1920).

    .venv/Scripts/python video/make_video.py video/stories/1042.json --stills 40,200,900
    .venv/Scripts/python video/make_video.py video/stories/1042.json

A story file (video/stories/<id>.json) holds the narration line by line, the shot for
each line and the cues: words where something happens (a label pops, the knife cuts,
the stamp lands, a sound plays). Every fact in it must come from the published
fact-check; the file lists them under "facts" so a reviewer can check each line.

Steps, written to data/videos/<id>/:
  1. narration   ElevenLabs reads the whole script once and returns the time of every
                 word (needs ELEVENLABS_API_KEY). Without a key: an animatic, silent with
                 estimated timing, to review the visuals.
  2. shots       Blender builds one studio set per line and renders all frames
                 (video/shots_blender.py, run in the background).
  3. assembly    ffmpeg adds word-by-word captions, the voice and the sound effects.

Needs Blender (BLENDER env var or the default Windows install path) and ffmpeg.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from narrate import LEAD_IN, narrate, sfx  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FPS = 30
BLENDER = os.environ.get("BLENDER", r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
CHUNK = 4  # caption words on screen at once


def ass_time(t: float) -> str:
    t = max(0.0, t)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def caption_words(line: dict, timed: dict) -> list[tuple[str, float, float]]:
    """Words to show with their times. The shown text can differ from the spoken text
    (digits instead of words); then the shown words share the line's time evenly."""
    shown, spoken = line["show"].split(), timed["words"]
    if len(shown) == len(spoken):
        return [(s, w["start"], w["end"]) for s, w in zip(shown, spoken)]
    start, end = timed["start"], timed["end"]
    step = (end - start) / len(shown)
    return [(s, start + k * step, start + (k + 1) * step) for k, s in enumerate(shown)]


def captions(story: dict, timeline: dict, path: Path) -> None:
    head = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,Bahnschrift,78,&H00FFFFFF,&H00FFFFFF,&H00292014,&H00000000,-1,0,0,0,100,100,0,0,1,7,0,2,80,80,420,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    timed = {t["id"]: t for t in timeline["lines"]}
    for line in story["lines"]:
        if not line.get("show"):
            continue  # e.g. the end card, which shows its own words
        words = caption_words(line, timed[line["id"]])
        for c in range(0, len(words), CHUNK):
            chunk = words[c:c + CHUNK]
            nxt = words[c + CHUNK][1] if c + CHUNK < len(words) else timed[line["id"]]["until"] - 0.05
            for k, (_, s, _) in enumerate(chunk):
                e = chunk[k + 1][1] if k + 1 < len(chunk) else nxt
                text = " ".join(f"{{\\c&H3FD2FF&}}{w}{{\\c&HFFFFFF&}}" if j == k else w for j, (w, _, _) in enumerate(chunk))
                events.append(f"Dialogue: 0,{ass_time(s)},{ass_time(e)},Cap,,0,0,0,,{text}")
    path.write_text(head + "\n".join(events) + "\n", encoding="utf-8")


def blender(out: Path, *extra: str) -> None:
    subprocess.run([BLENDER, "-b", "--factory-startup", "-P", str(ROOT / "video" / "shots_blender.py"), "--", str(out), *extra],
                   check=True, stdout=subprocess.DEVNULL)


def assemble(out: Path, timeline: dict) -> Path:
    cache = ROOT / "data" / "videos" / "sfx"
    inputs = ["-framerate", str(FPS), "-i", "frames/%04d.png", "-i", timeline["voice"]]
    lead = int(LEAD_IN * 1000)  # word times include the lead-in, so the voice starts after it too
    mix, n = [f"[1:a]adelay={lead}|{lead},apad[voice]"], 2
    labels = ["[voice]"]
    for cue in timeline["cues"]:
        path = sfx(cue["sfx"], cache) if cue.get("sfx") else None
        if not path:
            continue
        inputs += ["-i", str(path)]
        ms = int(cue["time"] * 1000)
        mix.append(f"[{n}:a]adelay={ms}|{ms},volume=0.55[s{n}]")
        labels.append(f"[s{n}]")
        n += 1
    # Mix, then bring it to the loudness phone apps play at (about -16 LUFS).
    mix.append(f"{''.join(labels)}amix=inputs={len(labels)}:normalize=0:duration=first,loudnorm=I=-16:TP=-1.5:LRA=11[a]")
    graph = "[0:v]ass=captions.ass[v];" + ";".join(mix)
    video = out / "video.mp4"
    frames = len(list((out / "frames").glob("*.png")))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", graph, "-map", "[v]", "-map", "[a]",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
                    "-t", f"{frames / FPS:.3f}", "-movflags", "+faststart", video.name], check=True, cwd=out)
    return video


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("story", type=Path, help="story file, e.g. video/stories/1042.json")
    ap.add_argument("--stills", help="render only these frames, e.g. 40,200,900, to <out>/stills (fast look)")
    ap.add_argument("--scale", type=int, default=100, help="render size in percent (50 for quick drafts)")
    ap.add_argument("--assemble", action="store_true", help="reuse the rendered frames; redo only captions and sound")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")

    story = json.loads(args.story.read_text(encoding="utf-8"))
    out = ROOT / "data" / "videos" / str(story["fact_check_id"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "story.json").write_text(json.dumps(story, ensure_ascii=False, indent=2), encoding="utf-8")

    # Narration costs credits: the voice is re-made only when the spoken text or the voice
    # changes. Cues and shots can change freely; their times come from the saved word times.
    import hashlib
    voice_key = hashlib.sha256(json.dumps([story.get("voice_id"), os.environ.get("ELEVENLABS_VOICE_ID"), bool(os.environ.get("ELEVENLABS_API_KEY")),
                                           [(ln["id"], ln["say"]) for ln in story["lines"]]]).encode()).hexdigest()
    tl_path = out / "timeline.json"
    old = json.loads(tl_path.read_text(encoding="utf-8")) if tl_path.exists() else {}
    saved = old.get("voice_key") == voice_key and (out / old.get("voice", "-")).exists()
    timing = {ln["id"]: ln["words"] for ln in old["lines"]} if saved else None
    timeline = {**narrate(story, out, timing), "voice_key": voice_key}
    tl_path.write_text(json.dumps(timeline, ensure_ascii=False), encoding="utf-8")
    print(f"{'Animatic (no ElevenLabs key): silent, estimated timing' if timeline['animatic'] else 'Narration'}: "
          f"{timeline['duration']:.1f} s")
    if args.stills:
        blender(out, "--stills", args.stills, "--scale", str(args.scale))
        print(f"Stills in {out / 'stills'}")
        return
    if not args.assemble:
        shutil.rmtree(out / "frames", ignore_errors=True)
        blender(out, "--scale", str(args.scale))
    captions(story, timeline, out / "captions.ass")
    print(f"Done: {assemble(out, timeline)}")
    if not story.get("checked_by_a_person"):
        print("Not checked yet: watch it, and set checked_by_a_person to true in the story file before posting.")


if __name__ == "__main__":
    main()
