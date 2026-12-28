"""Turn a hum plus a plan into a structured song, two different ways.

Method A, "single pass": one cover request over the whole song, with structure tags.
Method B, "sections":    one cover request per section, joined with crossfades.
"""
from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

import arrange
import guide
import melodycheck

ACE = "http://127.0.0.1:8001"
SR = 48000
MIN_SECTION = 8.0  # seconds; the model accepted an 8.4 s clip in our tests
CROSSFADE = 0.6    # seconds
# Measured on your hum with melodycheck.py: the raw hum scored 35-40% (the "no melody" level),
# a clean synth guide of the same melody scored 56-70%. Asking for a lead instrument helped.
LEAD = "a clear lead instrument plays the main melody"

# Relative length of each section type when the song is laid out.
WEIGHTS = {"Intro": 1.0, "Verse": 2.0, "Pre-Chorus": 1.0, "Chorus": 2.0, "Bridge": 1.5, "Outro": 1.0}

# What each section should feel like, added to the user's style description (method B).
FEEL = {
    "Intro": "sparse gentle intro, establishes the mood and tempo, light and quiet, builds slowly",
    "Verse": "restrained, moderate energy, steady groove, leaves space for the melody",
    "Pre-Chorus": "building tension, rising energy, growing drums and fills, leads into the chorus",
    "Chorus": "full arrangement, highest energy, big drums, catchy memorable hook, wide and lush",
    "Bridge": "a contrast section, different chords and feel, stripped back first then lifting",
    "Outro": "winds down, thins out, slows and fades, resolves on a final chord",
}


def structure_for(length: float) -> list[str]:
    """The standard building blocks, trimmed so every section can be at least MIN_SECTION long."""
    if length < 48:
        return ["Intro", "Verse", "Chorus", "Outro"]
    if length < 95:
        return ["Intro", "Verse", "Chorus", "Verse", "Chorus", "Outro"]
    return ["Intro", "Verse", "Pre-Chorus", "Chorus", "Verse", "Pre-Chorus", "Chorus", "Bridge", "Chorus", "Outro"]


def layout(length: float, sections: list[str] | None = None) -> list[dict]:
    """Give each section a whole-second duration, at least MIN_SECTION, adding up to `length`."""
    sections = sections or structure_for(length)
    base = int(MIN_SECTION)
    extra = max(0.0, length - base * len(sections))
    total_w = sum(WEIGHTS[s] for s in sections)
    secs = [base + int(extra * WEIGHTS[s] / total_w) for s in sections]
    secs[-1] += int(round(length)) - sum(secs)  # put the rounding remainder in the outro
    return [{"section": s, "seconds": d} for s, d in zip(sections, secs)]


def tag_lyrics(sections: list[str], lyrics_by_section: dict[int, str] | None = None) -> str:
    """Structure tags, with the sung words under them when there are any."""
    out = []
    for i, s in enumerate(sections):
        out.append(f"[{s}]")
        out.append((lyrics_by_section or {}).get(i, "").strip())
        out.append("")
    return "\n".join(out).strip()


def model_input(hum: np.ndarray, source: str) -> np.ndarray:
    """What the music model hears: the raw hum, or a clean synth rendering of its melody."""
    return guide.render_guide(hum, SR) if source == "guide" else hum


def _loop(hum: np.ndarray, seconds: float) -> np.ndarray:
    n = int(seconds * SR)
    reps = int(np.ceil(n / max(len(hum), 1)))
    return np.tile(hum, reps)[:n]


def _ace_cover(src: Path, *, prompt: str, lyrics: str, strength: float, bpm: int | None,
               key: str | None, seed: int = -1) -> Path:
    args = ["curl", "-s", "-X", "POST", f"{ACE}/release_task",
            "-F", "task_type=cover", "-F", f"src_audio=@{src}", "-F", f"prompt={prompt}",
            "-F", f"lyrics={lyrics}", "-F", f"audio_cover_strength={strength}",
            "-F", "inference_steps=8", "-F", "batch_size=1", "-F", "audio_format=wav"]
    if bpm:
        args += ["-F", f"bpm={int(bpm)}"]
    if key:
        args += ["-F", f"key_scale={key}"]
    if seed >= 0:
        args += ["-F", f"seed={seed}", "-F", "use_random_seed=false"]
    r = subprocess.run(args, capture_output=True, text=True)
    try:
        task_id = json.loads(r.stdout)["data"]["task_id"]
    except Exception:
        raise RuntimeError(f"music server refused the job: {(r.stdout or r.stderr)[:200]}")
    deadline = time.time() + 900
    while time.time() < deadline:
        req = urllib.request.Request(f"{ACE}/query_result", data=json.dumps({"task_id_list": [task_id]}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            item = json.load(resp)["data"][0]
        if item["status"] == 1:
            res = json.loads(item["result"])[0]
            dest = src.with_name(src.stem + "_out.wav")
            url = ACE + res["file"] if res["file"].startswith("/") else res["file"]
            urllib.request.urlretrieve(url, dest)
            return dest
        if item["status"] == 2:
            raise RuntimeError(f"generation failed: {str(item.get('result'))[:200]}")
        time.sleep(1)
    raise TimeoutError("generation timed out")


def method_a(hum: np.ndarray, plan: dict, workdir: Path) -> Path:
    """One pass over the whole song. Structure comes only from the tags and lower melody strength."""
    length = plan["length_seconds"]
    lay = layout(length)
    names = [x["section"] for x in lay]
    src = workdir / "A_source.wav"
    if plan.get("source", "sketch") == "sketch":
        sketch, info = arrange.build_sketch(hum, lay, plan.get("hum_role", "hook"), plan.get("key"))
        sf.write(src, sketch, SR)
        sf.write(workdir / "A_sketch.wav", sketch, SR)
        plan["sections_info"] = info
        sf.write(workdir / "A_reference.wav", arrange.build_sketch(hum, lay, "hook", plan.get("key"), only_hum=True)[0], SR)
    else:
        sf.write(src, _loop(model_input(hum, plan.get("source")), length), SR)
        sf.write(workdir / "A_reference.wav", _loop(hum, length), SR)  # the hum, aligned, for scoring
    lyrics = plan.get("lyrics_tagged") or tag_lyrics(names)
    out = _ace_cover(src, prompt=f"{plan['style_prompt']}, {LEAD}", lyrics=lyrics, strength=plan.get("strength_a", 1.0),
                     bpm=plan.get("bpm"), key=plan.get("key"), seed=plan.get("seed", -1))
    final = workdir / "A_single_pass.wav"
    out.replace(final)
    return final


def _crossfade_join(parts: list[np.ndarray]) -> np.ndarray:
    xf = int(CROSSFADE * SR)
    out = parts[0]
    for p in parts[1:]:
        k = min(xf, len(out), len(p))
        fade = np.linspace(0, 1, k)
        mixed = out[-k:] * np.cos(fade * np.pi / 2) + p[:k] * np.sin(fade * np.pi / 2)
        out = np.concatenate([out[:-k], mixed, p[k:]])
    return out


def method_b(hum: np.ndarray, plan: dict, workdir: Path, progress=lambda msg: None) -> Path:
    """One request per section. The hum is used at full strength where it belongs and loosely elsewhere."""
    lay = layout(plan["length_seconds"])
    role = (plan.get("hum_role") or "hook").lower()
    # There is only one melody (the hum), so every section that carries a tune uses it closely.
    # Intro, outro and bridge are meant to differ, so the model gets more freedom there,
    # unless the hum itself is that part of the song.
    carriers = {"Verse", "Pre-Chorus", "Chorus"}
    if role in ("intro", "outro", "bridge"):
        carriers.add(role.title())
    strong, loose = plan.get("strength_b", 1.0), plan.get("strength_b_loose", 0.6)
    lyr = plan.get("lyrics_by_section") or {}
    use_sketch = plan.get("source", "sketch") == "sketch"
    if use_sketch:
        sketch, info = arrange.build_sketch(hum, lay, role, plan.get("key"))
        plan["sections_info"] = info
        sf.write(workdir / "B_sketch.wav", sketch, SR)
        bounds = np.cumsum([0] + [int(s["seconds"] * SR) for s in lay])
    feed = None if use_sketch else model_input(hum, plan.get("source"))
    parts, refs = [], []
    for i, sec in enumerate(lay):
        name, dur = sec["section"], sec["seconds"] + CROSSFADE
        progress(f"Section {i + 1}/{len(lay)}: {name} ({sec['seconds']} s)")
        src = workdir / f"B_{i:02d}_{name}.wav"
        if use_sketch:
            piece = sketch[bounds[i]:bounds[i + 1]]
            pad = int(CROSSFADE * SR)
            piece = np.concatenate([piece, sketch[bounds[i + 1]:bounds[i + 1] + pad]]) if i + 1 < len(lay) else np.pad(piece, (0, pad))
            sf.write(src, piece, SR)
        else:
            sf.write(src, _loop(feed, dur), SR)
        refs.append(_loop(hum, dur))
        words = (lyr.get(i) or lyr.get(str(i)) or "").strip()
        lyrics = f"[{name}]\n{words}" if words else "[Instrumental]"
        carry = (info[i]["holds_hum"] or info[i]["treatment"] in ("lift", "lower", "climb", "mirror")) if use_sketch else name in carriers
        out = _ace_cover(
            src, prompt=f"{plan['style_prompt']}, {FEEL[name]}" + (f", {LEAD}" if carry else ""), lyrics=lyrics,
            strength=strong if carry else loose, bpm=plan.get("bpm"), key=plan.get("key"),
            seed=plan.get("seed", -1),
        )
        y, _ = sf.read(out, dtype="float32")
        parts.append(y if y.ndim == 1 else y.mean(axis=1))
    final = workdir / "B_sections.wav"
    sf.write(final, _crossfade_join(parts), SR)
    if use_sketch:
        sf.write(workdir / "B_reference.wav", arrange.build_sketch(hum, lay, "hook", plan.get("key"), only_hum=True)[0], SR)
    else:
        sf.write(workdir / "B_reference.wav", _crossfade_join(refs), SR)  # the hum, aligned the same way
    return final


def _clip(path: Path, a: float, b: float, dest: Path) -> Path:
    y, sr = sf.read(path, dtype="float32")
    y = y if y.ndim == 1 else y.mean(axis=1)
    sf.write(dest, y[int(a * sr):int(b * sr)], sr)
    return dest


def section_report(song: Path, plan: dict) -> dict:
    """Per section: does the song follow the sketch (its intended melody), and how much is it just the hum?"""
    info = plan.get("sections_info")
    if not info:
        return {}
    method = song.name[0]
    src = song.with_name(f"{method}_sketch.wav")
    ref = song.with_name(f"{method}_reference.wav")
    tmp = song.parent / "_tmp"
    tmp.mkdir(exist_ok=True)
    rows, t = [], 0.0
    for i, sec in enumerate(info):
        a, b = t, t + sec["seconds"]
        t = b
        if sec["notes"] < 3:
            rows.append(dict(sec, follows_plan=None, same_as_hum=None))
            continue
        s_song = _clip(song, a, b, tmp / f"s{i}.wav")
        fp = melodycheck.score(_clip(src, a, b, tmp / f"p{i}.wav"), s_song)["score"]
        sh = melodycheck.score(_clip(ref, a, b, tmp / f"h{i}.wav"), s_song)["score"]
        rows.append(dict(sec, follows_plan=fp, same_as_hum=sh))
    home = [r["same_as_hum"] for r in rows if r["holds_hum"] and r["same_as_hum"] is not None]
    other = [r["same_as_hum"] for r in rows if not r["holds_hum"] and r["same_as_hum"] is not None]
    plan_fit = [r["follows_plan"] for r in rows if r["follows_plan"] is not None]
    avg = lambda xs: round(float(np.mean(xs)), 1) if xs else None
    return {"sections": rows, "hum_sections_match": avg(home), "other_sections_match_hum": avg(other),
            "follows_sketch": avg(plan_fit)}


def melody_score(song: Path) -> dict:
    """How closely the song follows the hum (see melodycheck.py). Uses the aligned reference beside it."""
    ref = song.with_name(song.name[0] + "_reference.wav")
    return melodycheck.score(ref, song) if ref.exists() else {"score": None}
