"""Develop a hummed motif into a whole-song melody sketch.

The hum is played as it is in the section it fits best (its "home"). Every other section gets a
melody derived from it, the way a songwriter develops a theme:
    lower     the motif moved down the scale (a calmer answer, for verses)
    lift      the motif moved up the scale, an octave doubling added (a chorus that rises)
    climb     the first phrase repeated, one scale step higher each time (pre-chorus tension)
    mirror    the motif upside down and slower (a bridge that contrasts but belongs)
    open      the first phrase, slow and quiet (intro)
    close     the last phrase, slow, fading, ending on the home note (outro)
The sketch is rendered as a simple synth line. The music model then arranges it.
"""
from __future__ import annotations

import librosa
import numpy as np
from scipy.ndimage import median_filter

SR = 48000
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR = [0, 2, 4, 5, 7, 9, 11]
MINOR = [0, 2, 3, 5, 7, 8, 10]

# Which treatment each section gets, depending on where the hum belongs.
PLANS = {
    "chorus": {"Intro": "open", "Verse": "lower", "Pre-Chorus": "climb", "Chorus": "home", "Bridge": "mirror", "Outro": "close"},
    "verse":  {"Intro": "open", "Verse": "home", "Pre-Chorus": "climb", "Chorus": "lift", "Bridge": "mirror", "Outro": "close"},
    "hook":   {"Intro": "open", "Verse": "home_low", "Pre-Chorus": "climb", "Chorus": "home_lift", "Bridge": "mirror", "Outro": "close"},
    "pre-chorus": {"Intro": "open", "Verse": "lower", "Pre-Chorus": "home", "Chorus": "lift", "Bridge": "mirror", "Outro": "close"},
    "bridge": {"Intro": "open", "Verse": "lower", "Pre-Chorus": "climb", "Chorus": "lift", "Bridge": "home", "Outro": "close"},
    "intro":  {"Intro": "home", "Verse": "lower", "Pre-Chorus": "climb", "Chorus": "lift", "Bridge": "mirror", "Outro": "close"},
    "outro":  {"Intro": "open", "Verse": "lower", "Pre-Chorus": "climb", "Chorus": "lift", "Bridge": "mirror", "Outro": "home"},
}
LOUDNESS = {"Intro": 0.55, "Verse": 0.75, "Pre-Chorus": 0.85, "Chorus": 1.0, "Bridge": 0.7, "Outro": 0.6}


# ---------- notes from the hum ----------

def extract_notes(y: np.ndarray, sr: int = SR) -> list[dict]:
    """[{'start','dur','midi'}] in seconds, from the hum's pitch track, snapped to semitones."""
    y22 = librosa.resample(y, orig_sr=sr, target_sr=22050)
    hop = 256
    f0, voiced, _ = librosa.pyin(y22, fmin=65, fmax=1047, sr=22050, hop_length=hop)
    ok = voiced & ~np.isnan(f0)
    m = np.zeros(len(f0))
    m[ok] = np.round(librosa.hz_to_midi(f0[ok]))
    m = median_filter(m, size=9)
    ok = ok & (m > 0)
    step = hop / 22050
    notes, i = [], 0
    while i < len(m):
        if not ok[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(m) and ok[j + 1] and m[j + 1] == m[i]:
            j += 1
        dur = (j - i + 1) * step
        if dur >= 0.08:
            notes.append({"start": i * step, "dur": dur, "midi": int(m[i])})
        i = j + 1
    if not notes:
        return []
    t0 = notes[0]["start"]
    for n in notes:
        n["start"] -= t0
    return notes


def phrases(notes: list[dict], gap: float = 0.3) -> list[list[dict]]:
    out, cur = [], []
    for n in notes:
        if cur and n["start"] - (cur[-1]["start"] + cur[-1]["dur"]) > gap:
            out.append(cur)
            cur = []
        cur.append(dict(n))
    if cur:
        out.append(cur)
    for p in out:  # each phrase starts at 0
        t0 = p[0]["start"]
        for n in p:
            n["start"] -= t0
    return out


def estimate_key(notes: list[dict]) -> tuple[int, list[int], str]:
    prof_maj = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    prof_min = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    hist = np.zeros(12)
    for n in notes:
        hist[n["midi"] % 12] += n["dur"]
    best = (-2, 0, MAJOR, "major")
    for name, prof, scale in (("major", prof_maj, MAJOR), ("minor", prof_min, MINOR)):
        for k in range(12):
            c = np.corrcoef(hist, np.roll(prof, k))[0, 1]
            if c > best[0]:
                best = (c, k, scale, name)
    return best[1], best[2], f"{NOTE_NAMES[best[1]]} {best[3]}"


def parse_key(key: str | None) -> tuple[int, list[int]] | None:
    if not key:
        return None
    parts = key.replace("m", " minor", 1).split() if key.endswith("m") and len(key) <= 3 else key.split()
    try:
        tonic = NOTE_NAMES.index(parts[0].capitalize().replace("B", "B").replace("Db", "C#"))
    except ValueError:
        flats = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}
        if parts[0].capitalize() in flats:
            tonic = NOTE_NAMES.index(flats[parts[0].capitalize()])
        else:
            return None
    scale = MINOR if len(parts) > 1 and parts[1].lower().startswith("min") else MAJOR
    return tonic, scale


# ---------- melodic transformations ----------

def _degree(midi: int, tonic: int, scale: list[int]) -> int:
    """Nearest scale degree, counted across octaves."""
    best, best_d = 0, 99
    octave = (midi - tonic) // 12
    for o in (octave - 1, octave, octave + 1):
        for i, s in enumerate(scale):
            d = abs(tonic + 12 * o + s - midi)
            if d < best_d:
                best, best_d = o * 7 + i, d
    return best


def _midi(degree: int, tonic: int, scale: list[int]) -> int:
    return tonic + 12 * (degree // 7) + scale[degree % 7]


def shift(notes, steps, tonic, scale):
    return [dict(n, midi=_midi(_degree(n["midi"], tonic, scale) + steps, tonic, scale)) for n in notes]


def stretch(notes, factor):
    return [dict(n, start=n["start"] * factor, dur=n["dur"] * factor) for n in notes]


def invert(notes, tonic, scale):
    degs = [_degree(n["midi"], tonic, scale) for n in notes]
    axis = degs[0]
    return [dict(n, midi=_midi(2 * axis - d, tonic, scale)) for n, d in zip(notes, degs)]


def length_of(notes, rest=0.35):
    return (notes[-1]["start"] + notes[-1]["dur"] + rest) if notes else 1.0


def fill(pattern_fn, seconds):
    """Repeat a pattern (a function of the repeat number) until the section is full."""
    out, t, k = [], 0.0, 0
    while t < seconds - 0.3 and k < 64:
        pat = pattern_fn(k)
        for n in pat:
            if t + n["start"] < seconds:
                out.append(dict(n, start=t + n["start"], dur=min(n["dur"], seconds - t - n["start"])))
        t += length_of(pat)
        k += 1
    return out


def section_notes(kind: str, motif, phr, seconds, tonic, scale):
    first, last = phr[0], phr[-1]
    home_note = _midi(_degree(motif[0]["midi"], tonic, scale) // 7 * 7, tonic, scale)
    if kind == "home":
        return fill(lambda k: motif, seconds), False
    if kind == "home_low":
        return fill(lambda k: shift(motif, -2, tonic, scale), seconds), False
    if kind == "home_lift":
        return fill(lambda k: motif, seconds), True
    if kind == "lower":
        return fill(lambda k: shift(motif, -2 if k % 2 == 0 else -3, tonic, scale), seconds), False
    if kind == "lift":
        return fill(lambda k: stretch(shift(motif, 2, tonic, scale), 1.15), seconds), True
    if kind == "climb":
        return fill(lambda k: shift(first, k, tonic, scale), seconds), False
    if kind == "mirror":
        return fill(lambda k: stretch(shift(invert(motif, tonic, scale), 2 if k % 2 == 0 else 1, tonic, scale), 1.5), seconds), False
    if kind == "open":
        notes = stretch(first, 1.6)
        return [n for n in notes if n["start"] < seconds], False
    if kind == "close":
        notes = stretch(last, 1.5)
        end = length_of(notes, rest=0.0)
        if end < seconds - 0.5:  # finish on a long home note
            notes = notes + [{"start": end, "dur": min(2.5, seconds - end - 0.2), "midi": home_note}]
        return [n for n in notes if n["start"] < seconds], False
    raise ValueError(kind)


# ---------- rendering ----------

def render(notes: list[dict], seconds: float, gain_curve, doubling: bool = False) -> np.ndarray:
    n_samples = int(seconds * SR)
    out = np.zeros(n_samples, dtype=np.float32)
    for n in notes:
        s = int(n["start"] * SR)
        length = int(n["dur"] * SR)
        if s >= n_samples or length <= 0:
            continue
        length = min(length, n_samples - s)
        t = np.arange(length) / SR
        hz = librosa.midi_to_hz(n["midi"])
        tone = 0.6 * np.sin(2 * np.pi * hz * t) + 0.25 * np.sin(4 * np.pi * hz * t) + 0.1 * np.sin(6 * np.pi * hz * t)
        if doubling:
            tone = tone + 0.35 * np.sin(4 * np.pi * hz * t)  # octave above, for a lift
        env = np.minimum(1.0, t / 0.02) * np.minimum(1.0, (length / SR - t) / 0.05)
        out[s:s + length] += (tone * env).astype(np.float32)
    g = gain_curve(np.arange(n_samples) / SR)
    return out * g.astype(np.float32)


def build_sketch(hum: np.ndarray, layout: list[dict], role: str, key: str | None = None,
                 only_hum: bool = False) -> tuple[np.ndarray, list[dict]]:
    """Return (audio, section_info). Each section_info has its treatment and whether it holds the hum."""
    notes = extract_notes(hum)
    if len(notes) < 3:
        raise ValueError("I could not find enough clear notes in the hum to build a song from.")
    k = parse_key(key)
    tonic, scale, key_name = (k[0], k[1], key) if k else estimate_key(notes)
    motif = notes
    phr = phrases(notes)
    plan = PLANS.get(role, PLANS["hook"])
    if only_hum:  # a reference: the plain hum in every section, timed exactly like the real sketch
        plan = {name: "home" for name in LOUDNESS}
    pieces, info = [], []
    for i, sec in enumerate(layout):
        name, secs = sec["section"], float(sec["seconds"])
        kind = plan.get(name, "home")
        sn, doubling = section_notes(kind, motif, phr, secs, tonic, scale)
        base = LOUDNESS[name]
        if name == "Pre-Chorus":
            curve = lambda t, b=base, s=secs: b * (0.7 + 0.3 * t / s)
        elif name == "Outro":
            curve = lambda t, b=base, s=secs: b * np.clip(1.0 - t / s, 0.15, 1.0)
        else:
            curve = lambda t, b=base: np.full_like(t, b)
        pieces.append(render(sn, secs, curve, doubling))
        info.append({"section": name, "seconds": sec["seconds"], "treatment": kind,
                     "holds_hum": kind.startswith("home"), "notes": len(sn)})
    audio = np.concatenate(pieces)
    audio = audio / (np.abs(audio).max() + 1e-9) * 0.8
    if only_hum:
        return audio, info
    return audio, [dict(x, key=key_name) for x in info]
