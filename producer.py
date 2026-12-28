"""Rule-based producer: turns a hum into a short song by following the SOP files in sops/.

    hum -> notes -> key + tempo -> melody on the grid -> chords -> piano, guitar, drums -> check -> render

Every note is placed by code that reads the SOPs, and checker.py verifies the enforced rules.
Usage:
    .venv/bin/python producer.py HUM_FILE OUT_DIR [--length 30] [--seed 1]
"""
from __future__ import annotations

import json
import math
import random
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml

import arrange  # pitch tracking and key estimate from the hum

HERE = Path(__file__).parent
SOP_DIR = HERE / "sops"
SOUNDFONT = HERE / "soundfonts" / "GeneralUser-GS.sf2"
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_num(name: str) -> int:
    """'C4' -> 60, 'A0' -> 21, 'F#3' -> 54."""
    pc = NOTE_NAMES.index(name[:-1])
    return pc + 12 * (int(name[-1]) + 1)


def name_of(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def load_sops(genre: str = "acoustic_pop") -> dict:
    s = {f.stem: yaml.safe_load(f.read_text()) for f in SOP_DIR.glob("*.yaml")}
    s["genre"] = s[f"genre_{genre}"]
    return s


@dataclass
class Note:
    part: str           # melody, piano_lh, guitar, drums
    pitch: int
    start: float        # in eighth notes from the start of the song
    dur: float          # in eighth notes
    vel: int
    bar: int
    pos: int            # eighth within the bar, 0-7
    section: str        # intro, hook, ending
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------- melody

def fit_tempo(notes: list[dict], sops: dict) -> tuple[float, float, int]:
    """Find the hum's own tempo (the eighth-note grid its notes fit best), then the song tempo.

    Returns (song_bpm, hum_eighth_seconds, grid_factor). grid_factor is how many song eighths one
    hum eighth becomes (2 when the song is twice the hum's tempo, 1 otherwise)."""
    onsets = np.array([n["start"] for n in notes])
    best = (9.0, 100.0)
    for bpm in np.arange(60, 180.5, 0.5):
        e = 60 / bpm / 2
        err = np.abs(onsets / e - np.round(onsets / e)).mean()
        err += 0.002 * abs(bpm - 100) / 10  # gentle preference for natural tempos
        if err < best[0]:
            best = (err, float(bpm))
    hum_bpm = best[1]
    lo, hi = sops["genre"]["tempo_bpm"]["min"], sops["genre"]["tempo_bpm"]["max"]
    factor = 1
    song_bpm = hum_bpm
    if hum_bpm < lo and lo <= hum_bpm * 2 <= hi * 1.15:
        song_bpm, factor = hum_bpm * 2, 2   # a slow hum becomes quarter notes at double tempo
    song_bpm = float(min(max(song_bpm, lo), hi))
    return song_bpm, 60 / hum_bpm / 2, factor


def melody_on_grid(notes: list[dict], hum_eighth: float, factor: int) -> list[dict]:
    """Snap onsets and lengths to the eighth grid. Returns [{'start','dur','midi'}] in song eighths."""
    out = []
    for n in notes:
        s = int(round(n["start"] / hum_eighth)) * factor
        d = max(1, int(round(n["dur"] / hum_eighth))) * factor
        if out and s <= out[-1]["start"]:
            if d > out[-1]["dur"]:
                out[-1] = {"start": out[-1]["start"], "dur": d, "midi": n["midi"]}
            continue
        out.append({"start": s, "dur": d, "midi": n["midi"]})
    for a, b in zip(out, out[1:]):   # no overlaps: a note ends where the next begins
        a["dur"] = min(a["dur"], b["start"] - a["start"])
    return out


def snap_to_scale(mel: list[dict], tonic: int, scale: list[int]) -> int:
    pcs = {(tonic + s) % 12 for s in scale}
    moved = 0
    for n in mel:
        if n["midi"] % 12 not in pcs:
            down, up = n["midi"] - 1, n["midi"] + 1
            n["midi"] = down if down % 12 in pcs else up
            moved += 1
    return moved


def fit_range(mel: list[dict], low: int, high: int) -> None:
    """Move the whole melody by octaves to sit in the range, then fold any stray notes in."""
    med = float(np.median([n["midi"] for n in mel]))
    target = (low + high) / 2
    mel_shift = int(round((target - med) / 12)) * 12
    for n in mel:
        n["midi"] += mel_shift
        while n["midi"] < low:
            n["midi"] += 12
        while n["midi"] > high:
            n["midi"] -= 12


# ---------------------------------------------------------------- harmony

def triad(degree: int, tonic: int, mode: str, sops: dict) -> dict:
    scale = sops["theory"]["scales"][mode]
    quality = sops["theory"]["diatonic_triads"][mode][degree]
    root = (tonic + scale[degree - 1]) % 12
    tones = {(root + i) % 12 for i in sops["theory"]["chord_intervals"][quality]}
    return {"degree": degree, "root": root, "quality": quality, "tones": tones,
            "name": NOTE_NAMES[root] + ("m" if quality == "min" else "dim" if quality == "dim" else "")}


def strong_notes(mel: list[dict], bars: int) -> list[list[int]]:
    """Melody pitch classes sounding on beats 1 and 3 of each bar."""
    out = [[] for _ in range(bars)]
    for b in range(bars):
        for pos in (0, 4):
            t = b * 8 + pos
            for n in mel:
                if n["start"] <= t < n["start"] + n["dur"]:
                    out[b].append(n["midi"] % 12)
    return out


def harmonize(mel: list[dict], bars: int, tonic: int, mode: str, sops: dict) -> tuple[list[dict], float, list[dict]]:
    strong = strong_notes(mel, bars)
    total = sum(len(s) for s in strong) or 1
    candidates = []
    for prog in sops["genre"]["progressions"][mode]:
        for rot in range(len(prog)):
            seq = prog[rot:] + prog[:rot]
            chords = [triad(seq[b % len(seq)], tonic, mode, sops) for b in range(bars)]
            hits = sum(sum(pc in c["tones"] for pc in strong[b]) for b, c in enumerate(chords))
            candidates.append((hits / total, seq, chords))
    candidates.sort(key=lambda x: -x[0])
    score, seq, chords = candidates[0]
    target = next(r["target"] for r in sops["theory"]["rules"] if r["id"] == "melody_on_chord_tones")
    if score < target:  # fix the bars that clash, with the diatonic chord that fits them best
        usable = [d for d, q in sops["theory"]["diatonic_triads"][mode].items() if q != "dim"]
        for b in range(bars):
            if strong[b] and not all(pc in chords[b]["tones"] for pc in strong[b]):
                options = [triad(d, tonic, mode, sops) for d in usable]
                best = max(options, key=lambda c: (sum(pc in c["tones"] for pc in strong[b]), c["degree"] == chords[b]["degree"]))
                if sum(pc in best["tones"] for pc in strong[b]) > sum(pc in chords[b]["tones"] for pc in strong[b]):
                    chords[b] = best
        score = sum(sum(pc in c["tones"] for pc in strong[b]) for b, c in enumerate(chords)) / total
    top = [{"progression": c[1], "fit": round(c[0], 2)} for c in candidates[:3]]
    return chords, score, top


def fix_strong_beats(mel: list[dict], chords: list[dict], motif_bars: int, sops: dict) -> dict:
    """Last resort for the melody_on_chord_tones rule: a note sounding on beat 1 or 3 that clashes with
    its chord moves to the nearest chord tone, at most 2 semitones away. When the chords run longer
    than the motif (a 2-bar hum under 4 chords), the second pass of the motif gets its own copy."""
    def fix(notes, bar_offset):
        count = 0
        for n in notes:
            for pos in (0, 4):
                t = n["start"] + 0
                b = n["start"] // 8
                beat = b * 8 + pos
                if n["start"] <= beat < n["start"] + n["dur"]:
                    tones = chords[(b + bar_offset) % len(chords)]["tones"]
                    if n["midi"] % 12 not in tones:
                        for d in (1, -1, 2, -2):
                            if (n["midi"] + d) % 12 in tones:
                                n["midi"] += d
                                count += 1
                                break
                    break
        return count
    count = fix(mel, 0)
    odd = None
    if len(chords) > motif_bars:
        odd = [dict(n) for n in mel]
        count += fix(odd, motif_bars)
    return {"count": count, "odd": odd}


# ---------------------------------------------------------------- parts

def guitar_voicing(chord: dict, sops: dict) -> list[tuple[int, int, int]]:
    """[(string_index 0=low E, fret, midi)] from the SOP shapes, lowest barre fret wins."""
    g = sops["guitar"]
    opens = [note_num(n) for n in g["tuning"]["standard"]]
    q = "min" if chord["quality"] == "min" else "maj"
    e_fret = (chord["root"] - 4) % 12
    a_fret = (chord["root"] - 9) % 12
    shape, base = (g["shapes"][f"E_shape_{q}"], e_fret) if e_fret <= a_fret else (g["shapes"][f"A_shape_{q}"], a_fret)
    return [(i, base + off, opens[i] + base + off) for i, off in enumerate(shape) if off >= 0]


def build(hum: np.ndarray, length_s: float, sops: dict, seed: int = 1, bpm_override: float | None = None) -> dict:
    raw = arrange.extract_notes(hum)
    if len(raw) < 3:
        raise ValueError("Not enough clear notes in the hum.")
    tonic, scale, key_name = arrange.estimate_key(raw)
    mode = "minor" if scale == arrange.MINOR else "major"
    bpm, hum_eighth, factor = fit_tempo(raw, sops)
    if bpm_override:  # the user asked for a tempo; it stays inside the genre's range
        t = sops["genre"]["tempo_bpm"]
        bpm = float(min(max(bpm_override, t["min"]), t["max"]))
    mel = melody_on_grid(raw, hum_eighth, factor)
    moved = snap_to_scale(mel, tonic, sops["theory"]["scales"][mode])
    rh = sops["piano"]["right_hand"]["range"]
    fit_range(mel, note_num(rh["low"]), note_num(rh["high"]))

    # motif length in bars, padded to 2, 4 or 8 so it lines up with 4-chord progressions
    bar_s = 4 * 60 / bpm
    st = sops["genre"]["structure"]
    intro, ending = st["intro_bars"], st["ending_bars"]
    room = max(2, int(length_s / bar_s) - intro - ending)   # bars available for the hook
    end = max(n["start"] + n["dur"] for n in mel)
    motif_bars = next((b for b in (2, 4, 8, 16, 32) if b * 8 >= end), 32)
    trimmed = 0
    if motif_bars > room:  # a long hum: keep its first phrases that fit, in whole groups of 4 bars
        motif_bars = max(2, room // 4 * 4)
        keep = [n for n in mel if n["start"] < motif_bars * 8]
        trimmed = len(mel) - len(keep)
        mel = keep
        mel[-1]["dur"] = min(mel[-1]["dur"], motif_bars * 8 - mel[-1]["start"])
    # chords run over at least 4 bars, so a 2-bar hum still gets a 4-chord progression
    harm_bars = max(4, motif_bars)
    mel_h = [dict(n, start=n["start"] + r * motif_bars * 8) for r in range(harm_bars // motif_bars) for n in mel]
    chords, fit, top = harmonize(mel_h, harm_bars, tonic, mode, sops)
    adjusted = fix_strong_beats(mel, chords, motif_bars, sops)
    repeats = max(1, int((length_s / bar_s - intro - ending) // motif_bars))
    hook_bars = repeats * motif_bars
    total_bars = intro + hook_bars + ending
    tonic_chord = triad(1, tonic, mode, sops)
    bar_chords = [chords[b % harm_bars] for b in range(intro)] + \
                 [chords[b % harm_bars] for b in range(hook_bars)] + [tonic_chord]
    section = ["intro"] * intro + ["hook"] * hook_bars + ["ending"] * ending

    notes: list[Note] = []
    rhv = sops["piano"]["right_hand"]["velocity"]
    # piano right hand: the melody in every hook bar
    for r in range(repeats):
        off = (intro + r * motif_bars) * 8
        for n in (mel if r % 2 == 0 or not adjusted.get("odd") else adjusted["odd"]):
            s = off + n["start"]
            pos = s % 8
            notes.append(Note("melody", n["midi"], s, n["dur"], rhv["base"] + (rhv["strong_beat_accent"] if pos in (0, 4) else 0),
                              s // 8, pos, "hook"))
    # piano left hand: root + octave on 1, root + fifth on 3 (whole notes in intro and ending)
    lhv = sops["piano"]["left_hand"]["velocity"]["base"]
    for b, ch in enumerate(bar_chords):
        root = 36 + ch["root"]            # C2..B2
        sec = section[b]
        if sec == "hook":
            for p in (root, root + 12):
                notes.append(Note("piano_lh", p, b * 8, 4, lhv, b, 0, sec))
            for p in (root, root + 7):
                notes.append(Note("piano_lh", p, b * 8 + 4, 4, lhv - 6, b, 4, sec))
        else:
            for p in (root, root + 12):
                notes.append(Note("piano_lh", p, b * 8, 8, lhv - 8, b, 0, sec))
    # guitar
    g = sops["guitar"]["strum"]
    pattern = g["pattern_eighths"].split()
    for b, ch in enumerate(bar_chords):
        voicing = guitar_voicing(ch, sops)
        sec = section[b]
        if sec == "hook":
            hits = [(i, c) for i, c in enumerate(pattern) if c in "DU"]
        else:
            hits = [(0, "D")]
        for k, (pos, kind) in enumerate(hits):
            nxt = hits[k + 1][0] if k + 1 < len(hits) else 8
            strings = voicing if kind == "D" else voicing[-4:]
            order = strings if kind == "D" else list(reversed(strings))
            spec = g["down"] if kind == "D" else g["up"]
            for j, (si, fret, p) in enumerate(order):
                notes.append(Note("guitar", p, b * 8 + pos, nxt - pos, spec["velocity"], b, pos, sec,
                                  {"string": si, "fret": fret, "barre": min(f for _, f, _ in voicing), "strum": kind, "spread_index": j, "spread_ms": spec["spread_ms"]}))
    # drums
    d = sops["drums"]
    kit, grv = d["kit"], d["groove"]
    vel = grv["velocity"]
    fill_every = d["fills"]["every_bars"]
    for b in range(total_bars):
        sec = section[b]
        if sec == "intro":
            for pos in range(8):
                notes.append(Note("drums", kit["hihat_closed"], b * 8 + pos, 1, 45, b, pos, sec))
            if b == intro - 1:
                notes.append(Note("drums", kit["side_stick"], b * 8 + 6, 1, 60, b, 6, sec))
            continue
        if sec == "ending":
            notes.append(Note("drums", kit["kick"], b * 8, 1, vel["kick"], b, 0, sec))
            notes.append(Note("drums", kit["crash"], b * 8, 8, 90, b, 0, sec))
            continue
        hb = b - intro
        crash_here = hb == 0 or hb % fill_every == 0
        fill_here = (hb + 1) % fill_every == 0 and b + 1 < intro + hook_bars
        for p in grv["kick"]:
            notes.append(Note("drums", kit["kick"], b * 8 + p - 1, 1, vel["kick"], b, p - 1, sec))
        for p in grv["snare"]:
            notes.append(Note("drums", kit["snare"], b * 8 + p - 1, 1, vel["snare"], b, p - 1, sec))
        for p in grv["hihat_closed"]:
            pos = p - 1
            if crash_here and pos == 0:
                notes.append(Note("drums", kit["crash"], b * 8, 4, 84, b, 0, sec, {"replaces_hat": True}))
                continue
            if fill_here and pos in (6, 7):
                continue
            v = vel["hihat_on_beat"] if pos % 2 == 0 else vel["hihat_off_beat"]
            notes.append(Note("drums", kit["hihat_closed"], b * 8 + pos, 1, v, b, pos, sec))
        if fill_here:
            for pos in (6, 7):
                notes.append(Note("drums", kit["snare"], b * 8 + pos, 1, 80 + 6 * (pos - 6), b, pos, sec, {"fill": True}))

    return {
        "notes": notes, "bpm": bpm, "key": f"{NOTE_NAMES[tonic]} {mode}", "tonic": tonic, "mode": mode,
        "bar_chords": [{k: v for k, v in c.items() if k != "tones"} | {"tones": sorted(c["tones"])} for c in bar_chords],
        "sections": section, "motif_bars": motif_bars, "repeats": repeats, "total_bars": total_bars,
        "melody_fit": round(fit, 2), "progression_options": top, "notes_moved_into_key": moved,
        "notes_moved_onto_chord": adjusted["count"], "hum_notes_trimmed": trimmed,
        "hum_key_guess": key_name, "seconds": round(total_bars * bar_s, 1), "seed": seed,
    }


# ---------------------------------------------------------------- render

def to_midi(song: dict, sops: dict, path: Path) -> None:
    import pretty_midi

    rnd = random.Random(song["seed"])
    hz = sops["genre"]["humanize"]
    eighth = 60 / song["bpm"] / 2
    pm = pretty_midi.PrettyMIDI(initial_tempo=song["bpm"])
    mix = sops["genre"]["mix"]
    insts = {
        "piano": pretty_midi.Instrument(program=sops["piano"]["general_midi_program"], name="piano"),
        "guitar": pretty_midi.Instrument(program=sops["guitar"]["general_midi_program"], name="guitar"),
        "drums": pretty_midi.Instrument(program=0, is_drum=True, name="drums"),
    }
    for key, inst in insts.items():
        m = mix[key]
        for cc, val in ((7, m["volume"]), (10, 64 + m["pan"]), (91, m["reverb"])):
            inst.control_changes.append(pretty_midi.ControlChange(cc, int(val), 0.0))
    for n in song["notes"]:
        t = n.start * eighth
        if n.part == "guitar":
            t += n.extra["spread_index"] * n.extra["spread_ms"] / 1000
        t += rnd.uniform(-hz["timing_ms"], hz["timing_ms"]) / 1000
        t = max(0.0, t)
        gain = song.get("track_gain", {}).get(TRACK_OF[n.part], 1.0)
        v = int(np.clip((n.vel + rnd.randint(-hz["velocity"], hz["velocity"])) * gain, 1, 127))
        dur = n.dur * eighth * (0.95 if n.part == "melody" else 1.0)
        inst = insts["piano"] if n.part in ("melody", "piano_lh") else insts[n.part]
        inst.notes.append(pretty_midi.Note(velocity=v, pitch=n.pitch, start=t, end=t + max(dur, 0.05)))
    end = song["total_bars"] * 8 * eighth + 2.5
    insts["piano"].control_changes.append(pretty_midi.ControlChange(7, mix["piano"]["volume"], end))  # keeps the tail
    pm.instruments.extend(insts.values())
    pm.write(str(path))


def render(midi: Path, wav: Path, sops: dict) -> None:
    """FluidSynth plays the MIDI as raw 16-bit stereo at 48 kHz (the app's build has no sound-file library, so raw
    works everywhere); ffmpeg then fades, sets the loudness and writes the WAV."""
    raw = wav.with_name(wav.stem + "_raw.s16")
    subprocess.run(["fluidsynth", "-ni", "-q", "-g", "0.7", "-r", "48000", "-T", "raw", "-O", "s16", "-F", str(raw),
                    str(SOUNDFONT), str(midi)], check=True, capture_output=True)
    m = sops["genre"]["mix"]
    dur = raw.stat().st_size / (48000 * 2 * 2)
    af = (f"afade=t=in:d={m['fade_in_s']},afade=t=out:st={max(0, dur - m['fade_out_s'])}:d={m['fade_out_s']},"
          f"loudnorm=I={m['loudness_lufs']}:TP={m['true_peak_db']}:LRA=11")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "s16le", "-ar", "48000", "-ac", "2", "-i", str(raw),
                    "-af", af, "-ar", "48000", str(wav)], check=True)
    raw.unlink()


TRACK_OF = {"melody": "tune", "piano_lh": "piano", "guitar": "guitar", "drums": "drums"}
TRACKS = ("tune", "piano", "guitar", "drums")


def produce(hum: np.ndarray, out_dir: Path, length_s: float = 30, seed: int = 1, genre: str = "acoustic_pop",
            melody_gain: float = 1.0, tracks: dict | None = None, bpm_override: float | None = None) -> dict:
    """tracks: {"tune"|"piano"|"guitar"|"drums": {"on": bool, "volume": 0.0-1.5}}. Missing tracks are on at 1.0."""
    import checker

    sops = load_sops(genre)
    out_dir.mkdir(parents=True, exist_ok=True)
    song = build(hum, length_s, sops, seed, bpm_override)
    tracks = {t: {"on": True, "volume": 1.0} | (tracks or {}).get(t, {}) for t in TRACKS}
    tracks["tune"]["on"] = True  # the hum is the song; it is always there
    song["notes"] = [n for n in song["notes"] if tracks[TRACK_OF[n.part]]["on"]]
    song["track_gain"] = {t: float(min(max(tracks[t]["volume"], 0.0), 1.5)) for t in TRACKS}
    report = checker.check(song, sops)
    if melody_gain != 1.0:  # e.g. under a singer; checked first, so the rules see the real arrangement
        for n in song["notes"]:
            if n.part == "melody":
                n.vel = int(max(1, min(127, n.vel * melody_gain)))
    midi, wav = out_dir / "song.mid", out_dir / "song.wav"
    to_midi(song, sops, midi)
    render(midi, wav, sops)
    summary = {k: v for k, v in song.items() if k != "notes"}
    summary["chords_per_bar"] = [c["name"] for c in song["bar_chords"]]
    e = 60 / song["bpm"] / 2
    lanes = {t: [] for t in TRACKS}
    for n in song["notes"]:  # what each lane shows in the editor: [start s, length s, pitch]
        lanes[TRACK_OF[n.part]].append([round(n.start * e, 3), round(n.dur * e, 3), n.pitch])
    summary["lanes"] = {t: sorted({tuple(x) for x in v}) for t, v in lanes.items() if v}
    summary["tracks"] = tracks
    summary["bar_seconds"] = round(8 * e, 3)
    summary["checks"] = report
    (out_dir / "report.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("hum")
    ap.add_argument("out")
    ap.add_argument("--length", type=float, default=30)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    import analyze  # decodes any audio format (wav, m4a, mp3...) with ffmpeg, at 48 kHz mono
    y = analyze.trim_silence(analyze.load_any(Path(a.hum)))
    s = produce(y, Path(a.out), a.length, a.seed)
    print(f"key {s['key']}  tempo {s['bpm']:.1f} bpm  {s['seconds']} s  motif {s['motif_bars']} bars x {s['repeats']}")
    print("chords:", " ".join(s["chords_per_bar"]))
    print(f"melody on chord tones: {s['melody_fit']:.0%}   notes moved into key: {s['notes_moved_into_key']}")
    failed = [c for c in s["checks"] if not c["ok"]]
    print(f"checks: {len(s['checks']) - len(failed)}/{len(s['checks'])} passed")
    for c in failed:
        print("  FAIL", c["rule"], "-", c["detail"])
