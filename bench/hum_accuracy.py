"""How accurately does a song replicate the hum it was made from?

Every release runs this on the engine inside the built app and prints the numbers into the release notes, next to the
previous release's numbers.

The hums are synthetic, so the notes the person "meant" are known exactly. They are made with the mistakes real humming
has: notes a little sharp or flat, the whole hum slightly off pitch, uneven timing, glides between notes, vibrato,
breath noise and uneven loudness. No real recordings are used (people's voices never go into the repository), so these
numbers compare releases with each other; real hums will usually score somewhat lower.

Metrics, averaged over every hum (the song may be in another octave, or a semitone away when the whole hum was off
pitch: the tune is the same):
  notes_heard      share of hummed notes the app picks up from the recording, at the right pitch, in order
  notes_right      share of hummed notes the song's tune plays at the right pitch, in order
  notes_changed    hummed notes the producer changes on purpose (into the key, or onto the chord on a strong beat),
                   per hummed note. Most of the gap between notes_heard and notes_right is these.
  notes_in_audio   share of hummed notes found again by listening to the rendered tune track on its own
  extra_notes      how many more notes the song's tune has than the hum, per hummed note (a note split in two)
  rhythm_on_time   of the notes found, the share that start within a sixteenth note of where they were hummed, after
                   allowing for the song's tempo
  key_right        share of hums where the song is in the key the tune was written in
  rules_passed     share of the SOP rules the songs pass
  seconds          time to build and render one 30 s song with every instrument (depends on the machine)

Usage:
  python bench/hum_accuracy.py [--engine DIR] [--compare PREVIOUS.json] [--json OUT.json] [--markdown OUT.md]
DIR is the folder with producer.py (default: this repository; in the app: Contents/Resources/engine/app). ffmpeg and
fluidsynth must be on PATH.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Original tunes: (midi note, length in beats). Different keys, both modes, low and high voices, steps, leaps,
# repeated notes and uneven rhythms.
TUNES = {
    "a_minor_steps":  {"key": (9, "minor"), "bpm": 120, "notes": [(57, 1), (60, 1), (62, 1), (64, 1), (62, 1), (60, 1), (57, 1),
                       (55, 1), (57, 1), (60, 1), (64, 1), (62, 1), (60, 1), (57, 1)]},
    "c_major_mixed":  {"key": (0, "major"), "bpm": 100, "notes": [(60, 1), (62, 1), (64, 1), (60, 1), (64, 1), (65, 1), (67, 2),
                       (67, .5), (69, .5), (67, .5), (65, .5), (64, 1), (60, 1), (62, 1), (55, 1), (60, 2)]},
    "g_major_leaps":  {"key": (7, "major"), "bpm": 90, "notes": [(67, 1.5), (71, .5), (74, 1), (72, 1), (71, 1), (69, 1), (67, 2),
                       (64, 1), (66, 1), (67, 1), (69, 1), (71, 3)]},
    "e_minor_low":    {"key": (4, "minor"), "bpm": 110, "notes": [(52, 1), (55, 1), (57, 1), (59, 2), (57, 1), (55, 1), (54, 1),
                       (52, 3), (59, 1), (62, 1), (59, 1), (57, 1), (55, 2)]},
    "f_major_high":   {"key": (5, "major"), "bpm": 105, "notes": [(77, .5), (76, .5), (74, 1), (72, .5), (70, 1.5), (72, 1),
                       (74, 1), (77, 2), (76, 1), (74, 1), (72, 1), (70, 1), (69, 1), (65, 2)]},
}

# How carefully the person hums.
STYLES = {
    "steady": {"detune": 0, "cents": 0, "jitter": 0.0, "glide": 0.0, "noise": 0.002, "loud": 0.0},
    "typical": {"detune": 15, "cents": 22, "jitter": 0.04, "glide": 0.06, "noise": 0.005, "loud": 0.25},
    "rough": {"detune": 35, "cents": 28, "jitter": 0.06, "glide": 0.09, "noise": 0.010, "loud": 0.4},
}


def make_hum(tune: dict, style: dict, seed: int) -> tuple[np.ndarray, list[dict]]:
    """The hum audio and the notes the person meant: [{'midi', 'start', 'dur'}] in seconds."""
    rng = np.random.default_rng(seed)
    beat = 60 / tune["bpm"]
    truth, t = [], 0.0
    for midi, beats in tune["notes"]:
        truth.append({"midi": midi, "start": t, "dur": beats * beat})
        t += beats * beat
    # where each note is actually sung: shifted by timing slop, pitched off by a few cents
    starts = [max(0.0, n["start"] + (rng.uniform(-1, 1) * style["jitter"] if i else 0)) for i, n in enumerate(truth)]
    ends = starts[1:] + [truth[-1]["start"] + truth[-1]["dur"]]
    lead, tail = 0.25, 0.25
    total = int(SR * (lead + ends[-1] + tail))
    f = np.zeros(total)
    amp = np.zeros(total)
    for i, n in enumerate(truth):
        cents = style["detune"] + rng.uniform(-1, 1) * style["cents"]
        hz = 440 * 2 ** ((n["midi"] + cents / 100 - 69) / 12)
        a, b = int(SR * (lead + starts[i])), int(SR * (lead + ends[i]))
        f[a:b] = hz
        level = 1 + rng.uniform(-1, 1) * style["loud"]
        seg = np.arange(b - a) / SR
        dur = (b - a) / SR
        # a short dip between notes, as in "mm-mm", so repeated notes are heard as two
        env = np.minimum(1, seg / 0.04) * np.minimum(1, (dur - seg) / 0.05)
        amp[a:b] = level * np.maximum(env, 0.15 if i else 0)
    f[: int(SR * lead)] = f[int(SR * lead)]
    f[int(SR * (lead + ends[-1])):] = f[int(SR * (lead + ends[-1])) - 1]
    if style["glide"]:  # the voice slides into each note instead of jumping
        k = int(SR * style["glide"])
        f = np.exp(np.convolve(np.log(f), np.ones(k) / k, mode="same"))
    t_all = np.arange(total) / SR
    f = f * (1 + 0.004 * np.sin(2 * np.pi * 5.5 * t_all))              # vibrato
    phase = 2 * np.pi * np.cumsum(f) / SR
    tone = 0.6 * np.sin(phase) + 0.25 * np.sin(2 * phase) + 0.1 * np.sin(3 * phase)
    y = 0.3 * tone * amp + style["noise"] * rng.standard_normal(total)
    return y.astype("float32"), truth


def align(truth: list[int], song: list[int], shift: int) -> list[tuple[int, int]]:
    """Longest in-order matching of truth pitches (+shift) to song pitches: the pairs (truth index, song index)."""
    n, m = len(truth), len(song)
    L = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            L[i, j] = L[i + 1, j + 1] + 1 if truth[i] + shift == song[j] else max(L[i + 1, j], L[i, j + 1])
    pairs, i, j = [], 0, 0
    while i < n and j < m:
        if truth[i] + shift == song[j]:
            pairs.append((i, j))
            i, j = i + 1, j + 1
        elif L[i + 1, j] >= L[i, j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def best_match(truth: list[int], song: list[int]) -> tuple[int, list[tuple[int, int]]]:
    """The octave or semitone shift that lines up the most notes, and the matched pairs."""
    best_shift, pairs = 0, []
    for shift in range(-25, 26):
        p = align(truth, song, shift)
        if len(p) > len(pairs) or (len(p) == len(pairs) and abs(shift) < abs(best_shift)):
            best_shift, pairs = shift, p
    return best_shift, pairs


def measure_song(truth: list[dict], tune: dict, song: dict) -> dict:
    eighth = 60 / song["bpm"] / 2
    hook0 = song["sections"].index("hook") * 8
    first = [n for n in song["notes"] if n.part == "melody" and hook0 <= n.start < hook0 + song["motif_bars"] * 8]
    first.sort(key=lambda n: n.start)
    sp = [n.pitch for n in first]
    tp = [n["midi"] for n in truth]
    best_shift, pairs = best_match(tp, sp)
    on_time = None
    if len(pairs) >= 2:
        ht = np.array([truth[i]["start"] for i, _ in pairs]); ht -= ht[0]
        st = np.array([(first[j].start - hook0) * eighth for _, j in pairs]); st -= st[0]
        ratio = float(np.dot(ht, st) / np.dot(ht, ht))  # the song's speed relative to the hum
        on_time = float(np.mean(np.abs(st - ratio * ht) <= eighth / 2 + 1e-6))
    tonic, mode = tune["key"]
    expected = f"{NOTE_NAMES[(tonic + best_shift) % 12]} {mode}"
    return {"notes_right": len(pairs) / len(tp), "extra_notes": max(0, len(sp) - len(tp)) / len(tp),
            "notes_changed": (song["notes_moved_into_key"] + song["notes_moved_onto_chord"]) / len(tp),
            "rhythm_on_time": on_time, "key_right": float(song["key"] == expected),
            "song_key": song["key"], "expected_key": expected, "song_bpm": round(song["bpm"], 1),
            "hook_seconds": (hook0 * eighth, (hook0 + song["motif_bars"] * 8) * eighth)}


def notes_found(truth: list[dict], audio: np.ndarray) -> float:
    import arrange
    return len(best_match([n["midi"] for n in truth], [n["midi"] for n in arrange.extract_notes(audio)])[1]) / len(truth)


def run(engine: Path) -> dict:
    sys.path.insert(0, str(engine))
    import producer

    only_tune = {"piano": {"on": False}, "guitar": {"on": False}, "drums": {"on": False}}
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cases = [(t, s) for t in TUNES for s in STYLES]
        for k, (tname, sname) in enumerate(cases):
            y, truth = make_hum(TUNES[tname], STYLES[sname], seed=k)
            t0 = time.perf_counter()
            try:
                summary = producer.produce(y, tmp / f"song{k}", 30, seed=1)
            except ValueError as e:  # the producer couldn't find a tune: everything counts as missed
                rows.append({"tune": tname, "style": sname, "failed": str(e), "notes_heard": notes_found(truth, y),
                             "notes_right": 0.0, "notes_in_audio": 0.0, "key_right": 0.0})
                continue
            secs = time.perf_counter() - t0
            song = producer.build(y, 30, producer.load_sops(), 1)   # same inputs, same song: the notes as data
            r = measure_song(truth, TUNES[tname], song)
            checks = summary["checks"]
            r |= {"tune": tname, "style": sname, "seconds": secs, "notes_heard": notes_found(truth, y),
                  "rules_passed": sum(c["ok"] for c in checks) / len(checks)}
            # listen to the tune track on its own, over the first time the hum is played
            producer.produce(y, tmp / f"tune{k}", 30, seed=1, tracks=only_tune)
            audio, sr = sf.read(tmp / f"tune{k}" / "song.wav", dtype="float32", always_2d=True)
            a, b = r.pop("hook_seconds")
            r["notes_in_audio"] = notes_found(truth, audio.mean(axis=1)[int(sr * a): int(sr * (b + 0.5))]) \
                if sr == SR else None
            rows.append(r)

    def avg(key, style=None):
        v = [r[key] for r in rows if r.get(key) is not None and (style is None or r["style"] == style)]
        return round(statistics.mean(v), 3) if v else None

    keys = ("notes_heard", "notes_right", "notes_changed", "notes_in_audio", "extra_notes", "rhythm_on_time",
            "key_right", "rules_passed", "seconds")
    return {
        "hums": len(rows), "song_seconds": 30,
        "overall": {k: avg(k) for k in keys},
        "by_style": {s: {k: avg(k, s) for k in keys} for s in STYLES},
        "machine": f"{platform.machine()} macOS {platform.mac_ver()[0]}",
        "rows": rows,
    }


LABELS = [("notes_heard", "Hummed notes the app picks up", True),
          ("notes_right", "Hummed notes the song's tune plays", True),
          ("notes_changed", "  changed by the producer to fit the key or chords", None),
          ("notes_in_audio", "Hummed notes heard in the rendered tune", True),
          ("rhythm_on_time", "Notes on time", True), ("key_right", "Key found", True),
          ("extra_notes", "Extra notes, per hummed note", False), ("rules_passed", "Music rules passed", True)]


def pct(v):
    return "–" if v is None else f"{v * 100:.0f}%"


def markdown(res: dict, prev: dict | None, prev_name: str, where: str) -> str:
    o, p = res["overall"], (prev or {}).get("overall", {})
    head = "| | This release | " + (f"{prev_name} | Change |" if prev else "") + " Steady | Typical | Rough |"
    out = ["## How closely the song follows the hum", "",
           f"Measured on {res['hums']} synthetic hums (5 tunes, each hummed steadily, typically and roughly), "
           f"{res['song_seconds']} s songs, {where}. Real hums usually score a little lower. "
           "The tune may move by octaves or a semitone; it still counts as the same tune.", "",
           head, "|" + "---|" * (head.count("|") - 1)]
    drops = []
    for key, label, higher_better in LABELS:
        row = f"| {label} | **{pct(o[key])}** |"
        if prev:
            pv = p.get(key)
            if pv is None or o[key] is None:
                row += f" {pct(pv)} | |"
            else:
                d = (o[key] - pv) * 100
                row += f" {pct(pv)} | {d:+.0f} pts |"
                if higher_better is not None and (d < -3 if higher_better else d > 3):
                    drops.append(label.strip())
        row += "".join(f" {pct(res['by_style'][s][key])} |" for s in STYLES)
        out.append(row)
    out += ["", f"A 30 s song with every instrument takes {o['seconds'] or 0:.1f} s to make on the build machine "
                f"({res['machine']}). `bench/hum_accuracy.py` explains each number; run it yourself the same way."]
    if drops:
        out += ["", "**Worse than the previous release by more than 3 points:** " + ", ".join(drops) + "."]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--engine", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--compare", type=Path, help="the previous release's results (JSON) to show next to these")
    ap.add_argument("--compare-name", default="Previous release")
    ap.add_argument("--where", default="on this repository's engine", help="where it ran, for the notes")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--markdown", type=Path)
    a = ap.parse_args()
    res = run(a.engine.resolve())
    prev = json.loads(a.compare.read_text()) if a.compare and a.compare.exists() else None
    md = markdown(res, prev, a.compare_name, a.where)
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))
    if a.markdown:
        a.markdown.write_text(md)
    print(md)
    for r in res["rows"]:
        print(f"{r['tune']:15s} {r['style']:8s} notes {pct(r['notes_right']):>4s}  on time {pct(r.get('rhythm_on_time')):>4s}  "
              f"key {r.get('song_key', '-'):9s} (meant {r.get('expected_key', '-')})  "
              f"picked up {pct(r['notes_heard'])}  in audio {pct(r.get('notes_in_audio'))}"
              + (f"  FAILED: {r['failed']}" if "failed" in r else ""))


if __name__ == "__main__":
    main()
