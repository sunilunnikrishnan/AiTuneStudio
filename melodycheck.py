"""Measure how closely a generated song follows the hum it was made from.

Method: track the pitch of the hum (pYIN), turn it into a pitch-class (note name) per frame,
and compare it with the strongest pitch classes in the song (chroma). The song is allowed to be
in another key (all 12 transpositions are tried) and to drift slightly in time (+/- 0.5 s).

Score = share of hummed frames whose note is among the song's 2 strongest notes at that moment.
A random match is about 2/12 = 17%, so look at the score relative to that, and to a baseline
song that was not made from this hum.

Usage:
    .venv/bin/python melodycheck.py SOURCE.wav SONG.wav [SONG2.wav ...]
SOURCE is the audio the music model received (for example A_source.wav).
"""
from __future__ import annotations

import sys
from pathlib import Path

import librosa
import numpy as np

SR = 22050
HOP = 512
FPS = SR / HOP


def hum_pitch_classes(path: Path) -> np.ndarray:
    """Pitch class (0-11) for each frame, -1 where the hum is silent or unpitched."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=1047, sr=SR, hop_length=HOP)
    pc = np.full(len(f0), -1)
    ok = voiced & ~np.isnan(f0)
    pc[ok] = np.round(librosa.hz_to_midi(f0[ok])).astype(int) % 12
    return pc


def song_chroma(path: Path) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR, mono=True)
    # remove most drums so the chroma follows the pitched instruments
    harm = librosa.effects.harmonic(y, margin=3.0)
    c = librosa.feature.chroma_cqt(y=harm, sr=SR, hop_length=HOP)
    return c / (c.max(axis=0, keepdims=True) + 1e-9)


def score(source: Path, song: Path, top: int = 2, max_shift_s: float = 0.5) -> dict:
    pc = hum_pitch_classes(source)
    ch = song_chroma(song)
    n = min(len(pc), ch.shape[1])
    pc, ch = pc[:n], ch[:, :n]
    voiced = np.where(pc >= 0)[0]
    if len(voiced) < 20:
        return {"score": None, "note": "no pitched hum found"}
    ranks = np.argsort(-ch, axis=0)[:top]  # strongest pitch classes per frame
    best = (-1.0, 0, 0)
    max_shift = int(max_shift_s * FPS)
    for transpose in range(12):
        target = (pc + transpose) % 12
        for shift in range(-max_shift, max_shift + 1, 2):
            idx = voiced + shift
            idx = idx[(idx >= 0) & (idx < n)]
            src = target[idx - shift]
            hit = (ranks[:, idx] == src).any(axis=0).mean()
            if hit > best[0]:
                best = (float(hit), transpose, shift)
    return {"score": round(best[0] * 100, 1), "transpose_semitones": best[1],
            "time_shift_s": round(best[2] / FPS, 2), "chance": round(top / 12 * 100, 1)}


if __name__ == "__main__":
    src = Path(sys.argv[1])
    for s in sys.argv[2:]:
        print(f"{Path(s).name:40s}", score(src, Path(s)))
