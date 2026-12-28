"""Synthetic test audio. Tests and builds never use real recordings: people's voices must not end up in the repository."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
# A short, simple tune in A minor, one note per half second, sung on a soft vowel-like tone with a little vibrato
TUNE = [57, 60, 62, 64, 62, 60, 57, 55, 57, 60, 64, 62, 60, 57]


def hum(seconds_per_note: float = 0.5, notes: list[int] | None = None, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = []
    for n in notes or TUNE:
        t = np.arange(int(SR * seconds_per_note)) / SR
        f = 440 * 2 ** ((n - 69) / 12) * (1 + 0.004 * np.sin(2 * np.pi * 5.5 * t))   # gentle vibrato
        phase = 2 * np.pi * np.cumsum(f) / SR
        tone = 0.6 * np.sin(phase) + 0.25 * np.sin(2 * phase) + 0.1 * np.sin(3 * phase)
        env = np.minimum(1, t / 0.04) * np.minimum(1, (seconds_per_note - t) / 0.06)
        out.append(0.3 * tone * env + 0.002 * rng.standard_normal(len(t)))
    return np.concatenate([np.zeros(SR // 4), *out, np.zeros(SR // 4)]).astype("float32")


def hum_wav(path: Path, **kw) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, hum(**kw), SR)
    return path
