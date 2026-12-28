"""Analysis of a recording: separate speech from humming, and describe the hum.

Everything here runs locally. Speech recognition is Whisper (MLX build).
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import models

# Never contact Hugging Face once the speech model is on this Mac (no update checks), so the app runs fully offline.
# The app downloads it into its own models folder; development may still use the Hugging Face cache.
if models.ready(models.WHISPER) or (Path.home() / ".cache/huggingface/hub/models--mlx-community--whisper-large-v3-turbo").exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import librosa
import numpy as np
import soundfile as sf

SR = 48000
WHISPER_REPO = str(models.folder(models.WHISPER)) if models.ready(models.WHISPER) else "mlx-community/whisper-large-v3-turbo"
MIN_SEGMENT_LOGPROB, MIN_SEGMENT_WORDPROB = -1.0, 0.6
MAX_WORD_SECONDS, MIN_WORD_PROB = 1.6, 0.25  # longer or less certain "words" are treated as hum
PAD_BEFORE, PAD_AFTER = 0.10, 0.20  # seconds of margin cut around each spoken word
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def load_any(path: Path) -> np.ndarray:
    """Decode any audio file to mono float32 at 48 kHz (ffmpeg does the decoding)."""
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "x.wav"
        r = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-ar", str(SR), "-ac", "1", str(wav)],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise ValueError(f"cannot read audio: {r.stderr.strip()[:200]}")
        y, _ = sf.read(wav, dtype="float32")
    return y


def transcribe(path: Path) -> dict:
    """Return {'text': str, 'words': [{'word','start','end'}]}."""
    import mlx_whisper

    r = mlx_whisper.transcribe(
        str(path), path_or_hf_repo=WHISPER_REPO, word_timestamps=True,
        condition_on_previous_text=False,  # stops hallucinated words carrying over during humming
        no_speech_threshold=0.6,
    )
    words = []
    for seg in r["segments"]:
        if seg.get("no_speech_prob", 0) > 0.8:
            continue
        seg_words = seg.get("words", [])
        word_prob = sum(float(w.get("probability", 0)) for w in seg_words) / max(len(seg_words), 1)
        # Real speech: log-probability around -0.3 and word probability above 0.85 in our tests.
        # Words Whisper invents from humming: log-probability below -4 and word probability below 0.6.
        if seg.get("avg_logprob", 0) < MIN_SEGMENT_LOGPROB or word_prob < MIN_SEGMENT_WORDPROB:
            continue
        for w in seg.get("words", []):
            dur = float(w["end"]) - float(w["start"])
            # Real spoken words are short. A "word" that lasts seconds is humming or singing that
            # Whisper mistook for a word, so it stays in the hum.
            if dur > MAX_WORD_SECONDS or float(w.get("probability", 1.0)) < MIN_WORD_PROB:
                continue
            words.append({"word": w["word"].strip(), "start": float(w["start"]), "end": float(w["end"])})
    words = _drop_sung_syllables(words)
    text = " ".join(w["word"] for w in words).strip()
    # Whisper invents these phrases on audio with no speech (humming, breathing, silence).
    if " ".join(_norm(w["word"]) for w in words).strip() in _HALLUCINATIONS:
        return {"text": "", "words": []}
    return {"text": text, "words": words}


_HALLUCINATIONS = {
    "thank you", "thanks", "thank you very much", "thanks for watching", "thank you for watching",
    "you", "bye", "bye bye", "okay", "so", "the end", "subtitles by the amaraorg community",
}


def _norm(word: str) -> str:
    return "".join(c for c in word.lower() if c.isalpha())


def _drop_sung_syllables(words: list[dict], min_run: int = 3) -> list[dict]:
    """"do do do", "la la la", "na na na": the same short word three or more times in a row is a sung
    melody, not speech. Those words stay in the hum."""
    out, i = [], 0
    while i < len(words):
        j = i
        while j + 1 < len(words) and _norm(words[j + 1]["word"]) == _norm(words[i]["word"]) and _norm(words[i]["word"]):
            j += 1
        if j - i + 1 >= min_run:
            i = j + 1  # skip the whole run
        else:
            out.extend(words[i:j + 1])
            i = j + 1
    return out


def remove_speech(y: np.ndarray, words: list[dict], min_keep: float = 0.4) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Cut the spoken words out of the audio. Returns (hum_only, removed_spans)."""
    n = len(y)
    keep = np.ones(n, dtype=bool)
    spans: list[tuple[float, float]] = []
    for w in words:
        s, e = max(0.0, w["start"] - PAD_BEFORE), min(n / SR, w["end"] + PAD_AFTER)
        if spans and s <= spans[-1][1] + 0.25:  # merge words that are close together
            spans[-1] = (spans[-1][0], max(spans[-1][1], e))
        else:
            spans.append((s, e))
    for s, e in spans:
        keep[int(s * SR):int(e * SR)] = False
    # collect kept pieces, drop slivers, and join with a short fade to avoid clicks
    pieces, i = [], 0
    while i < n:
        if keep[i]:
            j = i
            while j < n and keep[j]:
                j += 1
            if (j - i) / SR >= min_keep:
                pieces.append(y[i:j].copy())
            i = j
        else:
            i += 1
    if not pieces:
        return np.zeros(0, dtype=np.float32), spans
    fade = int(0.02 * SR)
    for p in pieces:
        if len(p) > 2 * fade:
            p[:fade] *= np.linspace(0, 1, fade)
            p[-fade:] *= np.linspace(1, 0, fade)
    return np.concatenate(pieces), spans


def trim_silence(y: np.ndarray, top_db: float = 35) -> np.ndarray:
    t, _ = librosa.effects.trim(y, top_db=top_db)
    return t


# Krumhansl-Schmuckler key profiles
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _estimate_key(midi: np.ndarray) -> tuple[str, float]:
    hist = np.bincount((np.round(midi).astype(int)) % 12, minlength=12).astype(float)
    if hist.sum() == 0:
        return "unknown", 0.0
    best, best_score, scores = ("unknown", -2.0), -2.0, []
    for mode, prof in (("major", _MAJOR), ("minor", _MINOR)):
        for k in range(12):
            c = float(np.corrcoef(hist, np.roll(prof, k))[0, 1])
            scores.append(c)
            if c > best_score:
                best_score, best = c, (f"{NOTE_NAMES[k]} {mode}", c)
    return best[0], round(float(best[1]), 2)


def hum_features(y: np.ndarray) -> dict:
    """Measurements that describe how the hum behaves musically."""
    dur = len(y) / SR
    y22 = librosa.resample(y, orig_sr=SR, target_sr=22050)
    f0, voiced, _ = librosa.pyin(y22, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"), sr=22050)
    hop = 512 / 22050
    ok = voiced & ~np.isnan(f0)
    out: dict = {"duration_s": round(dur, 1), "voiced_ratio": round(float(ok.mean()), 2) if len(ok) else 0.0}
    if ok.sum() < 10:
        out["note"] = "almost no pitched sound found"
        return out
    midi = librosa.hz_to_midi(f0[ok])
    lo, med, hi = np.percentile(midi, [10, 50, 90])
    name = lambda m: f"{NOTE_NAMES[int(round(m)) % 12]}{int(round(m)) // 12 - 1}"
    out.update(
        pitch_low=name(lo), pitch_median=name(med), pitch_high=name(hi),
        range_semitones=int(round(hi - lo)),
    )
    # contour: compare first and second half
    idx = np.where(ok)[0]
    half = len(f0) // 2
    a, b = midi[idx < half], midi[idx >= half]
    if len(a) and len(b):
        d = float(np.median(b) - np.median(a))
        out["contour"] = "rises" if d > 1.5 else "falls" if d < -1.5 else "stays level"
    # phrases = pitched stretches separated by gaps of at least 0.25 s
    gap_frames = int(0.25 / hop)
    phrases, start, last = [], None, None
    for i in idx:
        if start is None:
            start = last = i
        elif i - last > gap_frames:
            phrases.append((start, last)); start = last = i
        else:
            last = i
    if start is not None:
        phrases.append((start, last))
    out["phrases"] = len(phrases)
    out["avg_phrase_s"] = round(float(np.mean([(e - s) * hop for s, e in phrases])), 1) if phrases else 0.0
    # note changes per second: how busy the melody is
    steps = np.abs(np.diff(np.round(midi)))
    out["pitch_changes_per_s"] = round(float((steps >= 1).sum() / max(dur * out["voiced_ratio"], 0.1)), 1)
    out["avg_step_semitones"] = round(float(steps.mean()), 1) if len(steps) else 0.0
    key, conf = _estimate_key(midi)
    out["key_guess"], out["key_confidence"] = key, conf
    try:
        tempo = float(np.atleast_1d(librosa.beat.beat_track(y=y22, sr=22050)[0])[0])
        out["tempo_guess_bpm"] = int(round(tempo))
    except Exception:
        pass
    rms = librosa.feature.rms(y=y22)[0]
    out["loudness_variation_db"] = round(float(20 * np.log10((np.percentile(rms, 95) + 1e-6) / (np.percentile(rms, 20) + 1e-6))), 1)
    return out


def analyze_recording(path: Path, detect_speech: bool = True) -> dict:
    """Full analysis: transcript, hum-only audio, and hum features.

    With detect_speech=False the whole recording is treated as humming and Whisper is skipped."""
    y = load_any(path)
    tr = transcribe(path) if detect_speech else {"text": "", "words": []}
    hum, spans = remove_speech(y, tr["words"])
    hum = trim_silence(hum) if len(hum) else hum
    return {
        "transcript": tr["text"], "words": tr["words"], "removed_spans": spans,
        "hum_audio": hum, "features": hum_features(hum) if len(hum) else {"note": "no hum left after removing speech"},
    }


if __name__ == "__main__":
    import json
    import sys

    res = analyze_recording(Path(sys.argv[1]))
    if len(sys.argv) > 2:
        sf.write(sys.argv[2], res["hum_audio"], SR)
    print("TRANSCRIPT:", res["transcript"])
    print("REMOVED SPANS:", [(round(a, 2), round(b, 2)) for a, b in res["removed_spans"]])
    print("HUM SECONDS:", round(len(res["hum_audio"]) / SR, 2))
    print("FEATURES:", json.dumps(res["features"], indent=1))
