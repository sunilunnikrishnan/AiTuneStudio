"""Render a hum as a clean synth melody (a "guide track") from its pitch track."""
from __future__ import annotations
import librosa, numpy as np, soundfile as sf
from scipy.ndimage import median_filter

SR = 48000

def render_guide(y: np.ndarray, sr: int = SR, snap: bool = True) -> np.ndarray:
    """Follow the hum's pitch and loudness with a soft, bright tone. Notes are snapped to the nearest semitone."""
    y22 = librosa.resample(y, orig_sr=sr, target_sr=22050)
    hop = 256
    f0, voiced, _ = librosa.pyin(y22, fmin=65, fmax=1047, sr=22050, hop_length=hop)
    ok = voiced & ~np.isnan(f0)
    midi = np.where(ok, librosa.hz_to_midi(np.nan_to_num(f0, nan=100.0)), np.nan)
    if snap:
        m = midi.copy(); m[~ok] = 0
        m = median_filter(np.round(m), size=7)   # hold notes, remove wobble
        midi = np.where(ok, m, np.nan)
    rms = librosa.feature.rms(y=y22, frame_length=1024, hop_length=hop)[0][:len(midi)]
    amp = np.where(ok, np.clip(rms / (np.percentile(rms[ok], 90) + 1e-9), 0, 1), 0.0) if ok.any() else np.zeros(len(midi))
    # frame values -> sample values
    t_frames = np.arange(len(midi)) * hop / 22050
    t = np.arange(int(len(y) / sr * SR)) / SR
    hz = np.interp(t, t_frames, librosa.midi_to_hz(np.nan_to_num(midi, nan=60)))
    a = np.interp(t, t_frames, amp)
    a = np.convolve(a, np.ones(int(0.015 * SR)) / int(0.015 * SR), mode="same")  # 15 ms smoothing, no clicks
    phase = 2 * np.pi * np.cumsum(hz) / SR
    tone = 0.6 * np.sin(phase) + 0.25 * np.sin(2 * phase) + 0.1 * np.sin(3 * phase)
    out = (tone * a).astype(np.float32)
    return out / (np.abs(out).max() + 1e-9) * 0.8

if __name__ == "__main__":
    import sys
    y, sr = sf.read(sys.argv[1], dtype="float32")
    if y.ndim > 1: y = y.mean(axis=1)
    sf.write(sys.argv[2], render_guide(y, sr), SR)
