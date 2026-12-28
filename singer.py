"""Vocals: write the vocal line from the SOPs, have SoulX-Singer sing it, and check the result.

    producer song (melody notes, tempo, key) + lyrics -> vocal line (sops/vocals.yaml) -> checks
        -> SoulX-Singer metadata -> sung vocal -> measured -> mixed over the instrumental
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import yaml

HERE = Path(__file__).parent
SOULX = HERE / "engines" / "soulx"
VOICES_DIR = HERE / "voices"
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
SR_SINGER = 24000


def note_num(name: str) -> int:
    return NOTE_NAMES.index(name[:-1]) + 12 * (int(name[-1]) + 1)


def load_sop() -> dict:
    return yaml.safe_load((HERE / "sops" / "vocals.yaml").read_text())


# ------------------------------------------------------------ phonemes

_g2p = None


def phonemes(word: str) -> str:
    """'pretty' -> 'en_P-R-IH1-T-IY0' (ARPAbet with stress, the format SoulX-Singer reads)."""
    global _g2p
    if _g2p is None:
        from g2p_en import G2p
        _g2p = G2p()
    phs = [p for p in _g2p(re.sub(r"[^A-Za-z']", "", word)) if re.fullmatch(r"[A-Z]+[0-2]?", p)]
    return "en_" + "-".join(phs) if phs else "<SP>"


def words_of(text: str) -> list[str]:
    return [w for w in re.findall(r"[A-Za-z']+", text)]


# ------------------------------------------------------------ voice references

def build_voice(name: str, clip: Path, max_seconds: float = 9.0) -> Path:
    """Turn an a cappella clip into a voice reference: trimmed audio + its note/word transcript."""
    import mlx_whisper

    import analyze

    out = VOICES_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    y, _ = librosa.load(clip, sr=SR_SINGER, mono=True)
    r = mlx_whisper.transcribe(str(clip), path_or_hf_repo=analyze.WHISPER_REPO, word_timestamps=True,
                               condition_on_previous_text=False, language="en")
    words = [w for s in r["segments"] for w in s.get("words", [])]
    words = [w for w in words if words_of(w["word"])]
    if not words:
        raise ValueError("no words found in the voice clip")
    start = max(0.0, words[0]["start"] - 0.1)
    keep = [w for w in words if w["end"] - start <= max_seconds]
    end = keep[-1]["end"] + 0.15
    seg = y[int(start * SR_SINGER):int(end * SR_SINGER)]
    f0, voiced, _ = librosa.pyin(seg, fmin=70, fmax=1000, sr=SR_SINGER, frame_length=1920, hop_length=480)
    times = np.arange(len(f0)) * 480 / SR_SINGER
    notes, t, last_pitch = [], 0.0, 60
    for i, w in enumerate(keep):
        ws, we = w["start"] - start, w["end"] - start
        if ws - t > 0.12:
            notes.append(("<SP>", "<SP>", ws - t, 0, 1))
        elif ws > t:
            ws = t  # close tiny gaps
        nxt = (keep[i + 1]["start"] - start) if i + 1 < len(keep) else we
        we = nxt if nxt - we < 0.12 else we
        m = (times >= ws) & (times < we) & voiced & ~np.isnan(f0)
        pitch = int(round(float(np.median(librosa.hz_to_midi(f0[m]))))) if m.sum() >= 2 else last_pitch
        last_pitch = pitch
        word = words_of(w["word"])[0]
        notes.append((word, phonemes(word), we - ws, pitch, 2))
        t = we
    if len(seg) / SR_SINGER - t > 0.05:
        notes.append(("<SP>", "<SP>", len(seg) / SR_SINGER - t, 0, 1))
    # pitch trackers sometimes jump an octave; fold such notes back toward the voice's typical pitch
    med = float(np.median([n[3] for n in notes if n[3] > 0]))
    fixed = []
    for n in notes:
        p = n[3]
        while p > 0 and p - med > 7:
            p -= 12
        while p > 0 and med - p > 7:
            p += 12
        fixed.append((n[0], n[1], n[2], p, n[4]))
    notes = fixed
    sf.write(out / "reference.wav", seg, SR_SINGER)
    meta = [{
        "index": name, "language": "English", "time": [0, int(round(len(seg) / SR_SINGER * 1000))],
        "text": " ".join(n[0] for n in notes), "phoneme": " ".join(n[1] for n in notes),
        "duration": " ".join(f"{n[2]:.3f}" for n in notes), "note_pitch": " ".join(str(n[3]) for n in notes),
        "note_type": " ".join(str(n[4]) for n in notes),
    }]
    (out / "reference.json").write_text(json.dumps(meta, indent=1))
    pitched = [n[3] for n in notes if n[3] > 0]
    info = {"source": str(clip), "seconds": round(len(seg) / SR_SINGER, 2), "words": " ".join(n[0] for n in notes if n[4] == 2),
            "typical_pitch": NOTE_NAMES[int(np.median(pitched)) % 12] + str(int(np.median(pitched)) // 12 - 1)}
    (out / "voice.json").write_text(json.dumps(info, indent=1))
    return out


# ------------------------------------------------------------ the vocal line

def vocal_line(song: dict, sop: dict, voice: str) -> list[dict]:
    """Notes the singer will sing, from the hum melody, following the singing SOP.
    Returns [{'start','dur','pitch','bar'}] in eighths, sorted."""
    mel = sorted([n for n in song["notes"] if n.part == "melody"], key=lambda n: n.start)
    line = [{"start": int(n.start), "dur": int(n.dur), "pitch": n.pitch, "bar": int(n.start // 8)} for n in mel if n.dur >= 1]
    # range: move the whole line by octaves so its middle sits in the voice's range, then fold outliers
    rng = sop["voices"][voice]["range"]
    lo, hi = note_num(rng["low"]), note_num(rng["high"])
    med = float(np.median([n["pitch"] for n in line]))
    shift = int(round(((lo + hi) / 2 - med) / 12)) * 12
    for n in line:
        n["pitch"] += shift
        while n["pitch"] < lo:
            n["pitch"] += 12
        while n["pitch"] > hi:
            n["pitch"] -= 12
        n["octave_shift"] = n["pitch"] - next(m.pitch for m in mel if int(m.start) == n["start"])
    # breath: at least one eighth of rest every 2 bars
    i, last_rest_end = 0, line[0]["start"] if line else 0
    while i < len(line):
        n = line[i]
        nxt_start = line[i + 1]["start"] if i + 1 < len(line) else None
        gap_after = (nxt_start - (n["start"] + n["dur"])) if nxt_start is not None else 99
        if gap_after >= 1:
            last_rest_end = n["start"] + n["dur"] + gap_after
        elif n["start"] + n["dur"] - last_rest_end >= 16:
            if n["dur"] >= 2:            # shorten this note by one eighth to make room for a breath
                n["dur"] -= 1
                last_rest_end = n["start"] + n["dur"] + 1
            elif i + 1 < len(line):      # or drop a short note to breathe
                line.pop(i)
                last_rest_end = n["start"] + 1
                continue
        i += 1
    # phrase ends: let the last note ring one eighth longer when that still leaves an eighth of breath
    for k, n in enumerate(line):
        nxt = line[k + 1]["start"] if k + 1 < len(line) else n["start"] + n["dur"] + 4
        gap = nxt - (n["start"] + n["dur"])
        if gap >= 2 and n["dur"] < 2:
            n["dur"] += 1
    return line


def phrases_of(line: list[dict]) -> list[list[dict]]:
    out, cur = [], []
    for n in line:
        if cur and n["start"] > cur[-1]["start"] + cur[-1]["dur"]:
            out.append(cur)
            cur = []
        cur.append(n)
    if cur:
        out.append(cur)
    return out


def fit_words(phrases: list[list[dict]], lines: list[str]) -> list[list[tuple[str, int]]]:
    """Give every note a word (type 2) or a hold of the previous word (type 3)."""
    out = []
    for ph, text in zip(phrases, lines + [""] * len(phrases)):
        ws = words_of(text) or ["ooh"]
        ws = ws[:len(ph)]                       # too many words: the extras are cut (the checker reports it)
        holds = len(ph) - len(ws)
        # holds go on the longest notes after a word, starting from the end of the phrase
        assign = [(w, 2) for w in ws]
        order = sorted(range(len(assign)), key=lambda k: -ph[k]["dur"])
        extra = []
        for k in range(holds):
            extra.append(order[k % len(order)])
        seq = []
        for k, (w, t) in enumerate(assign):
            seq.append((w, 2))
            seq.extend([(w, 3)] * extra.count(k))
        out.append(seq[:len(ph)])
    return out


# ------------------------------------------------------------ checks

def check_line(line: list[dict], words: list[list[tuple[str, int]]], song: dict, sop: dict, voice: str,
               mel_pitches: dict) -> list[dict]:
    res = []
    rng = sop["voices"][voice]["range"]
    lo, hi = note_num(rng["low"]), note_num(rng["high"])
    scale = {(song["tonic"] + s) % 12 for s in ([0, 2, 3, 5, 7, 8, 10] if song["mode"] == "minor" else [0, 2, 4, 5, 7, 9, 11])}
    res.append({"rule": "voc_range", "ok": all(lo <= n["pitch"] <= hi for n in line), "detail": f"{rng['low']}-{rng['high']}"})
    res.append({"rule": "voc_in_key", "ok": all(n["pitch"] % 12 in scale for n in line), "detail": ""})
    res.append({"rule": "voc_on_grid", "ok": all(float(n["start"]).is_integer() and float(n["dur"]).is_integer() for n in line), "detail": ""})
    worst, last = 0, line[0]["start"] if line else 0
    for a, b in zip(line, line[1:] + [None]):
        end = a["start"] + a["dur"]
        if b is None or b["start"] > end:
            worst = max(worst, end - last)
            last = b["start"] if b else end
    res.append({"rule": "voc_breath", "ok": worst <= 16, "detail": f"longest stretch without a breath: {worst / 8:.1f} bars"})
    res.append({"rule": "voc_with_melody", "ok": all((n["pitch"] - mel_pitches[n["start"]]) % 12 == 0 for n in line), "detail": ""})
    n_notes = sum(len(p) for p in phrases_of(line))
    n_assigned = sum(len(w) for w in words)
    res.append({"rule": "voc_words_fit", "ok": n_assigned == n_notes and all(w[0][1] == 2 for w in words if w),
                "detail": f"{n_assigned}/{n_notes} notes have a word"})
    ends = [p[-1]["dur"] >= 2 for p in phrases_of(line)]
    res.append({"rule": "voc_phrase_end_long", "ok": all(ends), "detail": f"{sum(ends)}/{len(ends)} phrases end on a long note"})
    enforced = {r["id"] for r in sop["rules"] if r.get("enforced")}
    for r in res:
        r["enforced"] = r["rule"] in enforced
    return res


# ------------------------------------------------------------ singing

def target_metadata(line: list[dict], words: list[list[tuple[str, int]]], bpm: float) -> list[dict]:
    """One SoulX-Singer segment per phrase, placed at its exact time in the song."""
    e = 60 / bpm / 2
    segs = []
    for k, (ph, ws) in enumerate(zip(phrases_of(line), words)):
        lead = 0.1
        t0 = ph[0]["start"] * e - lead
        items = [("<SP>", "<SP>", lead, 0, 1)]
        for n, (w, typ) in zip(ph, ws):
            items.append((w, phonemes(w), n["dur"] * e, n["pitch"], typ))
        items.append(("<SP>", "<SP>", 0.1, 0, 1))
        total = sum(x[2] for x in items)
        segs.append({
            "index": f"phrase_{k}", "language": "English",
            "time": [int(round(t0 * 1000)), int(round((t0 + total) * 1000))],
            "text": " ".join(x[0] for x in items), "phoneme": " ".join(x[1] for x in items),
            "duration": " ".join(f"{x[2]:.4f}" for x in items),
            "note_pitch": " ".join(str(x[3]) for x in items), "note_type": " ".join(str(x[4]) for x in items),
        })
    return segs


def sing(segments: list[dict], voice: str, out_dir: Path) -> Path:
    ref = (VOICES_DIR / voice).resolve()
    out_dir = out_dir.resolve()
    tgt = out_dir / "vocal_score.json"
    tgt.write_text(json.dumps(segments, indent=1))
    run_dir = out_dir / "singer"
    cmd = [str(SOULX / ".venv" / "bin" / "python"), "-m", "cli.inference", "--device", "mps",
           "--model_path", "pretrained_models/SoulX-Singer/model.pt", "--config", "soulxsinger/config/soulxsinger.yaml",
           "--prompt_wav_path", str(ref / "reference.wav"), "--prompt_metadata_path", str(ref / "reference.json"),
           "--target_metadata_path", str(tgt), "--phoneset_path", "soulxsinger/utils/phoneme/phone_set.json",
           "--save_dir", str(run_dir), "--control", "score", "--pitch_shift", "0"]
    env = {"PYTHONPATH": str(SOULX), "PYTORCH_ENABLE_MPS_FALLBACK": "1", "PATH": "/usr/bin:/bin:/opt/homebrew/bin",
           "HOME": str(Path.home())}
    r = subprocess.run(cmd, cwd=SOULX, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("singer failed: " + (r.stderr or r.stdout)[-600:])
    return run_dir / "generated.wav"


def measure(vocal: Path, line: list[dict], lyrics_words: list[str], bpm: float) -> dict:
    """How well the singer sang what it was given."""
    import mlx_whisper

    import analyze

    y, _ = librosa.load(vocal, sr=22050, mono=True)
    f0, v, _ = librosa.pyin(y, fmin=70, fmax=1000, sr=22050, hop_length=256)
    times = librosa.times_like(f0, sr=22050, hop_length=256)
    e = 60 / bpm / 2
    errs = []
    for n in line:
        a, b = n["start"] * e, (n["start"] + n["dur"]) * e
        m = (times >= a + 0.25 * (b - a)) & (times < a + 0.75 * (b - a)) & v & ~np.isnan(f0)
        if m.sum() >= 3:
            errs.append(float(np.median(librosa.hz_to_midi(f0[m]))) - n["pitch"])
    errs = np.array(errs)
    w = mlx_whisper.transcribe(str(vocal), path_or_hf_repo=analyze.WHISPER_REPO, condition_on_previous_text=False, language="en")
    heard = set(x.lower() for x in words_of(w["text"]))
    want = set(x.lower() for x in lyrics_words)
    return {
        "notes_measured": int(len(errs)),
        "pitch_within_half_semitone": round(float(np.mean(np.abs(errs) < 0.5)), 2) if len(errs) else None,
        "average_cents_off": round(float(np.mean(np.abs(errs)) * 100)) if len(errs) else None,
        "words_understood": round(len(want & heard) / max(len(want), 1), 2),
        "whisper_heard": w["text"].strip(),
    }


def lufs(path: Path) -> float:
    import pyloudnorm
    y, sr = sf.read(path, dtype="float32")
    return float(pyloudnorm.Meter(sr).integrated_loudness(y))


def mix(instrumental: Path, vocal: Path, out: Path, sop: dict) -> dict:
    """Mix by the SOP: shape the vocal and the music, then set the vocal a measured number of dB above the music."""
    m = sop["mix"]
    v, mu = m["vocal"], m["music"]
    tmp_v, tmp_m = out.with_name("_vocal_shaped.wav"), out.with_name("_music_shaped.wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(vocal), "-af",
                    f"aresample=48000,highpass=f={v['high_pass_hz']},"
                    f"equalizer=f={v['presence_boost']['hz']}:t=q:w=1:g={v['presence_boost']['db']},"
                    f"acompressor=threshold={v['compression']['threshold_db']}dB:ratio={v['compression']['ratio']}:attack=5:release=80",
                    "-ac", "1", str(tmp_v)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(instrumental), "-af",
                    f"equalizer=f={mu['presence_dip']['hz']}:t=q:w=1:g={mu['presence_dip']['db']}", str(tmp_m)], check=True)
    music_l, vocal_l = lufs(tmp_m), lufs(tmp_v)
    gain = (music_l + m["vocal_over_music_db"]) - vocal_l
    duck = 10 ** (-mu["duck_under_vocal_db"] / 20)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_m), "-i", str(tmp_v), "-filter_complex",
                    f"[1:a]volume={gain:.2f}dB,asplit=2[v][key];"
                    f"[0:a][key]sidechaincompress=threshold=0.05:ratio=4:attack=20:release=250:makeup=1:level_sc=1[m];"
                    f"[m][v]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1:LRA=11",
                    "-ar", "48000", str(out)], check=True)
    vocal_after = vocal_l + gain
    report = {"music_lufs": round(music_l, 1), "vocal_lufs_before": round(vocal_l, 1), "vocal_gain_db": round(gain, 1),
              "vocal_over_music_db": round(vocal_after - music_l, 1), "duck_db": mu["duck_under_vocal_db"]}
    tmp_v.unlink(); tmp_m.unlink()
    return report
