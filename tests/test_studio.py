"""Automated tests for hum to tune: the producer, the SOP checker, and the studio API.

Run: .venv/bin/python -m pytest -q tests
They use synthetic hums only, need ffmpeg and fluidsynth on PATH and the SoundFont (scripts/get_soundfont.sh), and do not
need the AI models: speech recognition and the assistant are not called.
"""
from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import synth  # noqa: E402


@pytest.fixture(scope="module")
def sops():
    import producer
    return producer.load_sops()


@pytest.mark.parametrize("length", [15, 30, 60])
def test_hum_becomes_a_song_that_passes_every_rule(tmp_path, length):
    import producer
    s = producer.produce(synth.hum(), tmp_path / "song", length)
    failed = [c for c in s["checks"] if not c["ok"]]
    assert not failed, failed
    assert s["key"] == "A minor"
    assert abs(s["seconds"] - length) <= length * 0.35
    y, sr = sf.read(tmp_path / "song" / "song.wav")
    assert sr == 48000 and len(y) / sr > length * 0.6
    assert (tmp_path / "song" / "song.mid").stat().st_size > 200


def test_every_enforced_rule_is_checked(sops):
    import checker
    import producer
    song = producer.build(synth.hum(), 30, sops)
    ids = {c["rule"] for c in checker.check(song, sops)}
    vocal = {i for i in checker._enforced(sops) if i.startswith(("voc_", "mix_"))}   # parked singing rules (singer.py)
    assert ids == checker._enforced(sops) - vocal


def test_checker_catches_a_note_outside_the_key(sops):
    import checker
    import producer
    song = producer.build(synth.hum(), 30, sops)
    mel = next(n for n in song["notes"] if n.part == "melody")
    mel.pitch += 1   # A minor has no A#/C#-type neighbours for most notes: push one off the scale
    if mel.pitch % 12 in {(song["tonic"] + i) % 12 for i in sops["theory"]["scales"][song["mode"]]}:
        mel.pitch += 1
    res = {c["rule"]: c["ok"] for c in checker.check(song, sops)}
    assert res["in_key"] is False


def test_instruments_can_be_left_out(tmp_path):
    import producer
    tracks = {"piano": {"on": False}, "guitar": {"on": False}, "drums": {"on": False}}
    s = producer.produce(synth.hum(), tmp_path / "tune", 30, tracks=tracks)
    assert list(s["lanes"]) == ["tune"]
    assert all(c["ok"] for c in s["checks"])
    assert sum(c.get("skipped", False) for c in s["checks"]) >= 10


def test_tempo_request_stays_in_the_genre_range(tmp_path, sops):
    import producer
    t = sops["genre"]["tempo_bpm"]
    assert producer.produce(synth.hum(), tmp_path / "a", 30, bpm_override=200)["bpm"] == t["max"]
    assert producer.produce(synth.hum(), tmp_path / "b", 30, bpm_override=40)["bpm"] == t["min"]


# ------------------------------------------------------------------ the studio API (no AI models needed)

@pytest.fixture()
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import server
    monkeypatch.setattr(server, "OUT", tmp_path)
    sid = uuid.uuid4().hex[:8]
    (tmp_path / sid).mkdir()
    sf.write(tmp_path / sid / "hum.wav", synth.hum(), 48000)
    server._write_song(sid, {"id": sid, "name": "Test tune", "created": server._now(), "updated": server._now(),
                             "hum_seconds": 7.0, "said": "", "state": None, "latest": None})
    return TestClient(server.app), sid, tmp_path


STATE = {"seed": 1, "length_seconds": 30, "tempo_bpm": None, "tracks": {
    "tune": {"in_song": True, "volume": 80, "muted": False}, "piano": {"in_song": True, "volume": 80, "muted": False},
    "guitar": {"in_song": True, "volume": 80, "muted": False}, "drums": {"in_song": False, "volume": 80, "muted": False}}}


def test_render_saves_the_song_and_lists_it(client):
    c, sid, out = client
    r = c.post("/api/studio/render", json={"session": sid, "state": STATE})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["key"] == "A minor" and set(d["lanes"]) == {"tune", "piano", "guitar"}
    songs = c.get("/api/songs").json()
    assert songs["total"] == 1 and songs["songs"][0]["name"] == "Test tune"
    assert songs["songs"][0]["state"]["tracks"]["drums"]["in_song"] is False


def test_downloads_have_readable_names(client):
    c, sid, out = client
    c.post("/api/studio/render", json={"session": sid, "state": STATE})
    for fmt, kind in (("m4a", "audio/mp4"), ("wav", "audio/wav"), ("mid", "audio/midi")):
        r = c.get(f"/api/songs/{sid}/download?format={fmt}")
        assert r.status_code == 200 and r.headers["content-type"].startswith(kind)
        assert f"AiTuneStudio%20-%20Test%20tune%20-%20A%20minor.{fmt}" in r.headers["content-disposition"]


def test_only_three_versions_are_kept(client):
    c, sid, out = client
    for v in range(5):
        st = json.loads(json.dumps(STATE))
        st["tracks"]["guitar"]["volume"] = 60 + v
        c.post("/api/studio/render", json={"session": sid, "state": st})
    assert len(list((out / sid).glob("studio_*"))) == 3


def test_rename_pages_and_delete(client):
    c, sid, out = client
    c.post("/api/studio/render", json={"session": sid, "state": STATE})
    assert c.patch(f"/api/songs/{sid}", json={"name": "  City   song "}).json()["name"] == "City song"
    d = c.get("/api/songs?page=5&per_page=10").json()
    assert d["page"] == 1 and d["pages"] == 1
    assert c.get("/api/songs/../../etc").status_code == 404
    assert c.delete(f"/api/songs/{sid}").status_code == 200
    assert not (out / sid).exists()


def test_clear_cache_keeps_songs(client):
    c, sid, out = client
    for v in range(2):
        st = json.loads(json.dumps(STATE)); st["tracks"]["guitar"]["volume"] = 70 + v
        c.post("/api/studio/render", json={"session": sid, "state": st})
    junk = out / "deadbeef"
    junk.mkdir()
    (junk / "hum.wav").write_bytes(b"0" * 1000)
    for p in out.rglob("*"):   # everything looks old enough to clear
        os.utime(p, (1, 1))
    before = c.get("/api/songs").json()["songs"][0]["latest"]["render"]
    r = c.post("/api/storage/clear", json={}).json()
    assert r["removed"] >= 2 and not junk.exists()
    after = c.get("/api/songs").json()["songs"]
    assert len(after) == 1 and after[0]["latest"]["render"] == before
    assert (out / sid / "hum.wav").exists() and (out / sid / f"studio_{before}" / "song.wav").exists()


def test_chat_and_setup_endpoints_answer_without_models(client):
    c, sid, out = client
    s = c.get("/api/setup").json()
    assert {m["id"] for m in s["models"]} >= {"whisper-large-v3-turbo", "llama"}
    assert c.get("/api/studio/limits").json()["genre"] == "acoustic pop"
