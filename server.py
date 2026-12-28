"""AiTuneStudio backend.

Run with the project's own virtualenv:
    cd ~/AiTuneStudio && .venv/bin/python server.py
Then open http://127.0.0.1:8002

It needs three local services running:
    ACE-Step music server  http://127.0.0.1:8001
    Qwen (llama-server)    http://127.0.0.1:8090
"""
import json
import logging
import os
import secrets
import re
import shutil
import subprocess
from datetime import datetime
import threading
import time
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

import appdirs
import analyze
import compose
import llm
import models
import planner
import producer

HERE = Path(__file__).parent
OUT = appdirs.SONGS
OUT.mkdir(parents=True, exist_ok=True)
TOKEN = os.environ.get("AITUNE_TOKEN", "")  # set by the app; without it (development) the API is open on 127.0.0.1

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.StreamHandler(), logging.FileHandler(appdirs.DATA / "engine.log" if appdirs.APP else HERE / "server.log")])
log = logging.getLogger("studio")

app = FastAPI(title="AiTuneStudio")
JOBS: dict[str, dict] = {}


@app.middleware("http")
async def require_token(request, call_next):
    """Inside the app, only its own window may use the engine: other programs and web pages on this Mac can't."""
    if not TOKEN:
        return await call_next(request)
    if request.url.path == "/" and secrets.compare_digest(request.query_params.get("t", ""), TOKEN):
        from fastapi.responses import RedirectResponse
        resp = RedirectResponse("/", status_code=303)
        resp.set_cookie("aitune", TOKEN, httponly=True, samesite="strict")
        return resp
    sent = request.cookies.get("aitune") or request.headers.get("x-aitune-token") or ""
    if not secrets.compare_digest(sent, TOKEN):
        return JSONResponse({"detail": "not allowed"}, status_code=403)
    return await call_next(request)


@app.on_event("shutdown")
def _stop_assistant():
    llm.stop()   # the assistant server must never outlive the engine


@app.get("/api/setup")
def setup_status():
    return models.status() | {"assistant": llm.status()}


@app.post("/api/setup/start")
def setup_start():
    models.start_downloads()
    return models.status()


def _start_assistant_when_ready():
    """Start the assistant as soon as its model is on this Mac (right away, or when the first-run download ends)."""
    def loop():
        while True:
            if llm.status()["state"] in ("running", "starting"):
                return
            llm.start()
            time.sleep(3)
    threading.Thread(target=loop, daemon=True).start()


def _save_job(job_id: str, sid: str):
    """Keep a copy on disk so a finished job survives a server restart."""
    try:
        (OUT / sid / f"job_{job_id}.json").write_text(json.dumps(JOBS[job_id], indent=1, default=str))
    except Exception:
        pass


def _up(url: str, key: str = None) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            d = json.load(r)
        return bool(d["data"]["models_initialized"]) if key == "ace" else True
    except Exception:
        return False


@app.get("/")
def index():
    return FileResponse(HERE / "studio.html")


@app.get("/classic")
def classic():
    return FileResponse(HERE / "index.html")


# ------------------------------------------------------------------ my songs
# Each hum is one song: outputs/<id>/song.json holds its name, settings and latest version.
KEEP_RENDERS = 3


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _default_name() -> str:
    n = datetime.now()
    return f"{n.strftime('%A')} tune, {n.strftime('%-I:%M %p')}"


def _song_file(sid: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{8}", sid or ""):
        raise HTTPException(404, "no such song")
    return OUT / sid / "song.json"


def _load_song(sid: str) -> dict:
    f = _song_file(sid)
    if f.exists():
        return json.loads(f.read_text())
    return _backfill(sid) or {}


def _write_song(sid: str, song: dict) -> None:
    f = _song_file(sid)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(song, indent=1))
    tmp.replace(f)


def _backfill(sid: str) -> dict | None:
    """Songs made in the studio before saving existed: rebuild their entry from the newest render."""
    renders = sorted((OUT / sid).glob("studio_*/report.json"), key=lambda p: p.stat().st_mtime)
    if not renders or not (OUT / sid / "hum.wav").exists():
        return None
    rep = json.loads(renders[-1].read_text())
    t = datetime.fromtimestamp((OUT / sid / "hum.wav").stat().st_mtime)
    tracks = {k: {"in_song": bool(v.get("on")), "volume": int(round(float(v.get("volume", 1.0)) * 80)), "muted": False}
              for k, v in (rep.get("tracks") or {}).items()}
    song = {"id": sid, "name": f"{t.strftime('%A')} tune, {t.strftime('%-I:%M %p')}", "created": t.isoformat(timespec="seconds"),
            "updated": datetime.fromtimestamp(renders[-1].stat().st_mtime).isoformat(timespec="seconds"),
            "hum_seconds": None, "said": "", "state": {"seed": rep.get("seed", 1), "length_seconds": 30, "tempo_bpm": None, "tracks": tracks},
            "latest": _latest_info(renders[-1].parent.name.split("_")[1], rep)}
    _write_song(sid, song)
    return song


def _latest_info(rid: str, rep: dict) -> dict:
    return {"render": rid, "seconds": rep["seconds"], "key": rep["key"], "bpm": round(rep["bpm"]),
            "chords": list(dict.fromkeys(rep["chords_per_bar"])),
            "instruments": [k for k in ("piano", "guitar", "drums") if k in (rep.get("lanes") or {})]}


def _save_song(sid: str, st: dict, rid: str, rep: dict) -> None:
    song = _load_song(sid) or {"id": sid, "name": _default_name(), "created": _now()}
    song.update(updated=_now(), state={"seed": st["seed"], "length_seconds": st["length_seconds"], "tempo_bpm": st["tempo_bpm"],
                                       "tracks": {k: {"in_song": v["in_song"], "volume": v["level"], "muted": v["muted"]} for k, v in st["tracks"].items()}},
                latest=_latest_info(rid, rep))
    _write_song(sid, song)
    # keep only the newest few renders of this song; the hum and the latest version always stay
    old = sorted((OUT / sid).glob("studio_*"), key=lambda p: p.stat().st_mtime)[:-KEEP_RENDERS]
    for p in old:
        if p.name != f"studio_{rid}":
            shutil.rmtree(p, ignore_errors=True)


def _public(song: dict) -> dict:
    sid, lat = song["id"], song.get("latest")
    out = {k: song.get(k) for k in ("id", "name", "created", "updated", "hum_seconds", "said", "state")}
    if lat:
        out["latest"] = lat | {"audio": f"/outputs/{sid}/studio_{lat['render']}/song.wav"}
    return out


@app.get("/api/songs")
def list_songs(page: int = 1, per_page: int = 10):
    """Songs newest first, one page at a time."""
    per_page = max(1, min(int(per_page), 50))
    songs = []
    for d in OUT.iterdir():
        if d.is_dir() and re.fullmatch(r"[0-9a-f]{8}", d.name):
            s = _load_song(d.name)
            if s and s.get("latest") and (d / f"studio_{s['latest']['render']}" / "song.wav").exists():
                songs.append(_public(s))
    songs.sort(key=lambda s: s["updated"], reverse=True)
    total = len(songs)
    pages = max(1, -(-total // per_page))
    page = max(1, min(int(page), pages))
    start = (page - 1) * per_page
    return {"songs": songs[start:start + per_page], "total": total, "page": page, "pages": pages, "per_page": per_page,
            "first": start + 1 if total else 0, "last": min(start + per_page, total)}


# ------------------------------------------------------------------ storage
SONG_KEEP_FILES = {"song.json", "hum.wav", "recording.bin"}
RECENT_SECONDS = 600  # anything touched in the last 10 minutes is left alone


def _size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def _cache_items(keep_session: str | None = None) -> tuple[list[tuple[Path, str]], int]:
    """What 'Clear cache' would remove, and how much the songs themselves use.
    Never includes a saved song's name/settings, hum, original recording or latest version."""
    items, songs_bytes, now = [], 0, time.time()
    for d in OUT.iterdir():
        if not d.is_dir():
            continue
        # activity = a new hum or a new version; rewriting song.json (renames, records) doesn't count
        touched = [f.stat().st_mtime for f in d.iterdir() if f.name != "song.json"] or [d.stat().st_mtime]
        recent = now - max(touched) < RECENT_SECONDS
        if d.name == keep_session or recent:
            songs_bytes += _size(d)
            continue
        song = _load_song(d.name) if re.fullmatch(r"[0-9a-f]{8}", d.name) else {}
        latest = (song.get("latest") or {}).get("render")
        if not latest or not (d / f"studio_{latest}" / "song.wav").exists():
            items.append((d, "hum that never became a song"))
            continue
        for f in d.iterdir():
            if f.name in SONG_KEEP_FILES:
                songs_bytes += _size(f)
            elif f.name == f"studio_{latest}":
                for g in f.iterdir():
                    if g.name == "song.m4a":
                        items.append((g, "downloaded .m4a copy (made again on download)"))
                    else:
                        songs_bytes += _size(g)
            elif f.name.startswith("studio_"):
                items.append((f, "older version of a song"))
            else:
                items.append((f, "leftover from the older pages"))
    return items, songs_bytes


@app.get("/api/storage")
def storage(keep: str | None = None):
    items, songs_bytes = _cache_items(keep)
    by = {}
    for p, why in items:
        x = by.setdefault(why, {"count": 0, "bytes": 0})
        x["count"] += 1
        x["bytes"] += _size(p)
    cache = sum(x["bytes"] for x in by.values())
    return {"folder": str(OUT), "total_bytes": cache + songs_bytes, "songs_bytes": songs_bytes,
            "cache_bytes": cache, "cache": [{"what": k} | v for k, v in sorted(by.items(), key=lambda kv: -kv[1]["bytes"])]}


@app.post("/api/storage/clear")
def clear_cache(body: dict):
    items, _ = _cache_items(body.get("keep"))
    freed = 0
    for p, why in items:
        try:
            freed += _size(p)
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        except FileNotFoundError:
            pass
    log.info("cleared cache: %d items, %d bytes", len(items), freed)
    return {"removed": len(items), "freed_bytes": freed}


@app.get("/api/songs/{sid}")
def get_song(sid: str):
    s = _load_song(sid)
    if not s:
        raise HTTPException(404, "no such song")
    return _public(s)


@app.patch("/api/songs/{sid}")
def rename_song(sid: str, body: dict):
    s = _load_song(sid)
    name = re.sub(r"\s+", " ", str(body.get("name") or "")).strip()[:80]
    if not s or not name:
        raise HTTPException(400, "a name is required")
    s["name"] = name
    _write_song(sid, s)
    return _public(s)


@app.delete("/api/songs/{sid}")
def delete_song(sid: str):
    _song_file(sid)  # validates the id
    d = OUT / sid
    if not d.exists():
        raise HTTPException(404, "no such song")
    shutil.rmtree(d)
    log.info("deleted song %s", sid)
    return {"deleted": sid}


@app.get("/api/songs/{sid}/download")
def download_song(sid: str, format: str = "m4a"):
    s = _load_song(sid)
    if not s or not s.get("latest"):
        raise HTTPException(404, "this song has no version to download yet")
    lat = s["latest"]
    d = OUT / sid / f"studio_{lat['render']}"
    safe = re.sub(r"[^A-Za-z0-9 ,.'-]+", "", s["name"]).strip() or "song"
    base = f"AiTuneStudio - {safe} - {lat['key']}"
    if format == "wav":
        return FileResponse(d / "song.wav", media_type="audio/wav", filename=base + ".wav")
    if format == "mid":
        return FileResponse(d / "song.mid", media_type="audio/midi", filename=base + ".mid")
    if format == "m4a":
        m4a = d / "song.m4a"
        if not m4a.exists():  # AAC at 256 kbps: small, and accepted by Instagram, TikTok and messaging apps
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(d / "song.wav"), "-c:a", "aac", "-b:a", "256k",
                            "-movflags", "+faststart", str(m4a)], check=True)
        return FileResponse(m4a, media_type="audio/mp4", filename=base + ".m4a")
    raise HTTPException(400, "format must be m4a, wav or mid")


# ------------------------------------------------------------------ studio

def _studio_limits() -> dict:
    g = producer.load_sops()["genre"]
    return {"tempo_min": g["tempo_bpm"]["min"], "tempo_max": g["tempo_bpm"]["max"], "length_min": 15, "length_max": 60,
            "instruments": ["piano", "guitar", "drums"], "genre": g["name"]}


def _clean_state(state: dict) -> dict:
    lim = _studio_limits()
    tr = state.get("tracks") or {}
    out = {"tracks": {}, "seed": int(state.get("seed") or 1)}
    out["length_seconds"] = int(min(max(int(state.get("length_seconds") or 30), lim["length_min"]), lim["length_max"]))
    t = state.get("tempo_bpm")
    out["tempo_bpm"] = int(min(max(int(t), lim["tempo_min"]), lim["tempo_max"])) if t else None
    for name in ("tune", "piano", "guitar", "drums"):
        x = tr.get(name) or {}
        on = True if name == "tune" else bool(x.get("in_song", False))
        vol = float(x.get("volume", 80)) / 80.0          # the page uses 0-100, 80 = normal level
        out["tracks"][name] = {"on": on and not x.get("muted", False), "volume": max(0.0, min(vol, 1.5)),
                               "in_song": on, "muted": bool(x.get("muted", False)), "level": int(x.get("volume", 80))}
    return out


@app.get("/api/studio/limits")
def studio_limits():
    return _studio_limits()


@app.post("/api/studio/render")
async def studio_render(body: dict):
    sid = body.get("session")
    if not sid or not (OUT / sid / "hum.wav").exists():
        raise HTTPException(400, "unknown session; record a hum first")
    st = _clean_state(body.get("state") or {})
    hum, _ = sf.read(OUT / sid / "hum.wav", dtype="float32")
    rid = uuid.uuid4().hex[:6]
    d = OUT / sid / f"studio_{rid}"
    t = time.time()
    try:
        rep = await run_in_threadpool(producer.produce, hum, d, st["length_seconds"], st["seed"], "acoustic_pop", 1.0,
                                      {k: {"on": v["on"], "volume": v["volume"]} for k, v in st["tracks"].items()},
                                      st["tempo_bpm"])
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        if not (OUT / sid).exists():
            raise HTTPException(404, "This song was deleted while it was being updated.")
        log.exception("studio render failed")
        raise HTTPException(500, f"Could not make the song: {e}")
    if not (OUT / sid).exists():
        raise HTTPException(404, "This song was deleted while it was being updated.")
    log.info("studio render %s/%s: %s", sid, rid, json.dumps({k: v for k, v in st.items()}))
    _save_song(sid, st, rid, rep)
    return {"audio": f"/outputs/{sid}/studio_{rid}/song.wav", "midi": f"/outputs/{sid}/studio_{rid}/song.mid",
            "name": _load_song(sid).get("name"),
            "seconds": rep["seconds"], "bpm": round(rep["bpm"]), "key": rep["key"], "chords": rep["chords_per_bar"],
            "bar_seconds": rep["bar_seconds"], "lanes": rep["lanes"], "checks": rep["checks"],
            "notes_moved_into_key": rep["notes_moved_into_key"], "notes_moved_onto_chord": rep["notes_moved_onto_chord"],
            "took_seconds": round(time.time() - t, 1), "state": st}


CHAT_SCHEMA = {
    "type": "object",
    "properties": {
        "reply": {"type": "string"},
        "tempo_bpm": {"type": ["integer", "null"]},
        "length_seconds": {"type": ["integer", "null"]},
        "piano": {"type": "object", "properties": {"in_song": {"type": "boolean"}, "volume": {"type": "integer"}, "muted": {"type": "boolean"}},
                  "required": ["in_song", "volume", "muted"], "additionalProperties": False},
        "guitar": {"type": "object", "properties": {"in_song": {"type": "boolean"}, "volume": {"type": "integer"}, "muted": {"type": "boolean"}},
                   "required": ["in_song", "volume", "muted"], "additionalProperties": False},
        "drums": {"type": "object", "properties": {"in_song": {"type": "boolean"}, "volume": {"type": "integer"}, "muted": {"type": "boolean"}},
                  "required": ["in_song", "volume", "muted"], "additionalProperties": False},
        "tune_volume": {"type": "integer"},
        "cannot_do": {"type": "string"},
    },
    "required": ["reply", "tempo_bpm", "length_seconds", "piano", "guitar", "drums", "tune_volume", "cannot_do"],
    "additionalProperties": False,
}


@app.post("/api/studio/chat")
async def studio_chat(body: dict):
    msg = (body.get("message") or "").strip()
    if not msg:
        raise HTTPException(400, "empty message")
    st = _clean_state(body.get("state") or {})
    lim = _studio_limits()
    cur = {"tempo_bpm": st["tempo_bpm"] or body.get("current_bpm"), "length_seconds": st["length_seconds"],
           "tune_volume": st["tracks"]["tune"]["level"]}
    for k in ("piano", "guitar", "drums"):
        cur[k] = {"in_song": st["tracks"][k]["in_song"], "volume": st["tracks"][k]["level"], "muted": st["tracks"][k]["muted"]}
    system = (
        "You are the studio assistant in AiTuneStudio. The user's hummed tune is always played on a piano lead. "
        f"The genre is {lim['genre']}. You can only change these settings: tempo_bpm ({lim['tempo_min']}-{lim['tempo_max']}, "
        f"or null to let the app choose), length_seconds ({lim['length_min']}-{lim['length_max']}), and for piano (chords), "
        "guitar (strummed chords) and drums: in_song, volume (0-100, 80 is normal) and muted; tune_volume (0-100). "
        "Return the complete new settings: keep every setting the user did not ask to change exactly as it is. "
        "Remove or take out an instrument means in_song false; mute or silence means muted true (it stays in the song). "
        "Add or bring in means in_song true and muted false. "
        "Interpret moods: calmer or more relaxed means slower tempo and softer or fewer drums; more energy means faster tempo "
        "and drums in. Never describe a change in reply that you did not make in the settings. Things you cannot do: change genre or style, add other instruments, add vocals or lyrics, change "
        "the melody, change the rhythm patterns. Put any such request in cannot_do (else empty string). "
        "reply: one or two short friendly sentences saying what you changed."
    )
    user = f"Current settings: {json.dumps(cur)}\nUser: {msg}"
    try:
        raw = await run_in_threadpool(planner._chat, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                                      CHAT_SCHEMA, 500, 0.2)
        r = json.loads(raw)
    except Exception as e:
        raise HTTPException(502, f"The studio assistant isn't available right now: {e}")
    new = {"seed": st["seed"], "length_seconds": r["length_seconds"] or st["length_seconds"],
           "tempo_bpm": r["tempo_bpm"], "tracks": {"tune": {"in_song": True, "volume": r["tune_volume"], "muted": False}}}
    for k in ("piano", "guitar", "drums"):
        new["tracks"][k] = r[k]
    new = _clean_state(new)
    changes = []
    if new["tempo_bpm"] != cur["tempo_bpm"] and new["tempo_bpm"]:
        changes.append(f"tempo {new['tempo_bpm']} bpm")
    if new["length_seconds"] != cur["length_seconds"]:
        changes.append(f"length {new['length_seconds']} s")
    for k in ("piano", "guitar", "drums"):
        a, b = cur[k], new["tracks"][k]
        if a["in_song"] != b["in_song"]:
            changes.append(f"{k} {'added' if b['in_song'] else 'removed'}")
        elif b["in_song"] and a["muted"] != b["muted"]:
            changes.append(f"{k} {'muted' if b['muted'] else 'unmuted'}")
        elif b["in_song"] and a["volume"] != b["level"]:
            changes.append(f"{k} volume {b['level']}")
    if new["tracks"]["tune"]["level"] != cur["tune_volume"]:
        changes.append(f"tune volume {new['tracks']['tune']['level']}")
    # be honest when a request was outside what the genre allows
    notes = []
    if r["tempo_bpm"] and r["tempo_bpm"] < lim["tempo_min"]:
        notes.append(f"{lim['tempo_min']} bpm is the slowest this genre allows, so the tempo stays at {new['tempo_bpm']} bpm.")
    if r["tempo_bpm"] and r["tempo_bpm"] > lim["tempo_max"]:
        notes.append(f"{lim['tempo_max']} bpm is the fastest this genre allows, so the tempo stays at {new['tempo_bpm']} bpm.")
    if r["length_seconds"] and not lim["length_min"] <= r["length_seconds"] <= lim["length_max"]:
        notes.append(f"Length must be {lim['length_min']}-{lim['length_max']} s, so it is {new['length_seconds']} s.")
    reply = r["reply"]
    if notes:  # the assistant's wording may promise the clamped change, so describe what actually happened
        reply = ("Done: " + ", ".join(changes) + ". " if changes else "") + " ".join(notes)
    if not changes and not r["cannot_do"] and not notes:
        reply = "Nothing needed to change for that."
    log.info("studio chat: %r -> %s", msg, changes)
    return {"reply": reply, "cannot_do": r["cannot_do"], "changes": changes,
            "state": {"seed": new["seed"], "length_seconds": new["length_seconds"], "tempo_bpm": new["tempo_bpm"],
                      "tracks": {k: {"in_song": v["in_song"], "volume": v["level"], "muted": v["muted"]} for k, v in new["tracks"].items()}}}


@app.get("/api/voices")
def voices():
    v = yaml.safe_load((HERE / "sops" / "voices.yaml").read_text())
    return {"voices": {k: {"label": x["label"]} for k, x in v["voices"].items()}, "default": v["default"], "languages": v["languages"]}


@app.get("/api/health")
def health():
    return {"music": _up("http://127.0.0.1:8001/health", "ace") if not appdirs.APP else False,
            "brain": llm.status()["state"] == "running", "ready": models.status()["ready"] if appdirs.APP else True}


@app.post("/api/analyze")
async def analyze_route(audio: UploadFile = File(...), default_length: int = Form(60), detect_speech: bool = Form(True)):
    raw = await audio.read()
    if not raw:
        raise HTTPException(400, "empty recording")
    sid = uuid.uuid4().hex[:8]
    d = OUT / sid
    d.mkdir()
    raw_path = d / "recording.bin"
    raw_path.write_bytes(raw)

    def work():
        res = analyze.analyze_recording(raw_path, detect_speech)
        return res

    try:
        res = await run_in_threadpool(work)
    except ValueError as e:
        raise HTTPException(400, str(e))
    hum = res["hum_audio"]
    if len(hum) < analyze.SR * 1.5:
        raise HTTPException(400, "I could not find enough humming in the recording after removing speech.")
    sf.write(d / "hum.wav", hum, analyze.SR)
    _write_song(sid, {"id": sid, "name": _default_name(), "created": _now(), "updated": _now(),
                      "hum_seconds": round(len(hum) / analyze.SR, 1), "said": res["transcript"], "state": None, "latest": None})
    try:
        plan = await run_in_threadpool(planner.make_plan, res["transcript"], res["features"], default_length)
    except Exception as e:  # the assistant may still be starting: the tune doesn't need it, so carry on with defaults
        log.info("planner unavailable (%s); using a default plan", e)
        plan = {"hum_role": "hook", "hum_role_reason": "", "style_prompt": "acoustic pop", "length_seconds": default_length,
                "bpm": None, "vocals": False, "lyrics_theme": "", "language": "English", "requests_we_cannot_do": "",
                "assistant_unavailable": str(e)}
    log.info("analyze %s: speech=%r removed=%s hum=%.1fs plan=%s", sid, res["transcript"], res["removed_spans"],
             len(hum) / analyze.SR, json.dumps(plan))
    warnings = []
    if len(hum) / analyze.SR < 6:
        warnings.append(f"Only {len(hum) / analyze.SR:.1f} s of humming was found. A 10-15 s hum gives the song more to work with.")
    return {
        "session": sid,
        "warnings": warnings,
        "transcript": res["transcript"],
        "removed_spans": [[round(a, 1), round(b, 1)] for a, b in res["removed_spans"]],
        "hum_seconds": round(len(hum) / analyze.SR, 1),
        "hum_url": f"/outputs/{sid}/hum.wav",
        "features": res["features"],
        "plan": plan,
    }


def _ace_task(fields: dict, files: dict, timeout: float = 900) -> str:
    """Submit one ACE-Step task with curl (multipart) and wait for its audio URL."""
    args = ["curl", "-s", "-X", "POST", "http://127.0.0.1:8001/release_task"]
    for k, v in files.items():
        args += ["-F", f"{k}=@{v}"]
    for k, v in fields.items():
        args += ["-F", f"{k}={v}"]
    r = subprocess.run(args, capture_output=True, text=True)
    task = json.loads(r.stdout or "{}").get("data") or {}
    if "task_id" not in task:
        raise RuntimeError(f"music model refused the job: {(r.stdout or r.stderr)[:200]}")
    end = time.time() + timeout
    while time.time() < end:
        req = urllib.request.Request("http://127.0.0.1:8001/query_result", data=json.dumps({"task_id_list": [task["task_id"]]}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            item = json.load(resp)["data"][0]
        if item["status"] == 1:
            return "http://127.0.0.1:8001" + json.loads(item["result"])[0]["file"]
        if item["status"] == 2:
            raise RuntimeError(f"music model failed: {str(item.get('result'))[:200]}")
        time.sleep(2)
    raise TimeoutError("vocals timed out")


def _add_vocals(job: dict, d: Path, plan: dict, rep: dict, vcfg: dict):
    """Write lyrics with Qwen, have ACE-Step sing them over the finished song, and mix."""
    with urllib.request.urlopen("http://127.0.0.1:8001/health", timeout=5) as r:
        health = json.load(r)["data"]
    if health.get("loaded_model") != "acestep-v15-base":
        raise RuntimeError("singing needs the ACE-Step base model loaded (it is: %s)" % health.get("loaded_model"))
    voice = vcfg["voices"].get(plan.get("voice") or vcfg["default"], vcfg["voices"][vcfg["default"]])
    lang_name = plan.get("language") or "English"
    lang = vcfg["languages"].get(lang_name, "en")
    hook_s = rep["seconds"] * 0.7
    lines = int(min(12, max(4, round(hook_s / vcfg["mix"]["lyric_line_seconds"]))))
    job["progress"] = "Writing lyrics"
    lyrics = planner.write_clip_lyrics(plan.get("lyrics_theme", ""), "acoustic pop", lang_name, lines)
    job["lyrics"] = lyrics
    caption = voice["caption"] + (", " + plan["voice_extra"].strip() if plan.get("voice_extra", "").strip() else "")
    job["progress"] = f"Singing: {voice['label']}"
    g = vcfg["generation"]
    url = _ace_task({"task_type": g["task"], "instruction": g["instruction"], "prompt": caption, "lyrics": lyrics,
                     "inference_steps": g["inference_steps"], "guidance_scale": g["guidance_scale"], "batch_size": 1,
                     "audio_format": "wav", "use_random_seed": "true", "bpm": round(rep["bpm"]), "key_scale": rep["key"],
                     "vocal_language": lang, "repainting_start": 0, "repainting_end": -1},
                    {"src_audio": d / "song.wav"})
    urllib.request.urlretrieve(url, d / "vocals.wav")
    m = vcfg["mix"]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(d / "song.wav"), "-i", str(d / "vocals.wav"), "-filter_complex",
                    f"[1:a]volume={m['vocal_gain']}[v];[0:a][v]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1:LRA=11",
                    "-ar", "48000", str(d / "song_vocals.wav")], check=True)
    job["results"]["S"]["voice"] = voice["label"]


def _run_job(job_id: str, sid: str, plan: dict, methods: list[str]):
    job = JOBS[job_id]
    job["session"] = sid
    d = OUT / sid / job_id  # each job gets its own folder, so runs never overwrite each other
    d.mkdir(parents=True, exist_ok=True)
    log.info("job %s start: methods=%s plan=%s", job_id, methods, json.dumps(plan))
    try:
        hum, _ = sf.read(OUT / sid / "hum.wav", dtype="float32")
        if "S" in methods:  # the rule-based producer: every note follows the SOP files
            job["progress"] = "Producer: arranging piano, guitar and drums by the SOPs"
            t = time.time()
            vcfg = yaml.safe_load((HERE / "sops" / "voices.yaml").read_text())
            sing = bool(plan.get("vocals"))
            rep = producer.produce(hum, d / "sop", plan["length_seconds"], seed=int(time.time()) % 10000,
                                   melody_gain=vcfg["mix"]["melody_gain_with_vocals"] if sing else 1.0)
            job["results"]["S"] = {
                "url": f"/outputs/{sid}/{job_id}/sop/song.wav", "midi": f"/outputs/{sid}/{job_id}/sop/song.mid",
                "seconds": round(time.time() - t, 1),
                "producer": {k: rep[k] for k in ("key", "bpm", "seconds", "chords_per_bar", "melody_fit", "notes_moved_into_key",
                                                 "notes_moved_onto_chord", "hum_notes_trimmed", "checks")},
            }
            if sing:
                try:
                    _add_vocals(job, d / "sop", plan, rep, vcfg)
                    job["results"]["S"]["url"] = f"/outputs/{sid}/{job_id}/sop/song_vocals.wav"
                    job["results"]["S"]["instrumental"] = f"/outputs/{sid}/{job_id}/sop/song.wav"
                except Exception as e:
                    log.exception("vocals failed")
                    job["results"]["S"]["vocals_error"] = str(e)
                job["results"]["S"]["seconds"] = round(time.time() - t, 1)
            if methods == ["S"]:
                job.update(status="done", progress="Done")
                log.info("job %s done: %s", job_id, job["results"])
                _save_job(job_id, f"{sid}/{job_id}")
                return
        job["progress"] = "Planning the sections"
        lay = compose.layout(plan["length_seconds"])
        names = [s["section"] for s in lay]
        lyr = {}
        if plan.get("vocals"):
            job["progress"] = "Writing lyrics"
            lyr = planner.write_lyrics(plan)
            plan["lyrics_by_section"] = lyr
            plan["lyrics_tagged"] = compose.tag_lyrics(names, lyr)
            job["lyrics"] = plan["lyrics_tagged"]
        job["layout"] = lay
        if "A" in methods:
            job["progress"] = "Method A: generating the whole song in one pass"
            t = time.time()
            f = compose.method_a(hum, plan, d)
            job["results"]["A"] = {"url": f"/outputs/{sid}/{job_id}/{f.name}", "seconds": round(time.time() - t, 1)}
            job["progress"] = "Method A: measuring how well it follows your hum"
            job["results"]["A"]["melody"] = compose.melody_score(f)
            job["results"]["A"]["sections"] = compose.section_report(f, plan)
        if "B" in methods:
            t = time.time()
            f = compose.method_b(hum, plan, d, progress=lambda m: job.update(progress="Method B: " + m))
            job["results"]["B"] = {"url": f"/outputs/{sid}/{job_id}/{f.name}", "seconds": round(time.time() - t, 1)}
            job["progress"] = "Method B: measuring how well it follows your hum"
            job["results"]["B"]["melody"] = compose.melody_score(f)
            job["results"]["B"]["sections"] = compose.section_report(f, plan)
        job.update(status="done", progress="Done")
        log.info("job %s done: %s", job_id, job["results"])
    except Exception as e:
        log.exception("job %s failed", job_id)
        job.update(status="error", progress=f"Failed: {e}")
    _save_job(job_id, f"{sid}/{job_id}")


@app.post("/api/compose")
async def compose_route(body: dict):
    sid, plan = body.get("session"), body.get("plan")
    methods = [m for m in body.get("methods", ["S"]) if m in ("S", "A", "B")]
    if not sid or not (OUT / sid / "hum.wav").exists():
        raise HTTPException(400, "unknown session; analyze a recording first")
    if not plan or not methods:
        raise HTTPException(400, "plan and methods are required")
    plan["length_seconds"] = max(32, min(120, int(plan.get("length_seconds", 60))))
    plan["hum_role"] = str(plan.get("hum_role", "hook")).lower()
    plan.setdefault("style_prompt", "instrumental music")
    plan["strength_a"] = float(plan.get("strength_a", 1.0))
    plan["strength_b"] = float(plan.get("strength_b", 1.0))
    plan["source"] = plan.get("source") if plan.get("source") in ("sketch", "guide", "raw") else "sketch"
    job_id = uuid.uuid4().hex[:8]
    JOBS[job_id] = {"status": "running", "progress": "Starting", "results": {}, "plan": plan}
    threading.Thread(target=_run_job, args=(job_id, sid, plan, methods), daemon=True).start()
    return {"job": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    j = JOBS.get(job_id)
    if not j:
        for f in OUT.glob(f"**/job_{job_id}.json"):  # finished before a restart
            return json.loads(f.read_text())
        return JSONResponse({"detail": "unknown job (the server was probably restarted while it was running)"}, status_code=404)
    return j


app.mount("/outputs", StaticFiles(directory=OUT), name="outputs")

def main():
    """`python -m server --port N --exit-with PID`: what the desktop app runs. Writes <data>/engine.json for it."""
    import argparse
    import socket

    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=0, help="0 picks a free port")
    ap.add_argument("--exit-with", type=int, default=0, help="stop when this process (the app) is gone")
    a = ap.parse_args()
    port = a.port
    if not port:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
    if a.exit_with:
        def watch():
            while True:
                try:
                    os.kill(a.exit_with, 0)
                except OSError:
                    llm.stop()
                    os._exit(0)
                time.sleep(2)
        threading.Thread(target=watch, daemon=True).start()
    if appdirs.APP:
        _start_assistant_when_ready()
        tmp = appdirs.DATA / "engine.json.tmp"
        tmp.write_text(json.dumps({"port": port, "pid": os.getpid()}))
        tmp.replace(appdirs.DATA / "engine.json")
    log.info("engine on 127.0.0.1:%d, data in %s", port, appdirs.DATA)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
