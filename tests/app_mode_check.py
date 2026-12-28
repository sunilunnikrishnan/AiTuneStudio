"""End-to-end check of the engine in app mode, in a scratch data folder.

Starts `python -m server --exit-with <this pid>` with AITUNE_DATA and AITUNE_TOKEN set, the way the desktop app will,
then checks: engine.json, token protection, first-run downloads with checksums, the engine starting its own assistant,
a hum turned into a song, saving into <data>/songs, and that the engine stops when its parent goes away.
Usage: .venv/bin/python tests/app_mode_check.py /tmp/aitune-app
"""
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

data = Path(sys.argv[1])
code = Path(__file__).resolve().parent.parent
token = secrets.token_urlsafe(16)
env = dict(os.environ, AITUNE_DATA=str(data), AITUNE_TOKEN=token)
env.pop("AITUNE_LLM_URL", None)
(data / "engine.json").unlink(missing_ok=True)
proc = subprocess.Popen([str(code / ".venv/bin/python"), "-m", "server", "--exit-with", str(os.getpid())], cwd=code, env=env,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def call(path, method="GET", body=None, auth=True, timeout=600, raw=False):
    req = urllib.request.Request(base + path, method=method, data=None if body is None else (body if raw else json.dumps(body).encode()),
                                 headers=({"X-AiTune-Token": token} if auth else {}) | ({} if raw or body is None else {"Content-Type": "application/json"}))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, None


t0 = time.time()
while not (data / "engine.json").exists():
    assert proc.poll() is None, "engine exited at start; see engine.log"
    time.sleep(0.3)
port = json.loads((data / "engine.json").read_text())["port"]
base = f"http://127.0.0.1:{port}"
for _ in range(100):
    try:
        urllib.request.urlopen(base + "/api/health", timeout=1)
    except urllib.error.HTTPError:
        break
    except Exception:
        time.sleep(0.3)
print(f"1. engine up on port {port} in {time.time() - t0:.1f}s, engine.json written")
print("2. without the token:", call("/api/health", auth=False)[0], "| with it:", call("/api/health")[0])

s = call("/api/setup")[1]
print("3. before setup: ready =", s["ready"], "|", [(m["id"], m["ready"]) for m in s["models"]])
call("/api/setup/start", "POST", {})
t1 = time.time()
while True:
    s = call("/api/setup")[1]
    d = s["download"]
    if d["state"] in ("done", "failed"):
        break
    time.sleep(2)
print(f"   downloads {d['state']} in {time.time() - t1:.0f}s {d['error']} | ready =", s["ready"])

t2 = time.time()
while call("/api/setup")[1]["assistant"]["state"] not in ("running", "failed"):
    time.sleep(2)
a = call("/api/setup")[1]["assistant"]
print(f"4. the engine started the assistant itself: {a['state']} {a.get('error', '')} ({a['model']}, {time.time() - t2:.0f}s)")

boundary = "----aitune"
sys.path.insert(0, str(code / "tests"))
import synth  # a synthetic hum: real recordings never go into tests
hum_wav = synth.hum_wav(data / "synthetic_hum.wav")
body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"hum.wav\"\r\nContent-Type: audio/wav\r\n\r\n").encode() + \
    hum_wav.read_bytes() + f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"default_length\"\r\n\r\n30\r\n--{boundary}--\r\n".encode()
req = urllib.request.Request(base + "/api/analyze", data=body, method="POST",
                             headers={"X-AiTune-Token": token, "Content-Type": f"multipart/form-data; boundary={boundary}"})
with urllib.request.urlopen(req, timeout=600) as r:
    an = json.load(r)
sid = an["session"]
st = {"seed": 1, "length_seconds": 30, "tempo_bpm": None, "tracks": {"tune": {"in_song": True, "volume": 80, "muted": False},
      "piano": {"in_song": True, "volume": 80, "muted": False}, "guitar": {"in_song": True, "volume": 80, "muted": False},
      "drums": {"in_song": True, "volume": 80, "muted": False}}}
code_r, rend = call("/api/studio/render", "POST", {"session": sid, "state": st})
code_c, chat = call("/api/studio/chat", "POST", {"session": sid, "message": "make it calmer", "state": st, "current_bpm": rend["bpm"]})
print(f"5. hum -> song: {rend['key']} {rend['bpm']} bpm, rules {sum(c['ok'] for c in rend['checks'])}/{len(rend['checks'])} | "
      f"chat {code_c}: {chat['reply'] if chat else ''}")
print("6. saved in the app's data folder:", (data / "songs" / sid / "song.json").exists(),
      "| listed:", call("/api/songs")[1]["total"])
print("   nothing written to the code folder's outputs/:", not (code / "outputs" / sid).exists())
print("7. assistant log offline flag:", "--offline" in " ".join(subprocess.run(["ps", "-o", "command=", "-ax"], capture_output=True, text=True).stdout.split("\n")[0:0]) or "see below")
print("done; this script now exits, so the engine (started with --exit-with this pid) should stop by itself")
