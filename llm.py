"""The studio assistant's server: llama.cpp running the downloaded Qwen model, started by the engine itself.

It listens only on 127.0.0.1, wants a key made up for this run, never uses the network, and stops with the engine.
AITUNE_LLM_URL can point at a server started by hand instead (development).
"""
from __future__ import annotations

import atexit
import json
import os
import secrets
import socket
import subprocess
import threading
import time
import urllib.request

import appdirs
import models

_lock = threading.Lock()
_proc: subprocess.Popen | None = None
# Development without the app keeps using a server started by hand on port 8090, as before.
_url = os.environ.get("AITUNE_LLM_URL") or ("" if appdirs.APP else "http://127.0.0.1:8090")
_key = ""
_state = "external" if _url else "stopped"   # stopped, starting, running, failed, external
_error = ""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _healthy(url: str, key: str = "") -> bool:
    try:
        req = urllib.request.Request(url + "/health", headers={"Authorization": f"Bearer {key}"} if key else {})
        with urllib.request.urlopen(req, timeout=2) as r:
            return json.load(r).get("status") == "ok"
    except Exception:
        return False


PIDFILE = appdirs.DATA / "assistant.pid"


def _stop_leftover() -> None:
    """An assistant left running by a crash (its pid file survived) is stopped before a new one starts."""
    try:
        pid = int(PIDFILE.read_text())
        cmd = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout
        if "llama-server" in cmd:
            os.kill(pid, 15)
            time.sleep(1)
    except (OSError, ValueError):
        pass
    PIDFILE.unlink(missing_ok=True)


def start() -> None:
    """Start the server in the background if the model is downloaded. Safe to call often."""
    global _proc, _url, _key, _state, _error
    with _lock:
        if _state in ("starting", "running", "external"):
            return
        a = models.assistant()
        if not (models.ready(a) and models.ready(models.LLAMA)):
            return
        port, _key = _free_port(), secrets.token_urlsafe(24)
        _url = f"http://127.0.0.1:{port}"
        log = open(appdirs.DATA / "assistant.log", "w")
        cmd = [str(models.folder(models.LLAMA) / "llama-server"), "-m", str(models.path(a)), "--host", "127.0.0.1",
               "--port", str(port), "--api-key", _key, "--jinja", "-c", "8192", "--no-webui", "--offline"]
        _stop_leftover()
        _proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=models.folder(models.LLAMA))
        PIDFILE.write_text(str(_proc.pid))
        _state, _error = "starting", ""

    def wait():
        global _state, _error
        deadline = time.time() + 300
        while time.time() < deadline:
            if _proc.poll() is not None:
                _state, _error = "failed", f"the assistant stopped while starting (code {_proc.returncode}); see assistant.log"
                return
            if _healthy(_url, _key):
                _state = "running"
                return
            time.sleep(1)
        _state, _error = "failed", "the assistant took too long to start"
    threading.Thread(target=wait, daemon=True).start()


def stop() -> None:
    global _proc, _state
    p = _proc
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            p.kill()
    _proc = None
    PIDFILE.unlink(missing_ok=True)
    if _state != "external":
        _state = "stopped"


atexit.register(stop)


def endpoint() -> tuple[str, str]:
    """(chat completions URL, key) for the planner."""
    if _state not in ("running", "external"):
        start()
        raise RuntimeError("the studio assistant is still starting; try again in a moment" if _state == "starting"
                           else _error or "the studio assistant isn't downloaded yet")
    return _url + "/v1/chat/completions", _key


def status() -> dict:
    if _state == "external":
        return {"state": "running" if _healthy(_url) else "failed", "model": "external server"}
    return {"state": _state, "error": _error, "model": models.assistant().label}
