"""Where AiTuneStudio keeps things.

Inside the desktop app, AITUNE_DATA is set (to ~/Library/Application Support/AiTuneStudio) and everything the person
makes lives there:
    <data>/songs/<id>/...      one folder per song (hum, settings, versions)
    <data>/models/...          downloaded AI models and the llama.cpp server
    <data>/engine.json         the running engine's port and token, for the app
    <data>/engine.log          the engine's log
Run from the code folder without AITUNE_DATA (development), songs stay in ./outputs as before.
"""
from __future__ import annotations

import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
_data = os.environ.get("AITUNE_DATA")
APP = bool(_data)
DATA = Path(_data).expanduser() if _data else CODE
SONGS = DATA / "songs" if APP else CODE / "outputs"
MODELS = DATA / "models" if APP else Path.home() / "Library" / "Application Support" / "AiTuneStudio" / "models"
for _d in (SONGS, MODELS):
    _d.mkdir(parents=True, exist_ok=True)
