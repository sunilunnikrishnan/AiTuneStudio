# AiTuneStudio

**Ai Tune Studio, you are one hum away from a song.**

AiTuneStudio is a Mac app that turns a tune you hum into a short piece of music for piano, acoustic guitar and drums.
Hum for a few seconds, and it works out the notes, the key and the tempo, writes chords that fit, and arranges every
instrument by written music rules. Then shape it by dragging instruments in and out, or ask in plain words:
"make it calmer", "add drums", "15 seconds".

- **$0 per song.** No subscription, no credits, no account, no paid AI service.
- **Runs on your Mac.** Every AI model runs locally. After a one-time download it works with no internet.
- **Private.** Your hums, what you say and your songs never leave your computer. No analytics.
- **Rules, not randomness.** Notes come from SOP files a musician can read and change, and every enforced rule is
  checked on every song, so it stays in key and in time, and your tune stays your tune.

## Install

You need a Mac with Apple silicon and macOS 15 or later.

1. Download **`AiTuneStudio-<version>.dmg`** from the
   [latest release](https://github.com/sunilunnikrishnan/AiTuneStudio/releases/latest) (under **Assets**), open it,
   and drag **AiTuneStudio** to **Applications**. All versions are on the
   [Releases page](https://github.com/sunilunnikrishnan/AiTuneStudio/releases).
2. Open it. macOS says it can't check the app, because AiTuneStudio isn't signed with a paid Apple developer account
   yet: click **Done**, open **System Settings > Privacy & Security**, and click **Open Anyway** next to AiTuneStudio.
3. Allow the microphone. The first window downloads the AI models once.

From Terminal, checking the download first:

```sh
shasum -a 256 ~/Downloads/AiTuneStudio-*.dmg    # compare with the .sha256 file in the release
xattr -dr com.apple.quarantine /Applications/AiTuneStudio.app
```

Only do the second line with a copy you got from this page, or build the app yourself (below).

## The AI models

Downloaded on first launch, pinned to exact versions and checked by SHA-256. If the same file is already on your Mac
(for example in the Hugging Face cache, Ollama, LM Studio or SimpleCut), AiTuneStudio checks it and reuses it as an
APFS clone, which takes no extra space.

| What | Model | Download |
|---|---|---|
| Speech recognition | Whisper large-v3-turbo (MLX) | 1.6 GB |
| Assistant engine | llama.cpp, build b13368 | 18 MB |
| Studio assistant, Mac with 48 GB or more | Qwen 3.6 35B (Q4) | 22.1 GB |
| Studio assistant, smaller Macs | Qwen 3.5 9B (Q4) | 5.7 GB |

The assistant only listens and understands (it turns "make it calmer" into settings). The notes themselves come from
the rules, and the instruments are played by real samples, so making a song takes about 1-2 seconds.

## What leaves your Mac

Only the one-time model download. The engine listens on 127.0.0.1 with a token only the app's window has, the
assistant runs with llama.cpp's `--offline`, and speech recognition runs offline once its model is present.

## Good to know

This is an early pilot version. One genre (acoustic pop) and three instruments. Singing voices are coming later.
Tell me what broke, but please don't attach private recordings.

## How it works

Hum, then: pitch tracking turns it into notes; the key and a tempo the notes fit are found; the melody is snapped to the
beat grid and the key; the genre's chord progression that best contains the melody's notes on beats 1 and 3 is chosen;
piano, guitar and drums are written note by note from their SOP files; the checker verifies every enforced rule;
FluidSynth plays it with the GeneralUser GS samples; ffmpeg finishes it at -14 LUFS for sharing.
[docs/PRODUCT.md](docs/PRODUCT.md) is the product document; [docs/DESKTOP.md](docs/DESKTOP.md) explains the app's build.

| Folder | What's in it |
|---|---|
| `sops/` | The music rules: theory, genre, piano, guitar, drums (YAML) |
| `*.py` | The engine: `server.py` (FastAPI), `producer.py`, `checker.py`, `analyze.py` (Whisper), `planner.py` and `llm.py` (the assistant), `models.py` (downloads) |
| `studio.html` | The studio: tap to hum, editor, assistant, My songs, About |
| `desktop/` | The Mac app: Electron, the bundled engine, ffmpeg and FluidSynth builds, packaging |
| `tests/` | Tests, on synthetic hums only |
| `docs/` | Product document and build notes |

## Build it yourself

You need uv, Node, Xcode's command line tools, and `brew install cmake pkg-config`.

```sh
uv venv --python 3.12 .venv
MACOSX_DEPLOYMENT_TARGET=15.0 uv pip install --python .venv/bin/python --no-deps --require-hashes -r desktop/engine-requirements.txt
uv pip install --python .venv/bin/python pytest
sh scripts/get_soundfont.sh
.venv/bin/python -m pytest -q tests          # needs ffmpeg and fluidsynth on PATH (brew install ffmpeg fluid-synth)

cd desktop && npm install
npm run dist                                  # dist/AiTuneStudio-<version>.dmg, with Python, ffmpeg and FluidSynth inside
```

For development without the app: `.venv/bin/python server.py` serves the studio at http://127.0.0.1:8002 (start a
llama.cpp server with a Qwen model on port 8090 for the assistant). [CONTRIBUTING.md](CONTRIBUTING.md) has the rules.

## License

Copyright © 2026 Sunil Unnikrishnan, under [GPL-3.0](LICENSE). [THIRD_PARTY.md](THIRD_PARTY.md) lists the
software, models and samples by others, with their licenses.
