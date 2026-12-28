# AiTuneStudio for Mac: how the app is built

Built the same way as SimpleCut (github.com/harsha-illuri/simplecut): an Electron window over AiTuneStudio's own
Python engine, with Python, its packages, ffmpeg and FluidSynth inside the app. AI models download on first launch.

## Install (pilot)

1. Download `AiTuneStudio-<version>.dmg` from the
   [latest release](https://github.com/sunilunnikrishnan/AiTuneStudio/releases/latest) (or, after building it yourself,
   open `dist/AiTuneStudio-<version>.dmg`), and drag **AiTuneStudio** to **Applications**.
2. Open it. The app is signed ad hoc, not notarized (that needs an Apple Developer account), so macOS says it can't check it:
   click **Done**, open **System Settings > Privacy & Security**, and click **Open Anyway** next to AiTuneStudio.
   From Terminal instead: `xattr -dr com.apple.quarantine /Applications/AiTuneStudio.app` (only for a copy you trust).
3. Allow the microphone when asked. The first window offers to download the models once (about 24 GB on Macs with
   48 GB or more of memory, about 7.3 GB on smaller ones); after that the app works offline.

Requires an Apple-silicon Mac with macOS 15 or later. Check a download with `shasum -a 256` against the `.sha256` file.

## What is inside

```
AiTuneStudio.app/Contents/
  MacOS/AiTuneStudio            Electron (desktop/main.js)
  Resources/engine/
    python/                     python-build-standalone 3.12.13 with the pinned packages (desktop/engine-requirements.txt)
    app/                        the engine: server.py, producer.py, ... , sops/, soundfonts/, studio.html
    bin/                        ffmpeg + ffprobe 9.1 (LGPL, audio only), fluidsynth 2.6.4 (no glib, raw output)
    licenses/                   their licenses
```

About 1.0 GB installed, 282 MB as a DMG. PyTorch is left out on purpose (mlx-whisper lists it but only uses it to
convert old checkpoints; transcription was tested with torch blocked).

## What the person's Mac gets (`~/Library/Application Support/AiTuneStudio/`)

| Path | What |
|---|---|
| `songs/<id>/` | each song: hum, original recording, `song.json`, newest versions |
| `models/whisper-large-v3-turbo/` | speech recognition, Hugging Face revision a4aaeec0, SHA-256 checked |
| `models/llama/b13368/` | llama.cpp's server, GitHub release b13368, SHA-256 checked |
| `models/qwen3.6-35b/` or `models/qwen3.5-9b/` | the studio assistant: 35B on Macs with 48 GB or more, 9B otherwise |
| `engine.json` | the running engine's port (the app reads it) |
| `engine.log`, `engine-output.log`, `assistant.log` | logs |

Downloads write `NAME.part`, resume after a dropped connection, and get their real name only when size and checksum
match (`models.py`). The menu item **AiTuneStudio > Show my files in Finder** opens this folder.

## How it runs

1. `main.js` starts `python3.12 -m server --exit-with <app pid>` in its own process group, with a clean environment:
   `PATH` is the app's `bin/` plus the system folders (no Homebrew), `AITUNE_DATA` is the folder above, and
   `AITUNE_TOKEN` is a new random token for this launch.
2. The engine writes `engine.json`; the app waits for `/api/health`, then opens `http://127.0.0.1:<port>/?t=<token>`. The
   engine turns the token into a cookie; without it every request gets 403, so other programs and web pages on the Mac
   can't use the engine.
3. On first launch the page shows the setup screen (`/api/setup`, `/api/setup/start`).
4. When the assistant's model is present, the engine starts llama.cpp itself (`llm.py`): `127.0.0.1` only, a random key,
   `--offline`, `--no-webui`. Analysis works even while it is still loading.
5. Quitting stops the engine's whole process group (the engine and the assistant). If the engine crashes, the app stops
   its group too and shows "AiTuneStudio stopped". `--exit-with` stops the engine if the app itself is killed, and a
   leftover assistant from any crash is stopped at the next launch (`assistant.pid`).
6. The microphone is allowed only for the app's own page; links open in the browser; downloads go to Downloads.

## Build it

Needs Xcode's command line tools, uv, Node, cmake and pkg-config (`brew install cmake pkg-config`, build time only).

```sh
cd ~/AiTuneStudio/desktop
npm install
npm run dist          # -> ../dist/AiTuneStudio-<version>.dmg and .sha256
npm start             # run the app from the code folder (uses ../.venv)
```

`npm run dist` runs, in order:
1. `scripts/tools.sh`: builds ffmpeg and FluidSynth from pinned sources (checksums in the script), checks they link
   nothing outside macOS and that ffmpeg does everything the engine needs (including Whisper's raw-audio pipe).
2. `scripts/engine.sh`: fetches the relocatable Python, installs `engine-requirements.txt` by hash, copies the engine,
   strips tests and headers, precompiles, then a smoke test makes a song with nothing from this Mac.
3. electron-builder (`electron-builder.yml`): packs the app, ad hoc signed, then `hdiutil` makes a compact DMG.

To change the Python packages: edit `engine-requirements.in`, then
`MACOSX_DEPLOYMENT_TARGET=15.0 uv pip compile engine-requirements.in --override engine-overrides.txt --python-version 3.12 --python-platform aarch64-apple-darwin --generate-hashes -o engine-requirements.txt`.

## Tests run on the packed app (December 28, 2026)

With a scratch data folder (`AITUNE_TEST_DATA`) that looked like a new Mac:

| Check | Result |
|---|---|
| App opens the studio | 3 s |
| First-run screen, downloads, checksum checks | passed (models seeded locally as `.part` files to save 24 GB of download; llama.cpp downloaded) |
| Assistant started by the engine | about 10-25 s after setup |
| Hum to song, drag an instrument, chat, My songs, Storage | passed, 18/18 SOP rules, no page errors |
| Quit | engine and assistant stopped, nothing left running |
| Engine killed while the app is open | the assistant stopped with it; the window says "AiTuneStudio stopped" |

Test scripts: `tests/app_mode_check.py` (engine in app mode) and the Playwright scripts in `~/playwright-demo/`
(`packed_app_test.mjs`, `crash_test.mjs`).

## Not done yet

- Notarization (Apple Developer account, $99/year): removes the "Open Anyway" step.
- The Qwen 3.5 9B assistant for smaller Macs is wired in but not yet tested on the studio's chat requests.
- No automatic update check. A release workflow (`.github/workflows/release.yml`) builds a draft release from a tag, not yet run on GitHub.
- Microphone recording inside the app was not exercised by the automated test (the test uploads a file).
- Songs made before the app (in `~/AiTuneStudio/outputs/`) are not moved into the app's folder.
