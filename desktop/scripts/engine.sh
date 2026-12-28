#!/bin/sh
# Puts everything the engine needs into vendor/engine, which ships inside the app:
#   python/   a Python that runs from any folder (python-build-standalone, which uv fetches), with the pinned packages
#   app/      AiTuneStudio's engine code, the SOP files, the SoundFont and the page
#   bin/      ffmpeg, ffprobe and fluidsynth (scripts/tools.sh)
#   licenses/ the licenses of everything above
# Models are not in the app: it downloads them on first launch.
set -eu
cd "$(dirname "$0")/.."
sh scripts/tools.sh
sh ../scripts/get_soundfont.sh

repo=$(cd .. && pwd) out=$PWD/vendor/engine python=3.12.13
rm -rf "$out" && mkdir -p "$out/app" "$out/bin" "$out/licenses"

uv python install -q --install-dir vendor/python --no-bin cpython-$python-macos-aarch64-none
cp -R vendor/python/cpython-$python-macos-aarch64-none "$out/python"
py=$out/python/bin/python3.12
rm -f "$out"/python/lib/python3.12/EXTERNALLY-MANAGED
MACOSX_DEPLOYMENT_TARGET=15.0 uv pip install -q --python "$py" --require-hashes --no-deps --link-mode copy -r engine-requirements.txt  # every package is pinned there; torch is left out on purpose

# The engine's code and files (the parked vocal and AI-model paths stay out)
for f in appdirs analyze arrange checker compose guide llm melodycheck models planner producer server; do
  cp "$repo/$f.py" "$out/app/"
done
cp -R "$repo/sops" "$out/app/sops"
rm -f "$out/app/sops/vocals.yaml" "$out/app/sops/voices.yaml"
mkdir -p "$out/app/soundfonts" && cp "$repo/soundfonts/GeneralUser-GS.sf2" "$out/app/soundfonts/"
cp "$repo/studio.html" "$repo/index.html" "$out/app/"
cp vendor/tools/bin/ffmpeg vendor/tools/bin/ffprobe vendor/tools/bin/fluidsynth "$out/bin/"
cp vendor/tools/licenses/* "$out/licenses/"
cp "$repo/soundfonts/LICENSE-GeneralUser-GS.txt" "$out/licenses/LICENSE-GeneralUser-GS"
cp "$out/python/lib/python3.12/LICENSE.txt" "$out/licenses/LICENSE-python" 2>/dev/null || true

# Only building against Python or testing the libraries needs these
site=$out/python/lib/python3.12/site-packages
rm -rf "$site"/pip "$site"/pip-*.dist-info "$site"/*/tests "$site"/*/test \
  "$out"/python/include "$out"/python/share "$out"/python/lib/python3.12/test "$out"/python/lib/python3.12/idlelib \
  "$out"/python/lib/python3.12/ensurepip "$out"/python/lib/tcl* "$out"/python/lib/tk* "$out"/python/lib/itcl* \
  "$out"/python/lib/thread* "$out"/python/lib/python3.12/tkinter "$out"/python/lib/pkgconfig
find "$out/python/bin" -type f ! -name python3.12 -delete
find "$out/python/bin" -type l ! -name python3 -delete
find "$out" \( -name '*.a' -o -name .DS_Store \) -delete  # keep .pyi: librosa reads its stubs at runtime
find "$out" -name __pycache__ -type d -prune -exec rm -rf {} +

install_name_tool -id @rpath/libpython3.12.dylib "$out/python/lib/libpython3.12.dylib" 2>/dev/null || true
codesign -f -s - "$out/python/lib/libpython3.12.dylib" 2>/dev/null || true

# The installed app can't write inside itself, so compile now (unchecked: copying changes the files' times)
"$py" -m compileall -qq -j 0 --invalidation-mode unchecked-hash "$out/python/lib/python3.12" "$out/app" >/dev/null || true

# Smoke test with nothing from this computer: the bundle's own Python, tools and code make a song from a test hum
tmp=$(mktemp -d)
(cd "$out/app" && env -i HOME="$tmp" PATH="$out/bin:/usr/bin:/bin" AITUNE_DATA="$tmp/data" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
  "$py" -B -c '
import sys, importlib
for m in ("server", "producer", "analyze", "mlx_whisper", "librosa"): importlib.import_module(m)
assert "torch" not in sys.modules, "torch was imported"
import numpy as np, producer
from pathlib import Path
sr = 48000; t = np.arange(int(sr * 6)) / sr
notes = [57, 60, 62, 64, 62, 60, 57, 55, 57, 60, 64, 62]
hum = np.concatenate([0.3 * np.sin(2 * np.pi * 440 * 2 ** ((n - 69) / 12) * t[: sr // 2]) for n in notes]).astype("float32")
import soundfile as sf, mlx_whisper.audio, analyze
sf.write(Path(sys.argv[1]) / "hum.wav", hum, sr)
pcm = mlx_whisper.audio.load_audio(str(Path(sys.argv[1]) / "hum.wav"))   # Whisper reads audio through ffmpeg
assert len(pcm) > 16000 * 5, "Whisper could not read audio"
assert len(analyze.load_any(Path(sys.argv[1]) / "hum.wav")) > sr * 5
s = producer.produce(hum, Path(sys.argv[1]) / "song", 15)
ok, n = sum(c["ok"] for c in s["checks"]), len(s["checks"])
print("bundle smoke test:", s["key"], round(s["bpm"]), "bpm,", s["seconds"], "s, rules", ok, "/", n)
assert ok == n
' "$tmp")
rm -rf "$tmp"
du -sh "$out" "$out/python" "$out/app" "$out/bin"
