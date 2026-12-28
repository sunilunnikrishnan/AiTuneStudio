#!/bin/sh
# Builds the two programs that ship inside the app, from official sources at pinned versions and checksums:
#   ffmpeg + ffprobe  9.1    audio only, LGPL-2.1 (no GPL parts), no external libraries, no network
#   fluidsynth        2.6.4  plays MIDI with the SoundFont; no glib, no libsndfile (renders raw PCM)
# Output: vendor/tools/{bin/ffmpeg, bin/ffprobe, bin/fluidsynth, licenses/*}. Skipped when already built.
# Needs Xcode's command line tools, cmake and pkg-config (build time only).
set -eu
cd "$(dirname "$0")/.."
src=$PWD/vendor/src out=$PWD/vendor/tools work=$PWD/vendor/build
FFMPEG=9.1        FFMPEG_SHA=1a4d394ae63d190a526cd052eb4415c156b5c5e2df37efab41a7de0b8fde2433
FLUID=2.6.4       FLUID_SHA=ee31ce876b17ab2d0e65f8f53269e99994e9b0621bf870dfdd1d2da750a10f9f
jobs=$(sysctl -n hw.ncpu)

if [ -x "$out/bin/ffmpeg" ] && [ -x "$out/bin/ffprobe" ] && [ -x "$out/bin/fluidsynth" ]; then
  echo "tools already built in vendor/tools"; exit 0
fi
mkdir -p "$src" "$out/bin" "$out/licenses" && rm -rf "$work" && mkdir -p "$work"

fetch() {  # url file sha256
  [ -f "$src/$2" ] || curl -fsSL -o "$src/$2" "$1"
  echo "$3  $src/$2" | shasum -a 256 -c - >/dev/null || { echo "checksum mismatch for $2"; rm -f "$src/$2"; exit 1; }
}
fetch "https://ffmpeg.org/releases/ffmpeg-$FFMPEG.tar.xz" "ffmpeg-$FFMPEG.tar.xz" $FFMPEG_SHA
fetch "https://github.com/FluidSynth/fluidsynth/archive/refs/tags/v$FLUID.tar.gz" "fluidsynth-$FLUID.tar.gz" $FLUID_SHA
tar xf "$src/ffmpeg-$FFMPEG.tar.xz" -C "$work"
tar xf "$src/fluidsynth-$FLUID.tar.gz" -C "$work"

echo "ffmpeg ${FFMPEG}..."
(cd "$work/ffmpeg-$FFMPEG" && ./configure --cc=clang --prefix="$work/ffmpeg-out" \
  --disable-autodetect --disable-network --disable-doc --disable-debug --disable-ffplay \
  --enable-static --disable-shared --disable-avdevice --disable-swscale \
  --disable-encoders --enable-encoder=pcm_s16le,pcm_f32le,aac,flac \
  --disable-muxers --enable-muxer=wav,mp4,ipod,null,flac,pcm_s16le \
  --disable-hwaccels --disable-videotoolbox --disable-audiotoolbox \
  && make -j"$jobs" && make install) >"$work/ffmpeg.log" 2>&1 || { tail -30 "$work/ffmpeg.log"; exit 1; }
cp "$work/ffmpeg-out/bin/ffmpeg" "$work/ffmpeg-out/bin/ffprobe" "$out/bin/"
cp "$work/ffmpeg-$FFMPEG/COPYING.LGPLv2.1" "$out/licenses/LICENSE-ffmpeg"
"$out/bin/ffmpeg" -hide_banner -L 2>&1 | grep -q "Lesser General Public License" || { echo "ffmpeg is not an LGPL build"; exit 1; }
# Every way the engine uses ffmpeg must work: decode browser recordings and m4a, Whisper's raw pipe, the filters, AAC
t=$work/check && mkdir -p "$t"
say -o "$t/voice.aiff" "AiTuneStudio checks its sound tools"      # synthetic speech: no real recordings in builds
"$out/bin/ffmpeg" -v error -i "$t/voice.aiff" -t 3 -c:a aac "$t/a.m4a"
"$out/bin/ffmpeg" -v error -nostdin -i "$t/a.m4a" -threads 0 -f s16le -ac 1 -acodec pcm_s16le -ar 16000 - >"$t/pipe.raw"
[ -s "$t/pipe.raw" ] || { echo "ffmpeg can't stream raw audio to a pipe (Whisper needs it)"; exit 1; }
"$out/bin/ffmpeg" -v error -f s16le -ar 16000 -ac 1 -i "$t/pipe.raw" -af "afade=t=in:d=0.3,loudnorm=I=-14:TP=-1:LRA=11,equalizer=f=3000:t=q:w=1:g=2,acompressor,highpass=f=90,volumedetect" -ar 48000 "$t/b.wav"
"$out/bin/ffmpeg" -v error -i "$t/b.wav" -af volumedetect -f null -
echo "ffmpeg checks passed"

echo "fluidsynth ${FLUID}..."
(cd "$work/fluidsynth-$FLUID" && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -Dosal=cpp11 \
  -Denable-libsndfile=OFF -Denable-libinstpatch=OFF -Denable-readline=OFF -Denable-dbus=OFF -Denable-jack=OFF \
  -Denable-pulseaudio=OFF -Denable-pipewire=OFF -Denable-portaudio=OFF -Denable-sdl3=OFF -Denable-ladspa=OFF \
  -Denable-openmp=OFF -Denable-coremidi=OFF -Denable-coreaudio=OFF -Denable-wasapi=OFF -Denable-waveout=OFF \
  -Denable-dsound=OFF -Denable-midishare=OFF -Denable-oss=OFF -Denable-alsa=OFF -Denable-lash=OFF \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 && cmake --build build -j"$jobs") >"$work/fluidsynth.log" 2>&1 || { tail -30 "$work/fluidsynth.log"; exit 1; }
cp "$work/fluidsynth-$FLUID/build/src/fluidsynth" "$out/bin/"
cp "$work/fluidsynth-$FLUID/LICENSE" "$out/licenses/LICENSE-fluidsynth"

# They must not depend on anything outside macOS itself
for b in ffmpeg ffprobe fluidsynth; do
  if otool -L "$out/bin/$b" | tail -n +2 | grep -v -E "/usr/lib/|/System/Library/" | grep -q .; then
    echo "$b links a library outside macOS:"; otool -L "$out/bin/$b"; exit 1
  fi
  codesign -f -s - "$out/bin/$b" 2>/dev/null
done
rm -rf "$work"
du -sh "$out/bin/"*
