# Changelog

## 0.1.1

- When no microphone is found (a Mac Studio or Mac mini has none built in), the app says how to connect AirPods, a USB
  microphone or an iPhone, or to upload a recording, instead of "Requested device not found".
- The hum screen says to speak your request first, then hum.

## 0.1.0 (pilot)

- Hum to tune: notes, key and tempo from a hum; chords chosen to fit the melody; piano, acoustic guitar and drums
  arranged by SOP files; every enforced rule checked; rendered with GeneralUser GS samples, -14 LUFS.
- Studio: tap to hum, drag instruments into lanes, mute, volume, playhead; studio assistant chat (tempo, length,
  instruments, levels), honest about what it can't do yet.
- My songs: saved automatically, rename, open again, downloads for sharing (.m4a), best quality (.wav) and MIDI,
  pagination, delete, storage with Clear cache.
- About page; first-run setup that explains the models run locally at $0 per song.
- Mac app: Electron over the bundled engine (Python 3.12, FFmpeg 9.1 LGPL audio build, FluidSynth 2.6.4), models
  downloaded on first launch with checksums, or reused at no extra space when already on the Mac.
