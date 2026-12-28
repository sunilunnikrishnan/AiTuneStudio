# AiTuneStudio: product document

> **Ai Tune Studio, you are one hum away from a song.**

Last updated: December 27, 2026

## 1. What it is

AiTuneStudio turns a tune you hum into a short, pleasant piece of instrumental music, made entirely
on your Mac. You hum a few seconds of melody; the app works out the notes, key and tempo, and arranges
them for piano, acoustic guitar and drums by following written music rules (SOPs). The result is a
15-60 second clip suited to social media stories.

## 2. Vision

Anyone who has a tune in their head can turn it into music that sounds good, without knowing music
theory or owning instruments. The person supplies the idea (the tune); the app supplies the
craft (harmony, arrangement, rhythm, mix), following rules a musician can read and edit.

Principles:

- **The hum is the source of the tune.** The app develops it; it does not replace it.
- **Rules, not randomness.** Every note is placed by code that follows the SOP files, and a checker
  verifies them. AI models are used where rules can't do the job (understanding speech, planning),
  not to decide notes.
- **Measured, not guessed.** Each change is checked with a measurement (melody match, rule checks,
  loudness) as well as by listening.
- **Private and local.** Nothing leaves the Mac.
- **Shippable licenses only.** Every model, sample set and library must allow commercial use of the output.

## 3. Current focus (in scope now)

**Hum to tune, instrumental only.** Until this is consistently good, nothing else is built.

Definition of "good" for this phase:

1. The listener recognizes the hummed tune in the result.
2. It sounds pleasant: in key, in time, chords that fit, a balanced mix.
3. It passes every enforced SOP rule.
4. It is ready for a story clip: 15-60 s, loudness about -14 LUFS, clean start and end.

## 4. Features today

### 4.1 Hum to tune (the focus)

| Step | What happens | Where |
|---|---|---|
| Record | Hum in the browser page, or upload an audio file | `index.html` |
| Clean up | Silence trimmed; speech (if any) detected and cut out so only humming is used | `analyze.py` (Whisper) |
| Notes | Pitch of the hum tracked and turned into notes | `arrange.py` (`extract_notes`) |
| Key and tempo | Key estimated from the notes; tempo chosen so the notes fit an eighth-note grid, within the genre's range | `producer.py` |
| Melody | Notes snapped to the grid, moved into the key, placed in the piano's right-hand range | `producer.py` |
| Chords | The genre progression whose chords best contain the melody's notes on beats 1 and 3 | `producer.py` (`harmonize`) |
| Arrangement | Piano right hand plays the hum; piano left hand plays roots; guitar strums real chord shapes; drums play a backbeat with fills | `producer.py` |
| Rule check | Every rule marked `enforced: true` in the SOPs is verified (18 rules today) | `checker.py` |
| Sound | Played with the GeneralUser GS sample set (FluidSynth), loudness -14 LUFS, fades | `producer.py` (`render`) |
| Output | Audio (WAV) and MIDI (editable in GarageBand), with a report: key, tempo, chords, checks, notes changed | `outputs/<session>/<job>/sop/` |

Genre available: **acoustic pop** (88-118 bpm, I-V-vi-IV family of progressions).

### 4.2 Studio screen (`studio.html`, the main page)

| Part | What it does |
|---|---|
| Tap to hum | One big button: tap to start and stop. Live level meter, timer, warnings for too short or silent recordings. Length choice (15/30/60 s) or upload a file. |
| Analysis | Speech and humming separated, notes, key and tempo found; anything the user said goes to the studio assistant. |
| Instrument tray | Piano, Guitar, Drums: drag into the editor (or click). Voices are shown locked ("coming soon"). |
| Editor | "Your tune" lane is always there; each instrument gets a lane showing its notes, with mute, volume and remove. Every change re-renders in about 1-2 s. Playhead, click a lane to jump. Key, tempo, length, chords, and a summary of the SOP checks. |
| Studio assistant | Chat with Qwen. It can change tempo (within the genre's range), length (15-60 s), which instruments play, mute and volume. It says plainly when something isn't possible yet (genre, other instruments, vocals, melody, rhythm patterns), and corrects itself when a request is outside the allowed range. |
| Song name and saving | Every hum becomes a song with an editable name. Each change saves automatically ("Saved to My songs"). |
| Download | One "Download song" button with three choices: for sharing (.m4a, about 1 MB for 30 s), best quality (.wav), notes only (.mid for GarageBand or Logic). Files are named "AiTuneStudio - <song name> - <key>". |
| My songs | List of all songs, newest first, 10 per page (Previous, page numbers, Next; `GET /api/songs?page=&per_page=`): play, open in the studio exactly as left, download, delete (with confirmation). |
| Storage | On My songs: space used (songs vs cache) and "Clear cache". Cache = hums that never became a song, older versions, downloaded .m4a copies, leftovers from the old pages. Always kept: each song's name and settings, hum, original recording and latest version; also the open song and anything changed in the last 10 minutes. Endpoints `GET /api/storage`, `POST /api/storage/clear`. |

Backend: `/api/analyze`, `/api/studio/render`, `/api/studio/chat`, `/api/studio/limits`, and for songs
`GET /api/songs`, `GET|PATCH|DELETE /api/songs/{id}`, `GET /api/songs/{id}/download?format=m4a|wav|mid` in `server.py`.

Storage (prototype): each song is a folder `outputs/<id>/` with the hum (`hum.wav`), `song.json` (name, settings,
latest version) and its 3 newest renders; older renders are deleted automatically. The native app should keep songs in
`~/Library/Application Support/AiTuneStudio/songs/` instead.
The previous page is at `/classic`.

### 4.2a About page

Header "About": the tagline; "$0 per song, 100% local, private"; how a hum becomes a song (listen with Whisper,
understand with Qwen, find the tune, arrange by SOPs, play with samples); what "zero cost" means (models downloaded once,
no per-song fees; needs a capable Mac); made by Sunil Unnikrishnan; open-source credits and licenses.
Speech recognition runs with `HF_HUB_OFFLINE=1` once its model is downloaded, so the app makes no network calls.

### 4.3 SOPs (the rules)

Plain YAML files in `sops/`, editable without code changes. Sources are listed in `sops/README.md`.

| File | Governs |
|---|---|
| `theory.yaml` | Tuning (A4 = 440 Hz), scales, chords, harmonizing rules |
| `genre_acoustic_pop.yaml` | Tempo, progressions, structure, roles, mix levels, humanizing |
| `piano.yaml` | Ranges, left/right-hand roles, register (no muddy low chords) |
| `guitar.yaml` | Standard tuning, playable chord shapes, strum pattern |
| `drums.yaml` | General MIDI kit map, groove, fills |

### 4.4 Supporting features

- **Speech while humming:** Whisper (speech-to-text) separates spoken instructions from humming;
  invented "speech" from humming is filtered out by confidence.
- **Planner:** Qwen (local LLM) reads what was said and the hum's measurements and proposes a plan
  (length, style). Today only the length is used by the producer.
- **Melody match measurement:** `melodycheck.py` scores how closely a result follows the hum
  (about 90% for a mix that contains the melody, about 40% for one that doesn't).

### 4.5 Parked (built or explored, not in scope now)

| Item | State | Why parked |
|---|---|---|
| Vocals (SoulX-Singer, 5 voice presets, singing SOP `sops/vocals.yaml`, `singer.py`) | Works in tests, not in the app | Voices need much more work; focus is the tune |
| ACE-Step AI arrangement ("AI model" options, `compose.py`) | In the app, off by default | Ignored the hum (melody match at the "no melody" level), sounded unpleasant |
| ACE-Step "lego" vocals (`sops/voices.yaml`) | Superseded by SoulX-Singer | Off-beat, out-of-tune singing |
| Song sketch with developed sections (`arrange.py` treatments) | Off by default | Sounded "all over the place" |
| Full song structure (intro/verse/chorus/bridge for 60-120 s songs) | Partly built for the AI path | Story clips are short |

## 5. Key decisions and what we learned

| Decision | Evidence |
|---|---|
| Notes are placed by rule-based code, not by a generative music model | ACE-Step followed the hum at 25-43% melody match (the "no melody" level is about 40%). The rule-based producer passed 18/18 rules and was judged "much better" by listening. |
| Instruments are rendered from a SoundFont | Predictable, in tune and in time; GeneralUser GS license allows commercial music. |
| The checker reads `enforced: true` from the SOPs | It caught an error in our own guitar SOP (wrong A-minor shape, 26 out-of-key notes). |
| Speech filter uses Whisper confidence | Real speech: log-probability about -0.3, word probability above 0.85. Words invented from humming: below -4 and below 0.6. |
| Melody moves only by whole octaves | Keeps the key when fitting ranges. |
| Measure every claim | A beat-alignment metric based on note onsets turned out unreliable for singing; a better test replaced it. |

## 6. Known issues (hum to tune)

1. **Sounds like a MIDI demo.** Clean, but not like a studio recording.
2. **Notes get changed to fit the rules.** Off-key notes are moved into the scale (4-25 per song in
   tests); strong-beat notes may move up to 2 semitones onto the chord. Out-of-tune humming makes this worse.
3. **Song length is approximate.** Songs came out 27-34 s for a 30 s request.
4. **Very short hums** (about 4 s) repeat a lot.
5. **One genre and one arrangement style.** Every song uses the same strum and drum pattern.
6. **The browser often records silence first** (2.5 s in one test), shortening the usable hum.
7. **The planner's style, tempo and key are ignored** by the producer.
8. **No automated test suite**; checks are run by hand in `tests/`.

## 7. Roadmap

### Now: make hum to tune consistently good

1. Collect 10-20 real hums (different lengths, keys, tempos, in and out of tune) as a test set.
2. Listening sessions: rate each result; turn feedback into SOP changes.
3. Fix the known issues above, in order of what listening shows matters most.
4. Arrangement variety inside the rules: a few strum, piano and drum patterns per genre, chosen to
   suit the hum (busy vs calm). This also gives the studio assistant more to work with ("busier drums", "softer guitar").
5. Exact lengths for story clips (15, 30, 60 s) with a clean ending.
6. Automated tests: run the test set, assert all enforced rules pass, track melody match.

### Next: more choice for the tune

7. Two or three more genre SOPs (for example lo-fi and cinematic): new YAML files, no new code.
8. Let the planner pick among options the SOPs allow (genre, energy, pattern) from what the user says.
9. Better instrument sound (a higher-quality sample set with a commercial-use license, or a light AI polish that
   keeps the notes, measured by melody match).

### Done: the Mac app, pilot version (see docs/DESKTOP.md)

`dist/AiTuneStudio-0.1.0.dmg`: Electron window over the bundled engine (own Python, ffmpeg, FluidSynth), models
downloaded on first launch with checksums, data in `~/Library/Application Support/AiTuneStudio/`, ad hoc signed.

### Later: the native macOS app

10. SwiftUI app: record, preview, choose, export.
11. One installer; models downloaded on first use into `~/Library/Application Support/AiTuneStudio/models/`,
    pinned versions and SHA-256 checks.
12. Smaller planner model (about 5 GB instead of the 22 GB Qwen 3.6 35B), so it runs on 16 GB Macs.
13. Remove ACE-Step from the install if it is no longer used.

### Parked: vocals

14. Vocals with SoulX-Singer, revisited after the tune is good. Starting point: `singer.py`,
    `sops/vocals.yaml`, `voices/`; last results 79-97% of notes in tune and 83-100% of words understood
    in the full mix with the vocal 4 dB above the music.

### Separate track: publishing

15. Getting clips into Instagram and TikTok music search requires a distributor (for example DistroKid);
    AI-generated parts are likely not copyrightable in the US. Not started.

## 8. Architecture (prototype)

```
Browser page (studio.html; the old page index.html is at /classic)
   │  HTTP, localhost:8002
AiTuneStudio backend (server.py, FastAPI)
   ├─ analyze.py     Whisper: speech vs hum; hum measurements
   ├─ planner.py     Qwen via llama.cpp (localhost:8090): plan, lyrics
   ├─ producer.py    hum -> notes -> key/tempo -> chords -> parts -> MIDI -> audio (FluidSynth)
   ├─ checker.py     verifies the SOP rules
   └─ sops/*.yaml    the rules
Parked: compose.py + ACE-Step server (localhost:8001); singer.py + engines/soulx (SoulX-Singer)
```

## 9. Components, locations and licenses

| Component | Use | Location | Size | License |
|---|---|---|---|---|
| AiTuneStudio code, SOPs | everything | `~/AiTuneStudio/` | small | ours |
| GeneralUser GS SoundFont | instrument sounds | `~/AiTuneStudio/soundfonts/` | 31 MB | free for private and commercial music |
| FluidSynth | renders MIDI to audio | Homebrew | small | LGPL-2.1 |
| ffmpeg | decodes recordings, mix, loudness, .m4a | Homebrew | small | GPL-3.0 (Homebrew build); a shipped app should bundle an LGPL build or comply with GPL |
| Whisper large-v3-turbo (MLX) | speech in recordings | `~/.cache/huggingface/hub/` | 1.5 GB | MIT |
| Qwen 3.6 35B + llama.cpp | planner, lyrics | `~/Library/Application Support/SimpleCut/models/` (borrowed from SimpleCut) | 22 GB | Apache-2.0 / MIT |
| ACE-Step 1.5 (XL Turbo, base, others) | parked AI paths, voice clips | `~/ACE-Step-1.5/` | 34 GB | MIT code; check weights before shipping |
| SoulX-Singer | parked vocals | code `~/AiTuneStudio/engines/soulx/`, model `~/Library/Application Support/AiTuneStudio/models/soulx-singer/` | 2.8 GB | Apache-2.0 |

## 10. How to run (prototype)

1. Qwen planner: `cd ~/Library/Application\ Support/SimpleCut/models && ./llama/b13368/llama-server -m qwen3.6-35b-a3b/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --port 8090 --jinja -c 8192`
2. Web app: `cd ~/AiTuneStudio && .venv/bin/python server.py`, then open http://127.0.0.1:8002
3. Command line, no server needed: `cd ~/AiTuneStudio && .venv/bin/python producer.py HUM_FILE OUT_DIR --length 30` (any audio format)

The ACE-Step server (port 8001) is only needed for the parked AI options.
