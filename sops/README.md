# AiTuneStudio SOPs

These files are the rules the arranger follows and the checker enforces. They are plain YAML:
edit a value, and the next song follows it. Nothing is fetched at run time.

| File | What it governs |
|---|---|
| `theory.yaml` | Tuning, scales, chords, how a melody is harmonized |
| `genre_acoustic_pop.yaml` | Tempo, progressions, structure and instrument roles for the first genre |
| `piano.yaml` | Range, left/right hand roles, voicing rules, patterns |
| `guitar.yaml` | Tuning, playable chord shapes, strum patterns |
| `drums.yaml` | Kit map, groove, fills, dynamics |

Rules marked `enforced: true` are checked on every song; a song that breaks one is fixed or rejected.
Other values are defaults the arranger uses.

## Sources

The rules summarize common practice from these references (paraphrased, not copied):

- Tuning and guitar strings: standard tuning E2 A2 D3 G3 B3 E4 at A4 = 440 Hz
  ([Wikipedia: Guitar tunings](https://en.wikipedia.org/wiki/Guitar_tunings)).
- Piano left hand by register: full triads only around middle C, open fifths lower, single roots or octaves
  at the bottom ([Nathaniel School](https://www.nathanielschool.com/lessons/piano-left-hand-accompaniment-what-to-play-in-each-register/));
  avoid root-position triads in the left hand ([Grace Music](https://gracemusic.us/playing-from-charts-part-2-basic-chord-voicing/));
  right hand on the melody, left hand on chords ([Nathaniel School](https://www.nathanielschool.com/lessons/5-left-hand-piano-accompaniment-patterns-for-a-melody/)).
- Harmonizing: land on chord tones at chord changes and on strong beats, choose chords that contain the
  melody's landing notes ([Nathaniel School](https://www.nathanielschool.com/lessons/how-to-write-a-melody-over-chords-using-chord-tones/)).
- Pop progressions: I-V-vi-IV and its rotations ([pianolog](https://pianolog.com/chords-modern-pop/)).
- Drums: backbeat on 2 and 4, kick on 1 and 3, eighth-note hi-hats
  ([Open Music Theory](https://viva.pressbooks.pub/openmusictheory/chapter/drumbeats/),
  [Soundbrenner](https://www.soundbrenner.com/blogs/articles/rock-beat)).
- Mix frequency bands and acoustic guitar starting points
  ([tonal.fm](https://www.tonal.fm/guides/frequency-chart), [Audible Genius](https://audiblegenius.com/blog/eq-cheat-sheet)).
- General MIDI program and percussion numbers: the General MIDI 1 standard.

Wavelength (speed of sound / frequency) is a room-acoustics quantity and is not used for writing music.
