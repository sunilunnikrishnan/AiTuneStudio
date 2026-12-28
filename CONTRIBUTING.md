# Contributing

Bug reports and small pull requests are welcome. For anything big, open an issue first.

## Privacy rules

- Never put a real recording, or anything made from one (hums, songs, transcripts, voices), in an issue, a test, a
  commit or a screenshot. Tests make their own synthetic hums (`tests/synth.py`); `.gitignore` keeps audio out.
- Nothing may leave the computer unless the person chose it. A new network connection must be listed in the README's
  "What leaves your Mac" and on the setup screen.
- No API keys, accounts or cloud services in the code.

## Music rules

The SOP files in `sops/` are the source of truth for every note. A rule that must always hold gets `enforced: true` and a
check in `checker.py`; `tests/test_studio.py` fails if an enforced rule has no check.

## Tests

```sh
.venv/bin/python -m pytest -q tests        # about 20 seconds, no AI models needed
```

`tests/app_mode_check.py <empty folder>` runs the engine the way the app does (first-run downloads, the assistant,
a song) and needs the models.

## Your contribution's license

By opening a pull request you license it under GPL-3.0, like the rest of AiTuneStudio, and confirm that you
wrote it or may contribute it on these terms.

## Releasing

Set the version in `desktop/package.json`, add its section to `CHANGELOG.md`, commit, then push a tag like `v0.1.0`.
GitHub builds a draft release with the DMG, its checksum and the FFmpeg and FluidSynth sources. It also runs
`bench/hum_accuracy.py` on the engine inside the DMG and puts the results in the release notes, next to the previous
release's numbers (saved with each release as `hum-accuracy.json`). If a number gets more than 3 points worse, the
notes say so: find out why before pressing Publish. Open the DMG on a Mac before pressing Publish.

To check a change before releasing it:

    PATH="$PWD/desktop/vendor/tools/bin:$PATH" .venv/bin/python bench/hum_accuracy.py
