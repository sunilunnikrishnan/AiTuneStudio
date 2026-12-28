# Software, models and samples by others

AiTuneStudio itself is under [GPL-3.0](LICENSE). It stands on the work below. Inside the app, license texts are in
`AiTuneStudio.app/Contents/Resources/engine/licenses` and beside each Python library.

## Inside the app

| What | License |
|---|---|
| [Electron](https://www.electronjs.org) and Chromium | MIT; Chromium's are in the app's `LICENSES.chromium.html` |
| [Python](https://www.python.org) 3.12, from [python-build-standalone](https://github.com/astral-sh/python-build-standalone) | PSF-2.0 and others |
| [FFmpeg](https://ffmpeg.org) 9.1, built audio-only without GPL parts | LGPL-2.1-or-later; its source is attached to each release |
| [FluidSynth](https://www.fluidsynth.org) 2.6.4 | LGPL-2.1-or-later; its source is attached to each release |
| [GeneralUser GS](https://www.schristiancollins.com/generaluser) by S. Christian Collins, the instrument samples | Free for private and commercial music ([license](https://github.com/mrbumpy409/GeneralUser-GS/blob/main/documentation/LICENSE.txt)) |
| [MLX](https://github.com/ml-explore/mlx), [mlx-whisper](https://github.com/ml-explore/mlx-examples) | MIT |
| [librosa](https://librosa.org), NumPy, SciPy, numba, llvmlite, scikit-learn, soundfile, soxr | ISC, BSD and others |
| [pretty_midi](https://github.com/craffel/pretty-midi), mido | MIT |
| [FastAPI](https://fastapi.tiangolo.com), Starlette, Uvicorn, Pydantic, PyYAML | MIT and others |

## Downloaded on first launch

| What | License |
|---|---|
| [Whisper](https://github.com/openai/whisper) large-v3-turbo, MLX conversion by [mlx-community](https://huggingface.co/mlx-community/whisper-large-v3-turbo) | MIT |
| [llama.cpp](https://github.com/ggml-org/llama.cpp), build b13368 | MIT |
| [Qwen](https://github.com/QwenLM) 3.6 35B or 3.5 9B, GGUF quantizations by [Unsloth](https://huggingface.co/unsloth) | Apache-2.0 |

## Used to build or test only

uv, Node, electron-builder, cmake, pytest, Playwright.

## Parked work in this repository, not in the app

`singer.py`, `sops/vocals.yaml` and `sops/voices.yaml` were used with [SoulX-Singer](https://github.com/Soul-AILab/SoulX-Singer)
(Apache-2.0) and [ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) (MIT); `compose.py` with ACE-Step. Neither is
included here or in the app.
