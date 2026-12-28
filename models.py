"""The AI models AiTuneStudio downloads on first use, pinned to exact versions and checked by SHA-256.

    <models>/whisper-large-v3-turbo/   speech recognition (MLX)
    <models>/llama/b13368/             llama.cpp's server, which runs the assistant model
    <models>/qwen3.6-35b/ or qwen3.5-9b/   the studio assistant, chosen by this Mac's memory

A file is written as NAME.part, resumes where it stopped, and gets its real name only once its size and checksum match.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tarfile
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import appdirs

HF = "https://huggingface.co"


@dataclass(frozen=True)
class File:
    name: str
    url: str
    size: int
    sha256: str


@dataclass(frozen=True)
class Model:
    id: str
    label: str
    files: tuple[File, ...]
    license: str
    unpack: bool = False          # a .tar.gz to unpack in place
    memory: int = 0               # bytes of memory the Mac needs to run it comfortably

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)


def _hf(repo: str, rev: str, name: str, size: int, sha: str) -> File:
    return File(name, f"{HF}/{repo}/resolve/{rev}/{name}", size, sha)


WHISPER = Model("whisper-large-v3-turbo", "Speech recognition (Whisper)", (
    _hf("mlx-community/whisper-large-v3-turbo", "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb", "config.json", 268,
        "b34fc29e4e11e0a25e812775dd67f4dd16fc2c8eb43d28ae25ff7d660ecb6379"),
    _hf("mlx-community/whisper-large-v3-turbo", "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb", "weights.safetensors", 1613977612,
        "951ed3fc1203e6a62467abb2144a96ce7eafca8fa77e3704fdb8635ff3e7f8a6"),
), "MIT")

LLAMA_BUILD = "b13368"
LLAMA = Model("llama", "Assistant engine (llama.cpp)", (
    File(f"llama-{LLAMA_BUILD}-bin-macos-arm64.tar.gz",
         f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}/llama-{LLAMA_BUILD}-bin-macos-arm64.tar.gz",
         17629551, "615d610946ca893197d29d6fe4fced29db4a65aafc06c6883617902cdf8b066c"),
), "MIT", unpack=True)

ASSISTANTS = (  # smallest first
    Model("qwen3.5-9b", "Studio assistant (Qwen 3.5 9B)", (
        _hf("unsloth/Qwen3.5-9B-GGUF", "3885219b6810b007914f3a7950a8d1b469d598a5", "Qwen3.5-9B-Q4_K_M.gguf", 5680522464,
            "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8"),
    ), "Apache-2.0", memory=16 * 2**30),
    Model("qwen3.6-35b", "Studio assistant (Qwen 3.6 35B)", (
        _hf("unsloth/Qwen3.6-35B-A3B-GGUF", "a483e9e6cbd595906af30beda3187c2663a1118c", "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
            22134528992, "ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61"),
    ), "Apache-2.0", memory=48 * 2**30),
)


def mac_memory() -> int:
    try:
        return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip())
    except Exception:
        return 0


def assistant() -> Model:
    """The most capable assistant this Mac runs comfortably (AITUNE_ASSISTANT can name one)."""
    want = os.environ.get("AITUNE_ASSISTANT")
    if want:
        return next(m for m in ASSISTANTS if m.id == want)
    mem = mac_memory()
    return next((m for m in reversed(ASSISTANTS) if mem >= m.memory), ASSISTANTS[0])


def needed() -> list[Model]:
    return [WHISPER, LLAMA, assistant()]


def folder(m: Model) -> Path:
    return appdirs.MODELS / (f"llama/{LLAMA_BUILD}" if m is LLAMA else m.id)


def ready(m: Model) -> bool:
    d = folder(m)
    if m.unpack:
        return (d / "llama-server").exists()
    return all((d / f.name).exists() and (d / f.name).stat().st_size == f.size for f in m.files)


def path(m: Model, name: str | None = None) -> Path:
    return folder(m) / (name or m.files[0].name)


# ------------------------------------------------------------------ downloading

@dataclass
class Progress:
    state: str = "idle"           # idle, downloading, checking, done, failed
    done: int = 0
    total: int = 0
    current: str = ""
    error: str = ""
    started: float = 0.0
    per_model: dict = field(default_factory=dict)
    reused: list = field(default_factory=list)


PROGRESS = Progress()
_lock = threading.Lock()


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def _download(f: File, dest: Path, on_bytes) -> None:
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tries = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have >= f.size:
            break
        req = urllib.request.Request(f.url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:       # the server sent the whole file again
                    on_bytes(-have)
                    have = 0
                    part.unlink(missing_ok=True)
                with part.open("ab") as out:
                    while chunk := r.read(1 << 20):
                        out.write(chunk)
                        on_bytes(len(chunk))
            tries = 0
        except Exception as e:
            tries += 1
            if tries >= 6:
                raise RuntimeError(f"the connection kept dropping ({type(e).__name__}); try again to resume") from None
            time.sleep(min(2 ** tries, 30))
    PROGRESS.state, PROGRESS.current = "checking", f.name
    if part.stat().st_size != f.size or _sha256(part) != f.sha256:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"{f.name} arrived damaged and was deleted; try again")
    part.replace(dest)


# ------------------------------------------------------------------ reusing models already on this Mac
HOME = Path.home()
# Folders other AI apps keep models in (searched by file name)
KNOWN_FOLDERS = [
    HOME / "Library/Application Support/SimpleCut/models",
    HOME / ".lmstudio/models", HOME / ".cache/lm-studio/models",
    HOME / "Library/Caches/llama.cpp", HOME / ".cache/llama.cpp",
    HOME / "jan/models", HOME / "Library/Application Support/nomic.ai/GPT4All",
    HOME / "Library/Application Support/AiTuneStudio/models",   # the development copy, when the app uses another folder
]


def _candidates(f: File) -> list[Path]:
    """Files elsewhere on this Mac that may be this one: same name or named by its checksum, and the same size."""
    found: list[Path] = []
    found += HOME.glob(f".cache/huggingface/hub/models--*/blobs/{f.sha256}")   # Hugging Face names large files by SHA-256
    found += [HOME / ".ollama/models/blobs" / f"sha256-{f.sha256}"]            # so does Ollama
    for d in KNOWN_FOLDERS:
        if d.is_dir():
            found += d.rglob(f.name)
    try:  # Spotlight: anywhere on the Mac, without scanning the disk
        out = subprocess.run(["mdfind", f"kMDItemFSName == '{f.name}'"], capture_output=True, text=True, timeout=10).stdout
        found += [Path(p) for p in out.splitlines() if p]
    except Exception:
        pass
    mine = appdirs.MODELS.resolve()
    seen, keep = set(), []
    for p in found:
        try:
            r = p.resolve()
            if r in seen or not r.is_file() or r.stat().st_size != f.size or mine in r.parents:
                continue
            seen.add(r)
            keep.append(r)
        except OSError:
            continue
    return keep


def _same_disk(a: Path, b: Path) -> bool:
    try:
        return a.stat().st_dev == b.stat().st_dev
    except OSError:
        return False


def _adopt(f: File, dest: Path) -> Path | None:
    """Reuse an identical copy already on this Mac: checked by SHA-256, then cloned (APFS), which takes no extra space.
    Returns the file it came from, or None when there's none on this disk."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for src in _candidates(f):
        if not _same_disk(src, dest.parent):
            continue
        PROGRESS.state, PROGRESS.current = "checking", f"{f.name} found in {src.parent}"
        if _sha256(src) != f.sha256:
            continue
        part = dest.with_name(dest.name + ".part")
        part.unlink(missing_ok=True)
        r = subprocess.run(["cp", "-c", str(src), str(part)], capture_output=True)   # clonefile: shares the disk blocks
        if r.returncode != 0 or part.stat().st_size != f.size:
            part.unlink(missing_ok=True)
            continue
        part.replace(dest)
        return src
    return None


def found_on_mac(m: Model) -> list[str]:
    """For the setup screen: where an existing copy of each file was seen (not yet checked)."""
    if m.unpack:
        return []
    out = []
    for f in m.files:
        if f.size < 100e6:      # small files (a config) are quick to download either way
            continue
        c = [p for p in _candidates(f) if _same_disk(p, appdirs.MODELS)]
        if c:
            out.append(str(c[0]))
    return out


def _fetch(m: Model) -> None:
    d = folder(m)
    for f in m.files:
        dest = d / f.name
        if not (dest.exists() and dest.stat().st_size == f.size) and not m.unpack:
            src = _adopt(f, dest)
            if src:
                PROGRESS.reused.append({"file": f.name, "from": str(src), "bytes": f.size})
                PROGRESS.done += f.size
                PROGRESS.per_model[m.id] = PROGRESS.per_model.get(m.id, 0) + f.size
                continue
        if not (dest.exists() and dest.stat().st_size == f.size):
            PROGRESS.state, PROGRESS.current = "downloading", f"{m.label}: {f.name}"

            def add(n):
                PROGRESS.done += n
                PROGRESS.per_model[m.id] = PROGRESS.per_model.get(m.id, 0) + n
            _download(f, dest, add)
        else:
            PROGRESS.done += f.size
            PROGRESS.per_model[m.id] = PROGRESS.per_model.get(m.id, 0) + f.size
    if m.unpack:
        packed = d / m.files[0].name
        with tarfile.open(packed) as t:
            t.extractall(d, filter="data")
        inner = next((p for p in d.rglob("llama-server") if p.is_file()), None)
        if inner is None:
            raise RuntimeError("the llama.cpp download has no server in it")
        if inner.parent != d:  # the release keeps its files in a subfolder
            for p in inner.parent.iterdir():
                shutil.move(str(p), d / p.name)
        packed.unlink()
        for p in d.iterdir():
            if p.is_file() and os.access(p, os.X_OK):
                subprocess.run(["xattr", "-d", "com.apple.quarantine", str(p)], capture_output=True)


def start_downloads() -> None:
    """Download whatever is missing, in the background. Calling it again while it runs does nothing."""
    with _lock:
        if PROGRESS.state in ("downloading", "checking"):
            return
        missing = [m for m in needed() if not ready(m)]
        PROGRESS.__init__(state="downloading", total=sum(m.size for m in needed()), started=time.time())
        PROGRESS.done = sum(m.size for m in needed() if ready(m))

    def run():
        try:
            for m in missing:
                _fetch(m)
            PROGRESS.state, PROGRESS.current = "done", ""
        except Exception as e:
            PROGRESS.state, PROGRESS.error = "failed", str(e)
    threading.Thread(target=run, daemon=True).start()


_found: dict[str, tuple[float, list[str]]] = {}


def _found_cache(m: Model) -> list[str]:
    """found_on_mac() searches Spotlight, so the setup screen's polling reuses an answer for a minute."""
    t, v = _found.get(m.id, (0.0, []))
    if time.time() - t > 60:
        v = found_on_mac(m)
        _found[m.id] = (time.time(), v)
    return v


def status() -> dict:
    items = []
    for m in needed():
        r = ready(m)
        items.append({"id": m.id, "label": m.label, "size": m.size, "ready": r, "license": m.license,
                      "found": [] if r else _found_cache(m)})
    return {"ready": all(i["ready"] for i in items), "models": items, "folder": str(appdirs.MODELS),
            "download": {"state": PROGRESS.state, "done": PROGRESS.done, "total": PROGRESS.total, "current": PROGRESS.current,
                         "error": PROGRESS.error, "reused": PROGRESS.reused, "elapsed": round(time.time() - PROGRESS.started, 1) if PROGRESS.started else 0},
            "memory_gb": round(mac_memory() / 2**30)}
