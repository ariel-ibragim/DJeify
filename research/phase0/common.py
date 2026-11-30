"""Shared paths and helpers for the Phase 0 analysis pipeline."""

import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
OUT = ROOT / "out"
DEMIX = CACHE / "demix" / "htdemucs"

AUDIO_EXTS = {".mp3", ".flac", ".wav", ".m4a", ".ogg", ".aiff"}
STEMS = ("drums", "bass", "other", "vocals")
SR = 44100


def list_tracks(music_dir: Path) -> list[Path]:
    return sorted(p for p in Path(music_dir).iterdir() if p.suffix.lower() in AUDIO_EXTS)


def cache_path(stage: str, track: Path, ext: str = ".json") -> Path:
    p = CACHE / stage / f"{track.stem}{ext}"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def stem_path(track: Path, stem: str) -> Path:
    return DEMIX / track.stem / f"{stem}.wav"


def has_stems(track: Path) -> bool:
    return all(stem_path(track, s).exists() for s in STEMS)


def load_stems(track: Path) -> dict[str, np.ndarray]:
    """Mono float32 stems at 44.1 kHz."""
    out = {}
    for s in STEMS:
        x, sr = sf.read(stem_path(track, s), dtype="float32", always_2d=True)
        assert sr == SR, (track, s, sr)
        out[s] = x.mean(1)
    return out


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False))


def load_json(path: Path):
    return json.loads(path.read_text())


def todo(stage: str, tracks: list[Path], force: bool, ext: str = ".json") -> list[Path]:
    return [t for t in tracks if force or not cache_path(stage, t, ext).exists()]


@contextmanager
def timed(label: str):
    t0 = time.time()
    print(f"==> {label}", flush=True)
    yield
    print(f"    {label} done in {time.time() - t0:.0f}s", flush=True)


def free_gpu():
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
