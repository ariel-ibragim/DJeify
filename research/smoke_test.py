"""GPU smoke test: run each Phase 0 model once on one track and report time + peak VRAM."""

import sys
import time

import numpy as np
import torch

path = sys.argv[1]
dev = "cuda"


def report(name, t0):
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"{name:12s} {time.time() - t0:6.1f}s  peak VRAM {peak:.2f} GB")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()


import librosa

audio, sr = librosa.load(path, sr=44100, mono=False)
print(f"loaded {audio.shape[-1] / sr:.0f}s of audio")

# 1) Beat This! (beats + downbeats)
from beat_this.inference import Audio2Beats

t0 = time.time()
a2b = Audio2Beats(checkpoint_path="final0", device=dev, dbn=False)
beats, downbeats = a2b(audio.mean(0), sr)
bpm = 60 / np.median(np.diff(beats))
print(f"  {len(beats)} beats, {len(downbeats)} downbeats, ~{bpm:.1f} BPM")
del a2b
report("beat_this", t0)

# 2) HTDemucs (stems)
from demucs.apply import apply_model
from demucs.pretrained import get_model

t0 = time.time()
model = get_model("htdemucs").to(dev).eval()
wav = torch.from_numpy(audio).float()
ref = wav.mean(0)
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    stems = apply_model(model, ((wav - ref.mean()) / ref.std())[None], device=dev, segment=7.8, overlap=0.25)[0]
vocals = stems[model.sources.index("vocals")].float().cpu().numpy()
vocal_rms = np.sqrt((vocals**2).mean())
print(f"  stems {model.sources}, vocal RMS {vocal_rms:.3f}")
del model, stems
report("htdemucs", t0)

# 3) faster-whisper on the vocal stem (first 60 s)
from faster_whisper import WhisperModel

t0 = time.time()
wm = WhisperModel("large-v3-turbo", device=dev, compute_type="int8_float16")
voc16 = librosa.resample(vocals.mean(0)[: 60 * 44100], orig_sr=44100, target_sr=16000)
segments, _ = wm.transcribe(voc16, word_timestamps=True, vad_filter=True)
lines = [s.text.strip() for s in segments]
print("  first lines:", lines[:3])
del wm
report("whisper", t0)
