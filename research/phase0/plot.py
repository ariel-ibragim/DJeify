"""One diagnostic chart per track: sections, beat grid, stem energy, vocals/lyrics, chroma."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from .common import CACHE, OUT, STEMS, cache_path, load_json, stem_path

SECTION_COLORS = {
    "start": "#d9d9d9", "end": "#d9d9d9", "intro": "#9ecae1", "outro": "#9ecae1",
    "verse": "#a1d99b", "chorus": "#fc9272", "bridge": "#dadaeb", "inst": "#fdd0a2",
    "solo": "#fdae6b", "break": "#c7e9c0",
}
STEM_COLORS = {"drums": "#636363", "bass": "#3182bd", "other": "#31a354", "vocals": "#e6550d"}
PITCHES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _envelope(track: Path, hop_s: float = 0.05):
    mix = None
    for s in STEMS:
        x, sr = sf.read(stem_path(track, s), dtype="float32", always_2d=True)
        mix = x.mean(1) if mix is None else mix + x.mean(1)
    hop = int(sr * hop_s)
    n = len(mix) // hop
    frames = mix[: n * hop].reshape(n, hop)
    return np.arange(n) * hop_s, frames.min(1), frames.max(1)


def plot_track(track: Path) -> Path | None:
    prof_p = CACHE / "profiles" / f"{track.stem}.json"
    if not prof_p.exists():
        return None
    prof = load_json(prof_p)
    a1 = load_json(cache_path("allin1", track))
    npz = np.load(cache_path("features", track, ".npz"))
    lyr_p = cache_path("lyrics", track)
    lyr = load_json(lyr_p) if lyr_p.exists() else None
    beats = npz["beats"]
    dur = prof["duration"]

    fig, axes = plt.subplots(4, 1, figsize=(22, 11), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.6, 1.0, 1.2]})
    ax_wave, ax_stem, ax_voc, ax_chroma = axes

    # 1) waveform + sections + downbeats
    t, lo, hi = _envelope(track)
    for seg in prof["segments"]:
        ax_wave.axvspan(seg["start"], seg["end"], color=SECTION_COLORS.get(seg["label"], "#eeeeee"), alpha=0.8, lw=0)
        if seg["end"] - seg["start"] > 3:
            ax_wave.text((seg["start"] + seg["end"]) / 2, 1.02, f"{seg['label']}{' (' + seg['tag'] + ')' if seg.get('tag') else ''}\n{seg['bars']} bars",
                         ha="center", va="bottom", fontsize=8, transform=ax_wave.get_xaxis_transform())
    ax_wave.fill_between(t, lo, hi, color="#252525", lw=0)
    for db in a1["downbeats"]:
        ax_wave.axvline(db, color="#000000", lw=0.4, alpha=0.35)
    ax_wave.set_ylim(-1.05, 1.05)
    ax_wave.set_ylabel("mix")

    # 2) per-stem energy per beat
    if len(beats):
        for s in STEMS:
            ax_stem.step(beats, npz[f"rms_{s}"], where="post", color=STEM_COLORS[s], lw=1, label=s)
        ax_stem.step(beats, npz["rms_mix"], where="post", color="black", lw=1.4, label="mix")
    ax_stem.set_ylim(-60, 0)
    ax_stem.set_ylabel("dBFS / beat")
    ax_stem.legend(loc="lower left", ncol=5, fontsize=8)

    # 3) vocal activity (stem energy, top band) vs lyrics (Whisper words, bottom band) + line starts
    if len(beats):
        widths = npz["beat_ends"] - beats
        v, ly = npz["vocal_active"], npz["lyric_active"]
        ax_voc.bar(beats[v], 0.45, bottom=0.55, width=widths[v], align="edge", lw=0, color=STEM_COLORS["vocals"], alpha=0.7)
        ax_voc.bar(beats[ly], 0.45, bottom=0.0, width=widths[ly], align="edge", lw=0, color="#756bb1", alpha=0.7)
    if lyr:
        last_x = -1e9
        for s in lyr["segments"]:
            ax_voc.axvline(s["start"], ymin=0, ymax=0.5, color="#3f007d", lw=0.6)
            if s["start"] - last_x > 9:  # only label lines that have room
                ax_voc.text(s["start"] + 0.3, 0.05, " ".join(s["text"].split()[:4]), fontsize=7, va="bottom", clip_on=True)
                last_x = s["start"]
    ax_voc.set_ylim(0, 1.0)
    ax_voc.set_yticks([0.22, 0.77], ["lyrics", "vocal\nstem"], fontsize=8)

    # 4) beat-synchronous chroma
    if len(beats):
        ch = npz["chroma"].T
        ch = ch / (ch.max(0, keepdims=True) + 1e-9)
        for b0, b1, col in zip(beats, npz["beat_ends"], ch.T):
            ax_chroma.imshow(col[:, None], extent=(b0, b1, 0, 12), origin="lower", aspect="auto",
                             cmap="magma", vmin=0, vmax=1, interpolation="nearest")
    ax_chroma.set_ylim(0, 12)
    ax_chroma.set_yticks(np.arange(12) + 0.5, PITCHES, fontsize=7)
    ax_chroma.set_ylabel("chroma")
    ax_chroma.set_xlabel("time (s)")
    ax_chroma.set_xlim(0, dur)
    ax_chroma.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(15))
    ax_chroma.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{int(x // 60)}:{int(x % 60):02d}"))

    genres = ", ".join(f"{g.split('---')[-1]} {p:.2f}" for g, p in (prof["genre_top"] or [])[:3])
    agree = prof["beat_agreement_f"]
    fig.suptitle(
        f"{prof['track']}\n"
        f"{prof['bpm']} BPM (stability {prof['tempo_stability']})  ·  key {prof['key']} ({prof['key_strength']})  ·  "
        f"{prof['lufs_mono']} LUFS  ·  beat agreement {agree}  ·  vocals {prof['vocal_ratio']}  ·  {genres}",
        fontsize=11,
    )
    fig.tight_layout()
    out = OUT / "plots" / f"{track.stem}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return out
