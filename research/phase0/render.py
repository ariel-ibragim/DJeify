"""Render a MixScript to one audio file.

- Song bodies are copied untouched. Only blend overlaps are time-stretched (Rubber Band via pedalboard),
  with the tempo ramping beat by beat from song A's tempo to song B's so both grids stay locked.
- Blends are built from the Demucs stems: B's drums (and melody, if the keys fit) come in under A's last lines,
  the bass swaps on the half, A's beat fades out, and B's vocals start on its drop. Vocals never overlap.
  When B has no intro to play under A, its first bars (beat only) are looped instead.
- Echo-out = the last beat of A repeated on the beat, each repeat quieter and thinner, then B drops.
"""

from pathlib import Path

import numpy as np
import soundfile as sf
from pedalboard import Limiter, Pedalboard
from scipy.signal import butter, sosfiltfilt

from .common import SR, STEMS, stem_path
from .plan import load_song, mmss

XFADE = 0.012     # s, click guard at cuts
PAD = 0.5         # s of untouched audio on each side of a stretched piece, used to splice it in
ECHO_REPEATS = 7
ECHO_FEEDBACK = 0.6


def _n(t: float) -> int:
    return int(round(t * SR))


def _read(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        import librosa

        x = librosa.resample(x.T, orig_sr=sr, target_sr=SR, res_type="soxr_hq").T.astype(np.float32)
    return np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2]


def _slice(x: np.ndarray, a: float, b: float) -> np.ndarray:
    out = np.zeros((max(0, _n(b) - _n(a)), 2), np.float32)
    i0, i1 = max(0, _n(a)), min(len(x), _n(b))
    if i1 > i0:
        out[i0 - _n(a) : i1 - _n(a)] = x[i0:i1]
    return out


def _stretch(x: np.ndarray, keys: list[tuple[float, float]]) -> np.ndarray:
    """Time-stretch x along a key map [(source s, target s)], both relative to the piece start.

    Uses pedalboard's Rubber Band binding with a per-sample speed. In testing it kept beats within ±4 ms of
    their targets; the CLI's --timemap drifted 35–55 ms early with the R3 engine.
    """
    from pedalboard import time_stretch

    k = np.asarray(keys, dtype=np.float64)
    ratio = np.diff(k[:, 1]) / np.diff(k[:, 0])                  # target / source duration, per key segment
    seg = np.clip(np.searchsorted(k[:, 0], np.arange(len(x)) / SR, side="right") - 1, 0, len(ratio) - 1)
    y = time_stretch(np.ascontiguousarray(x.T), SR, stretch_factor=1.0 / ratio[seg], high_quality=True).T
    n = _n(k[-1, 1])
    return y[:n] if len(y) >= n else np.pad(y, ((0, n - len(y)), (0, 0)))


def _ramp(t: np.ndarray, t0: float, t1: float, kind: str = "lin") -> np.ndarray:
    u = np.clip((t - t0) / max(t1 - t0, 1e-6), 0, 1)
    return {"lin": u, "in": np.sin(u * np.pi / 2), "out": np.cos(u * np.pi / 2)}[kind]


def _beats_in(beats: np.ndarray, a: float, b: float) -> np.ndarray:
    return beats[(beats >= a - 0.02) & (beats <= b + 0.02)]


def _pair(ap: np.ndarray, bp: np.ndarray, m: float):
    """Matching beat lists for A and B: every beat at 1:1, every other beat of the faster song in half time."""
    if m == 2 and len(bp) == 2 * len(ap) - 1:
        bp = bp[::2]
    elif m == 0.5 and len(ap) == 2 * len(bp) - 1:
        ap = ap[::2]
    return (ap, bp) if len(ap) == len(bp) and len(ap) >= 2 else None


def _blend_gains(ev: dict, incoming: bool):
    """Per-stem gain curves over the overlap [g0, g1] (output clock)."""
    g0, g1, beat, ok = ev["g0"], ev["g1"], ev["beat"], ev["keys_ok"]
    D = g1 - g0
    at = lambda u: g0 + u * D  # noqa: E731
    last = 1 - beat / D

    def gains(t: np.ndarray) -> dict:
        swap = _ramp(t, at(0.5) - beat / 2, at(0.5) + beat / 2)
        if incoming:
            return {"drums": _ramp(t, at(0), at(0.5), "in"), "bass": swap,
                    "other": _ramp(t, at(0.25), at(0.5), "in") if ok else _ramp(t, at(last), g1, "in"),
                    "vocals": _ramp(t, g1 - beat / 2, g1, "in")}
        return {"drums": _ramp(t, at(0.375), at(0.75), "out"), "bass": 1 - swap,
                "other": _ramp(t, at(0.5), g1 if ok else at(last), "out"),
                "vocals": _ramp(t, g1, g1 + beat, "out")}

    return gains


def _src(x: np.ndarray, a: float, b: float, loop, mute_loop: bool) -> np.ndarray:
    """Source audio for [a, b]; times before a looped entry map into the loop."""
    if not loop or a >= loop[1]:
        return _slice(x, a, b)
    v0, E, span = loop
    tv = a + np.arange(_n(b) - _n(a)) / SR
    real = np.where(tv < E, E + np.mod(tv - v0, span), tv)
    idx = np.clip(np.round(real * SR).astype(int), 0, len(x) - 1)
    out = x[idx]
    if mute_loop:
        out[tv < E] = 0
    return out


def timeline(ms: dict) -> tuple[list, list, list]:
    """Where every song sits on the output clock. Returns (songs, per-track placement, events)."""
    songs = [load_song(t["name"], t["path"]) for t in ms["tracks"]]
    T = [{"ramp_in": None, "ramp_out": None, "loop": None, "tail": 0.0} for _ in songs]
    first = ms["tracks"][0]
    T[0]["src_start"], T[0]["offset"] = first["play_from"], -first["play_from"]
    events = []
    for k, tr in enumerate(ms["transitions"]):
        a, b, A, B = songs[k], songs[k + 1], T[k], T[k + 1]
        X, E = ms["tracks"][k]["exit"], ms["tracks"][k + 1]["entry"]
        tX = X + A["offset"]
        if tr["type"] == "blend":
            nb, mb, m, L = tr["bars"], tr["b_bars"], tr["ratio"], tr["loop"]
            ia, ib = a.bar_at(X), b.bar_at(E)
            ap, adb = _beats_in(a.beats, a.downbeats[ia - nb], X), a.downbeats[ia - nb : ia + 1]
            if L:  # virtual intro for B: its first L bars, repeated, ending at its entry
                span = float(b.downbeats[ib + L] - E)
                v0 = E - (mb // L) * span
                one = _beats_in(b.beats, E, E + span)[:-1] - E
                bp = np.append(np.concatenate([one + v0 + r * span for r in range(mb // L)]), E)
                bdb = np.append(np.concatenate([b.downbeats[ib : ib + L] - E + v0 + r * span for r in range(mb // L)]), E)
                B["loop"] = (v0, E, span)
            else:
                bp, bdb = _beats_in(b.beats, b.downbeats[ib - mb], E), b.downbeats[ib - mb : ib + 1]
            pair = _pair(ap, bp, m) or _pair(adb, bdb, m)
            ap, bp = pair
            K = len(ap) - 1
            ibi_a, ibi_b = (ap[-1] - ap[0]) / K, (bp[-1] - bp[0]) / K
            g = [ap[0] + A["offset"]]
            for j in range(K):
                g.append(g[-1] + ibi_a + (ibi_b - ibi_a) * (j + 0.5) / K)
            g = np.asarray(g)
            A["ramp_out"], A["src_end"], A["tail"] = (ap, g), float(ap[-1]), ibi_b
            B["ramp_in"], B["src_start"], B["offset"] = (bp, g), float(bp[0]), float(g[-1] - bp[-1])
            events.append({"type": "blend", "k": k, "g0": g[0], "g1": g[-1], "beat": ibi_b, "keys_ok": tr["keys_ok"]})
            tr["at"] = round(float(g[0]), 2)
        else:
            A["src_end"] = X + XFADE
            tB = tX + (a.bar_s if tr["type"] == "echo" else 0.0)
            B["src_start"], B["offset"] = E, tB - E
            events.append({"type": tr["type"], "k": k, "t": tX, "tB": tB, "beat": a.ibi})
            tr["at"] = round(float(tX), 2)
    T[-1]["src_end"] = ms["tracks"][-1]["play_to"]
    for P in T:
        P["tgt_start"] = float(P["ramp_in"][1][0]) if P["ramp_in"] else P["src_start"] + P["offset"]
        P["tgt_end"] = float(P["ramp_out"][1][-1]) + P["tail"] if P["ramp_out"] else P["src_end"] + P["offset"]
    return songs, T, events


def _render_track(x: np.ndarray, stems: dict, P: dict, gains_in=None, gains_out=None) -> np.ndarray:
    """One song on the output clock (no gain yet): untouched body + stretched blend pieces spliced in.
    Blend pieces are mixed from the stems with per-stem gain curves (gains_* map output time → stem gains)."""
    t0, off = P["tgt_start"], P["offset"]
    y = np.zeros((_n(P["tgt_end"]) - _n(t0), 2), np.float32)
    body_s = float(P["ramp_in"][0][-1]) if P["ramp_in"] else P["src_start"]
    body_e = float(P["ramp_out"][0][0]) if P["ramp_out"] else P["src_end"]
    body = _slice(x, body_s, body_e)
    i = _n(body_s + off - t0)
    y[i : i + len(body)] = body[: len(y) - i]

    def splice(piece, at, fade_a, fade_b, piece_first):
        j = _n(at - t0)
        seg = y[j : j + len(piece)]
        t = np.arange(len(seg)) / SR + at
        w = _ramp(t, fade_a, fade_b)[:, None]  # 0 → 1 across the splice
        w = 1 - w if piece_first else w
        seg[:] = seg * (1 - w) + piece[: len(seg)] * w

    def mixdown(srcs: dict, keys: list, t_start: float, gains) -> np.ndarray:
        out = None
        for name, src in srcs.items():
            piece = _stretch(src, keys)
            gn = gains(t_start + np.arange(len(piece)) / SR)[name][:, None]
            out = piece * gn if out is None else out + piece * gn
        return out

    if P["ramp_in"]:
        bp, g = P["ramp_in"]
        srcs = {k: _src(v, bp[0], bp[-1] + PAD, P["loop"], k == "vocals") for k, v in stems.items()}
        keys = [(s - bp[0], gg - g[0]) for s, gg in zip(bp, g)] + [(bp[-1] + PAD - bp[0], g[-1] + PAD - g[0])]
        splice(mixdown(srcs, keys, g[0], gains_in), g[0], g[-1] + PAD * 0.25, g[-1] + PAD * 0.75, piece_first=True)
    if P["ramp_out"]:
        ap, g = P["ramp_out"]
        tail = P["tail"]
        srcs = {k: _slice(v, ap[0] - PAD, ap[-1] + tail) for k, v in stems.items()}
        keys = ([(0.0, 0.0)] + [(s - ap[0] + PAD, gg - g[0] + PAD) for s, gg in zip(ap, g)]
                + [(ap[-1] - ap[0] + PAD + tail, g[-1] - g[0] + PAD + tail)])
        piece = mixdown(srcs, keys, g[0] - PAD, gains_out)
        splice(piece, g[0] - PAD, g[0] - PAD * 0.75, g[0] - PAD * 0.25, piece_first=False)
    return y


def _echo_tail(y: np.ndarray, t0: float, tX: float, beat: float) -> tuple[np.ndarray, float]:
    """The last beat before tX, repeated every beat: quieter and thinner each time."""
    j1 = _n(tX - t0)
    src = y[max(0, j1 - _n(beat)) : j1]
    out = np.zeros((_n(beat) * ECHO_REPEATS + len(src), 2), np.float32)
    for r in range(ECHO_REPEATS):
        hp = butter(2, min(150 * 1.7**r, SR / 2 - 1000), "high", fs=SR, output="sos")
        rep = sosfiltfilt(hp, src, axis=0).astype(np.float32) * (0.8 * ECHO_FEEDBACK**r)
        fade = np.linspace(1, 0, len(rep))[:, None] ** 0.5 if r == ECHO_REPEATS - 1 else 1.0
        j = _n(beat) * r
        out[j : j + len(rep)] += rep * fade
    return out, tX


def _gain_db(y: np.ndarray, env: np.ndarray, target: float) -> float:
    """Gain that brings the part of the song that is actually heard to the target loudness."""
    import pyloudnorm as pyln

    heard = y[env > 0.5]
    if len(heard) < SR * 3:
        return 0.0
    lufs = pyln.Meter(SR).integrated_loudness(heard)
    return float(np.clip(target - lufs, -12, 6)) if np.isfinite(lufs) else 0.0


def render(ms: dict, out_path: Path) -> Path:
    songs, T, events = timeline(ms)
    total = max(P["tgt_end"] for P in T) + 5
    mix = np.zeros((_n(total), 2), np.float32)
    for k, (song, P) in enumerate(zip(songs, T)):
        print(f"    rendering {k + 1}/{len(songs)}: {song.name[:60]}", flush=True)
        ev_in = next((e for e in events if e["type"] == "blend" and e["k"] + 1 == k), None)
        ev_out = next((e for e in events if e["type"] == "blend" and e["k"] == k), None)
        stems = {st: _read(str(stem_path(Path(song.path), st))) for st in STEMS} if ev_in or ev_out else {}
        y = _render_track(_read(song.path), stems, P,
                          _blend_gains(ev_in, True) if ev_in else None, _blend_gains(ev_out, False) if ev_out else None)
        del stems
        t = np.arange(len(y)) / SR + P["tgt_start"]
        env = np.ones(len(y), np.float32)
        tails = []
        for ev in events:
            if ev["type"] == "blend":
                continue                                      # handled by the stem gains
            if ev["k"] == k:                                  # cut / echo, outgoing
                env *= _ramp(t, ev["t"], ev["t"] + XFADE, "out")
                if ev["type"] == "echo":
                    tails.append(_echo_tail(y, P["tgt_start"], ev["t"], ev["beat"]))
            elif ev["k"] + 1 == k:                            # cut / echo, incoming
                env *= _ramp(t, ev["tB"], ev["tB"] + 0.005)
        gain = 10 ** (_gain_db(y, env, ms["target_lufs"]) / 20)
        ms["tracks"][k]["gain_db"] = round(20 * np.log10(gain), 2)
        j = _n(P["tgt_start"])
        mix[j : j + len(y)] += y * env[:, None] * gain
        for tail, at in tails:
            j = _n(at)
            mix[j : j + len(tail)] += tail[: len(mix) - j] * gain

    end = _n(max(P["tgt_end"] for P in T)) + _n(2)
    mix = mix[:end]
    # JUCE's limiter (inside pedalboard) adds -threshold dB of makeup gain and ceilings at 0 dBFS,
    # so undo the makeup afterwards and leave 1.5 dB of headroom for MP3 inter-sample overshoot.
    lim_db = -1.0
    mix = Pedalboard([Limiter(threshold_db=lim_db, release_ms=120)])(mix.T, SR).T
    mix = np.clip(mix * 10 ** ((lim_db - 1.5) / 20), -0.95, 0.95)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from pedalboard.io import AudioFile

        with AudioFile(str(out_path), "w", SR, 2, quality="V0") as f:
            f.write(mix.T)
    except Exception as e:  # no MP3 encoder: fall back to FLAC
        print(f"    mp3 write failed ({e}); writing FLAC")
        out_path = out_path.with_suffix(".flac")
        sf.write(out_path, mix, SR, subtype="PCM_16")
    return out_path


def tracklist(ms: dict) -> str:
    lines = []
    for k, tr in enumerate(ms["tracks"]):
        if k == 0:
            lines.append(f"0:00  {tr['name']}")
        else:
            x = ms["transitions"][k - 1]
            lines.append(f"{mmss(x['at'])}  {tr['name']}\n       ↳ {x['type']}: {x['reason']}")
        if tr["notes"]:
            lines.append(f"       note: {'; '.join(tr['notes'])}")
    return "\n".join(lines) + "\n"
