"""Render a MixScript to one audio file.

- Song A is always copied untouched (no stretching, no stems), so its last lines keep full quality.
- Phrase mix: B's intro (or its outro / a loop of its intro, per the plan) is stretched onto A's last bars with
  Rubber Band (pedalboard) and comes in under A's chorus one fader step per bar (20% → 80%, owner's "20 + 4×15"),
  bass filtered out; the bass swaps on the last bar, and B's body starts untouched, on its own tempo, the moment
  A's chorus ends — with B's pickup words ("His palms…") kept whole.
- Brake: A slows to a stop like a turntable (pitch drops), then B drops.
- Cut: A stops on the 1 and B starts on the 1.
"""

from pathlib import Path

import numpy as np
import soundfile as sf
from pedalboard import Limiter, Pedalboard
from scipy.signal import butter, sosfiltfilt

from .common import SR
from .plan import load_song, mmss

XFADE = 0.012     # s, click guard at cuts and joins
FADER = (0.2, 0.8)  # B's level on the first and last bar under A (linear gain); full once A's chorus ends
BASS_HZ = 150
BRAKE_BEATS = 2   # how long the vinyl break takes

_LOW = butter(4, BASS_HZ, "low", fs=SR, output="sos")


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


def timeline(ms: dict) -> tuple[list, list, list]:
    """Where every song sits on the output clock. Returns (songs, per-track placement, events)."""
    songs = [load_song(t["name"], t["path"]) for t in ms["tracks"]]
    T = [{"pre": None} for _ in songs]
    first = ms["tracks"][0]
    T[0]["src_start"], T[0]["offset"] = first["play_from"], -first["play_from"]
    events = []
    for k, tr in enumerate(ms["transitions"]):
        a, b, A, B = songs[k], songs[k + 1], T[k], T[k + 1]
        X, E = ms["tracks"][k]["exit"], ms["tracks"][k + 1]["entry"]
        tX = X + A["offset"]
        if tr["type"] == "phrase":
            n, m, ia = tr["bars"], tr["ratio"], a.bar_at(X)
            ga = a.downbeats[ia - n : ia + 1] + A["offset"]          # A's last n bars on the output clock
            v, blocks, t0 = [], [], 0.0                              # B's virtual intro: its blocks back to back
            for i, nb in tr["blocks"]:
                d = b.downbeats[i : i + nb + 1]
                v += list(d[:-1] - d[0] + t0)
                blocks.append((float(d[0]), float(d[-1])))
                t0 += d[-1] - d[0]
            v = np.append(v, t0)
            if m == 2:
                v = v[::2]
            elif m == 0.5:
                ga = ga[::2]
            keys = [(float(s), float(g - ga[0])) for s, g in zip(v, ga)] + [(t0 + XFADE * 4, ga[-1] - ga[0] + XFADE * 4)]
            pu = tr.get("pickup", 0.0)                               # B's line starts this long before its 1
            B["pre"] = {"blocks": blocks, "keys": keys, "g0": float(ga[0]), "join": float(ga[-1] - pu)}
            B["src_start"], B["offset"] = E - pu, float(ga[-1] - E)
            A["src_end"] = X + a.ibi / 2                              # let A's last syllable ring half a beat
            bars = a.downbeats[ia - n : ia + 1] + A["offset"]
            events.append({"type": "phrase", "k": k, "g0": float(ga[0]), "g1": float(ga[-1]), "bars": bars.tolist(),
                           "swap": float(bars[-2]), "beat": a.ibi})
            tr["at"] = round(float(ga[0]), 2)
        else:
            A["src_end"] = X + XFADE
            tB = tX + (BRAKE_BEATS * a.ibi if tr["type"] == "brake" else 0.0)
            B["src_start"], B["offset"] = E, tB - E
            events.append({"type": tr["type"], "k": k, "t": tX, "tB": tB, "src": X})
            tr["at"] = round(float(tX), 2)
    T[-1]["src_end"] = ms["tracks"][-1]["play_to"]
    for P in T:
        P["tgt_start"] = P["pre"]["g0"] if P["pre"] else P["src_start"] + P["offset"]
        P["tgt_end"] = P["src_end"] + P["offset"]
    return songs, T, events


def _render_track(x: np.ndarray, P: dict) -> np.ndarray:
    """One song on the output clock (no gain yet): B's stretched pre-intro (if any), then the untouched body."""
    t0, off = P["tgt_start"], P["offset"]
    y = np.zeros((_n(P["tgt_end"]) - _n(t0), 2), np.float32)
    body = _slice(x, P["src_start"], P["src_end"])
    i = _n(P["src_start"] + off - t0)
    y[i : i + len(body)] = body[: len(y) - i]
    if P["pre"]:
        pre = P["pre"]
        src = np.concatenate([_slice(x, a, b) for a, b in pre["blocks"]] + [_slice(x, P["src_start"], P["src_start"] + XFADE * 4)])
        piece = _stretch(src, pre["keys"])
        j = _n(pre["join"] - t0)                                     # the body (from B's pickup) takes over at join
        piece = piece[: j + _n(XFADE * 4)]
        w = np.ones(len(piece), np.float32)
        k0 = max(0, len(piece) - _n(XFADE * 4))
        w[k0:] = np.linspace(1, 0, len(piece) - k0)
        y[: len(piece)] = piece * w[:, None] + y[: len(piece)] * (1 - w[:, None])
    return y


def _fader(t: np.ndarray, bars: list[float], beat: float) -> np.ndarray:
    """B's level under A: a step up on each of A's downbeats from FADER[0] to FADER[1], then 1 when A's chorus
    ends. Each step glides over an eighth of a beat so it doesn't click."""
    n = len(bars) - 1
    lv = np.linspace(*FADER, n) if n > 1 else np.array([FADER[1]])
    g = np.zeros_like(t, dtype=np.float32)
    prev = 0.0
    for b0, level in zip(bars[:-1], list(lv)):
        g += (level - prev) * _ramp(t, b0, b0 + beat / 8)
        prev = level
    return g + (1 - prev) * _ramp(t, bars[-1] - beat / 8, bars[-1])


def _brake(x: np.ndarray, src_t: float, dur: float) -> np.ndarray:
    """Turntable stop: playback speed falls linearly from 1 to 0 over dur seconds (pitch drops with it)."""
    tau = np.arange(_n(dur)) / SR
    pos = src_t + tau - tau**2 / (2 * dur)                           # ∫ speed
    idx = pos * SR
    out = np.stack([np.interp(idx, np.arange(len(x)), x[:, c]) for c in range(2)], 1).astype(np.float32)
    return out * np.linspace(1, 0.3, len(out))[:, None]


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
        x = _read(song.path)
        y = _render_track(x, P)
        t = np.arange(len(y)) / SR + P["tgt_start"]
        env, low = np.ones(len(y), np.float32), np.ones(len(y), np.float32)
        extras = []
        for ev in events:
            out, inc = ev["k"] == k, ev["k"] + 1 == k
            if ev["type"] == "phrase" and out:                       # A: full until its chorus ends; bass out on the last bar
                env *= _ramp(t, ev["g1"], ev["g1"] + ev["beat"] / 2, "out")
                low *= 1 - _ramp(t, ev["swap"] - ev["beat"] / 4, ev["swap"] + ev["beat"] / 4)
            elif ev["type"] == "phrase" and inc:                     # B: one fader step per bar, bass on the last bar
                env *= _fader(t, ev["bars"], ev["beat"])
                low *= _ramp(t, ev["swap"] - ev["beat"] / 4, ev["swap"] + ev["beat"] / 4)
            elif out:                                                # cut / brake: A stops on the 1
                env *= _ramp(t, ev["t"], ev["t"] + XFADE, "out")
                if ev["type"] == "brake":
                    extras.append((_brake(x, ev["src"], ev["tB"] - ev["t"]), ev["t"]))
            elif inc:
                env *= _ramp(t, ev["tB"], ev["tB"] + 0.005)
        if (low < 1).any():
            y = y - (1 - low)[:, None] * sosfiltfilt(_LOW, y, axis=0).astype(np.float32)
        gain = 10 ** (_gain_db(y, env, ms["target_lufs"]) / 20)
        ms["tracks"][k]["gain_db"] = round(20 * np.log10(gain), 2)
        j = _n(P["tgt_start"])
        mix[j : j + len(y)] += y * env[:, None] * gain
        for piece, at in extras:
            j = _n(at)
            mix[j : j + len(piece)] += piece[: len(mix) - j] * gain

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
    if ms.get("skipped"):
        lines.append("\nLeft out (no song they fit next to): " + "; ".join(ms["skipped"]))
    return "\n".join(lines) + "\n"
