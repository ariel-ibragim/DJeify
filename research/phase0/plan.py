"""Plan a mix: pick each song's part, order the songs, choose each transition. Output: a MixScript dict.

Phase 0 rules (from the hand review, docs/ARCHITECTURE-v1.md 8.2):
- a song enters at its first full section (after intro/build), skipping an opening chorus that repeats later
- a song leaves after its last chorus (plus one clean section if one follows), never inside a tempo change
- transitions: "blend" (stem blend: B's beat under A's last lines, bass swap halfway, B's vocals drop on its 1),
  "cut" (switch on the 1), "echo" (echo-out, then drop). Cuts and echoes are fallbacks for when a blend can't work.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .common import CACHE, ROOT, cache_path, load_json

EDGE = {"start", "end", "intro", "outro"}
BLEND_MAX_TEMPO = 0.10   # felt-tempo gap a blend may bridge (ramped across the overlap, so each side moves ≤ this)
BLEND_TARGET_S = 10.0    # shortest overlap worth hearing: 4 bars if that's long enough, else 8
CUT_MAX_TEMPO = 0.10     # felt-tempo gap a hard cut still sounds OK at
GRID_MIN = 0.85          # beat-grid confidence needed to beat-match
TARGET_LUFS = -11.0     # hip-hop masters sit around -8…-10; leave room for the limiter

CAMELOT = {
    **{f"{k} minor": f"{n}A" for n, k in enumerate(["Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#", "C#"], 1)},
    **{f"{k} major": f"{n}B" for n, k in enumerate(["B", "F#", "C#", "Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E"], 1)},
}
ENHARMONIC = {"Db": "C#", "D#": "Eb", "Gb": "F#", "G#": "Ab", "A#": "Bb"}


def mmss(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _f_measure(ref, est, tol=0.07):
    if len(ref) == 0 or len(est) == 0:
        return 0.0
    hit_r = np.array([np.min(np.abs(est - r)) <= tol for r in ref]).mean()
    hit_e = np.array([np.min(np.abs(ref - e)) <= tol for e in est]).mean()
    return 0.0 if hit_r + hit_e == 0 else float(2 * hit_r * hit_e / (hit_r + hit_e))


def camelot(key: str) -> str | None:
    note, _, mode = key.partition(" ")
    return CAMELOT.get(f"{ENHARMONIC.get(note, note)} {mode}")


def camelot_distance(a: str | None, b: str | None) -> int:
    if not a or not b:
        return 3
    na, la, nb, lb = int(a[:-1]), a[-1], int(b[:-1]), b[-1]
    d = min((na - nb) % 12, (nb - na) % 12)
    return d + (la != lb)


def fold(r: float) -> float:
    """Fold a tempo ratio into [1/√2, √2]: 65 vs 130 BPM is the same felt tempo."""
    while r > 2**0.5:
        r /= 2
    while r < 2**-0.5:
        r *= 2
    return r


@dataclass
class Song:
    name: str
    path: str
    duration: float
    bpm: float
    key: str
    lufs: float
    genre: str
    beats: np.ndarray
    downbeats: np.ndarray
    segments: list
    grid_conf: float
    lyric: np.ndarray        # per beat: Whisper heard words
    rms_bass: np.ndarray     # per beat, dBFS
    rms_mix: np.ndarray
    mood: dict               # name → per-window probability, plus "times"
    entry: float = 0.0
    exit: float = 0.0
    notes: list = field(default_factory=list)

    def bar_at(self, t: float) -> int:
        return int(np.argmin(np.abs(self.downbeats - t)))

    def vibe(self) -> dict:
        """Feel of the part that plays (entry → exit).

        valence: happy (+) vs sad / dark (−); energy: party + aggressive vs relaxed (0…1);
        bass_db: bass stem vs the whole mix — how much the 808 / bassline dominates the beat."""
        out = {}
        if self.mood:
            i = (self.mood["times"] >= self.entry) & (self.mood["times"] < self.exit)
            m = {k: float(v[i].mean() if i.any() else v.mean()) for k, v in self.mood.items() if k != "times"}
            out["valence"] = m["happy"] - m["sad"] - 2 * (m["dark"] - 0.5)
            out["energy"] = (m["party"] + m["aggressive"] + 1 - m["relaxed"]) / 3
        j = (self.beats >= self.entry) & (self.beats < self.exit)
        p = lambda db: 10 * np.log10(np.mean(10 ** (db[j] / 10)) + 1e-12)  # noqa: E731
        out["bass_db"] = p(self.rms_bass) - p(self.rms_mix) if j.any() else 0.0
        return out

    def lyric_share(self, a: float, b: float) -> float:
        i = (self.beats >= a - 0.02) & (self.beats < b - 0.02)
        return float(self.lyric[i].mean()) if i.any() else 0.0

    @property
    def bar_s(self) -> float:
        return float(np.median(np.diff(self.downbeats)))

    @property
    def ibi(self) -> float:
        return float(np.median(np.diff(self.beats)))


def load_song(track_name: str, path: str | None = None) -> Song:
    """path overrides the profile's stored path (music folders get renamed)."""
    prof = load_json(CACHE / "profiles" / f"{track_name}.json")
    t = Path(path or prof["path"])
    npz = np.load(cache_path("features", t, ".npz"))
    a1 = load_json(cache_path("allin1", t))
    beats, downbeats = npz["beats"], np.asarray(a1["downbeats"])
    conf = 0.0
    bt_p = cache_path("beatthis", t)
    if bt_p.exists():
        bt = np.asarray(load_json(bt_p)["beats"])
        doubled = np.sort(np.concatenate([bt, (bt[:-1] + bt[1:]) / 2]))
        conf = max(_f_measure(beats, bt), _f_measure(beats, doubled), _f_measure(beats, bt[::2]))
    parents = prof.get("genre_parents") or {}
    mood_p = cache_path("mood", t, ".npz")
    mood = dict(np.load(mood_p)) if mood_p.exists() else {}
    return Song(
        name=prof["track"], path=str(t), duration=prof["duration"], bpm=prof["bpm_median_ibi"] or prof["bpm"],
        key=prof["key"], lufs=prof["lufs_mono"], genre=max(parents, key=parents.get) if parents else "?",
        beats=beats, downbeats=downbeats, segments=prof["segments"], grid_conf=round(conf, 3),
        lyric=npz["lyric_active"], rms_bass=npz["rms_bass"], rms_mix=npz["rms_mix"], mood=mood,
    )


# --------------------------------------------------------------------------- excerpt


def pick_excerpt(song: Song) -> None:
    m = [s for s in song.segments if s["label"] not in EDGE]
    if not m:
        song.entry, song.exit = song.downbeats[0], song.downbeats[-1]
        return
    # entry: first full section; skip an opening chorus block if the chorus comes back later
    i = 0
    if m[0]["label"] == "chorus":
        j = 0
        while j < len(m) and m[j]["label"] == "chorus":
            j += 1
        if j < len(m) and any(s["label"] == "chorus" for s in m[j:]):
            i = j
            song.notes.append("skipped the opening chorus (it repeats later)")
    entry = m[i]["start"]

    # exit: end of the last clean chorus, plus one clean section right after it; no chorus → last clean section
    clean = lambda s: "tempo_change" not in s.get("flags", [])  # noqa: E731
    ch = [k for k, s in enumerate(m) if s["label"] == "chorus" and clean(s) and s["start"] >= entry]
    if ch:
        k = ch[-1]
        exit_ = m[k]["end"]
        if k + 1 < len(m) and not m[k + 1].get("flags") and m[k + 1]["bars"] <= 16 and abs(m[k + 1]["start"] - exit_) < 0.5:
            exit_ = m[k + 1]["end"]
    else:
        last = [s for s in m if not s.get("flags") and s["start"] >= entry] or m
        exit_ = last[-1]["end"]
    if any("tempo_change" in s.get("flags", []) for s in m if s["start"] >= exit_ - 0.5):
        song.notes.append("stops before the tempo change")
    song.entry = float(song.downbeats[song.bar_at(entry)])
    song.exit = float(song.downbeats[song.bar_at(exit_)])


# --------------------------------------------------------------------------- transitions


def beat_ratio(a: Song, b: Song) -> float:
    """B beats per A beat for beat-matching: 1, or 2 / 0.5 when one song is in half time (75 vs 140)."""
    r = b.bpm / a.bpm
    return 2.0 if r > 2**0.5 else 0.5 if r < 2**-0.5 else 1.0


def choose_transition(a: Song, b: Song) -> dict:
    m = beat_ratio(a, b)
    felt = b.bpm / (a.bpm * m)
    ia, ib = a.bar_at(a.exit), b.bar_at(b.entry)
    n = 4 if 4 * a.bar_s >= BLEND_TARGET_S else 8          # A bars in the overlap
    nb = max(1, int(round(n * m)))                         # B bars in the overlap
    a_room = ia - a.bar_at(a.entry)                        # A's bars before its exit
    keys_ok = camelot_distance(camelot(a.key), camelot(b.key)) <= 2

    why = []
    if abs(felt - 1) > BLEND_MAX_TEMPO:
        why.append(f"tempo {a.bpm:.0f}→{b.bpm:.0f} too far to beat-match")
    if min(a.grid_conf, b.grid_conf) < GRID_MIN:
        why.append("beat grid not trusted")
    if a_room < n or ib + 4 >= len(b.downbeats):
        why.append("song part too short to overlap")
    if not why:
        loop = 0
        if ib < nb:  # B has no intro long enough: loop its first bars (beat only) under A instead
            loop = next(L for L in (4, 2, 1) if L <= nb and nb % L == 0)
        half = " (half-time match)" if m != 1 else ""
        extra = f"; B's first {loop} bar{'s' * (loop > 1)} looped as its intro" if loop else ""
        extra += "" if keys_ok else "; keys clash, so B's melody waits for the drop"
        return {"type": "blend", "bars": n, "b_bars": nb, "ratio": m, "loop": loop, "keys_ok": keys_ok,
                "reason": f"{n}-bar stem blend, {a.bpm:.0f}→{b.bpm:.0f} BPM{half}: B's beat under A's last lines, "
                          f"bass swap halfway, B's vocals on the drop{extra}"}
    if abs(fold(a.bpm / b.bpm) - 1) <= CUT_MAX_TEMPO:
        return {"type": "cut", "bars": 0, "reason": "cut on the 1 (" + "; ".join(why) + ")"}
    return {"type": "echo", "bars": 1, "reason": "echo-out then drop (" + "; ".join(why) + ")"}


def vibe_cost(a: Song, b: Song) -> float:
    """How different the two songs feel: mood (valence, energy) and beat weight (bass dominance)."""
    va, vb = a.vibe(), b.vibe()
    mood = np.hypot(va["valence"] - vb["valence"], va["energy"] - vb["energy"]) if "energy" in va and "energy" in vb else 0.3
    bass = lambda v: max(v["bass_db"], -12.0)  # noqa: E731  (Demucs sometimes leaves the bass stem nearly empty)
    return 3 * mood + abs(bass(va) - bass(vb)) / 4


def pair_cost(a: Song, b: Song) -> float:
    tempo = 0.5 * abs(np.log(fold(a.bpm / b.bpm))) / np.log(1 + BLEND_MAX_TEMPO)  # blends absorb most of a gap
    kd = camelot_distance(camelot(a.key), camelot(b.key))
    key = 0.0 if kd == 0 else 0.3 if kd == 1 else 0.5 * kd
    genre = 0.0 if a.genre == b.genre else 3.0
    kind = {"blend": 0.0, "cut": 1.5, "echo": 2.0}[choose_transition(a, b)["type"]]
    return tempo + key + genre + kind + 2 * vibe_cost(a, b)  # vibe/beat-feel match weighs most (owner's rule)


def best_order(songs: list[Song]) -> list[int]:
    """Exact shortest Hamiltonian path (Held–Karp); fine up to ~15 songs. The big-library planner comes later."""
    n = len(songs)
    if n <= 2:
        return list(range(n))
    c = [[pair_cost(songs[i], songs[j]) if i != j else 0 for j in range(n)] for i in range(n)]
    INF = float("inf")
    dp = [[INF] * n for _ in range(1 << n)]
    par = [[-1] * n for _ in range(1 << n)]
    for i in range(n):
        dp[1 << i][i] = 0
    for mask in range(1 << n):
        for j in range(n):
            if dp[mask][j] == INF:
                continue
            for k in range(n):
                if mask & (1 << k):
                    continue
                nm = mask | (1 << k)
                v = dp[mask][j] + c[j][k]
                if v < dp[nm][k]:
                    dp[nm][k], par[nm][k] = v, j
    full = (1 << n) - 1
    j = min(range(n), key=lambda x: dp[full][x])
    order, mask = [], full
    while j != -1:
        order.append(j)
        j, mask = par[mask][j], mask & ~(1 << j)
    return order[::-1]


# --------------------------------------------------------------------------- MixScript


def plan(tracks: list[Path]) -> dict:
    songs = [load_song(t.stem, str(t)) for t in tracks]
    for s in songs:
        pick_excerpt(s)
    order = best_order(songs)
    songs = [songs[i] for i in order]
    tracks, transitions = [], []
    for k, s in enumerate(songs):
        play_from = next((x["start"] for x in s.segments if x["label"] != "start"), 0.0) if k == 0 else None
        play_to = next((x["start"] for x in s.segments if x["label"] == "end"), s.duration) if k == len(songs) - 1 else None
        tracks.append({
            "name": s.name, "path": s.path, "bpm": round(s.bpm, 1), "key": s.key, "camelot": camelot(s.key),
            "genre": s.genre, "grid_conf": s.grid_conf, "lufs": s.lufs,
            "gain_db": None,  # measured at render time on the part that is heard
            "entry": round(s.entry, 3), "exit": round(s.exit, 3),
            "play_from": play_from, "play_to": play_to, "notes": s.notes,
        })
        if k:
            transitions.append({"from": k - 1, "to": k, **choose_transition(songs[k - 1], s)})
    return {"version": 0, "target_lufs": TARGET_LUFS, "tracks": tracks, "transitions": transitions}


# --------------------------------------------------------------------------- compare with hand-picked best parts


def best_parts() -> dict[str, tuple[int, int]]:
    out, cur = {}, None
    lines = (ROOT / "labels" / "review.md").read_text().splitlines()
    for i, line in enumerate(lines):
        if line.startswith("## "):
            cur = line[3:].strip()
        elif cur and line.startswith("Best part"):
            for nxt in lines[i + 1 : i + 4]:
                m = re.search(r"(\d+):(\d+)\s*[–-]\s*(\d+):(\d+)", nxt)
                if m:
                    out[cur] = (int(m[1]) * 60 + int(m[2]), int(m[3]) * 60 + int(m[4]))
                    break
    return out
