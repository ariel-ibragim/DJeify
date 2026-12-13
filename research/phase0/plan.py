"""Plan a mix: pick each song's part, order the songs, choose each transition. Output: a MixScript dict.

Phase 0 rules (from the hand review, docs/ARCHITECTURE-v1.md 8.2):
- a song enters at its first full section (after intro/build), skipping an opening chorus that repeats later
- a song leaves after its last chorus (plus what follows, up to 16 bars), never inside a tempo change, and
  never in the middle of a lyric line (Whisper word timestamps)
- transitions: "phrase" (B's intro under A's last chorus, B's first section on A's chorus end), with "brake"
  (vinyl break) and "cut" (switch on the 1) as last-resort bridges. Songs that fit nowhere are left out.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .common import CACHE, ROOT, cache_path, load_json

EDGE = {"start", "end", "intro", "outro"}
PHRASE_MAX_TEMPO = 0.06  # B's intro is nudged to A's tempo; B's body then plays at its own tempo
PHRASE_MAX_S = 22.0      # longest overlap (8 bars if they fit, else 4)
INTRO_MAX_VOCALS = 0.2   # B's intro plays under A's chorus: two singers at once clash (owner, v3 review #1, #8)
INTRO_MAX_VOX_DB = -9.0  # vocal stem vs mix in B's intro: above this someone sings / talks (v3: bad seams -2…-8 dB)
INTRO_MIN_DB = -9.0      # B's intro must carry a beat: level vs B's excerpt
VIBE_MAX = 3.0           # smooth mode: vibe_cost above this is a mismatch (owner: INDUSTRY BABY → MADARA = 3.2)
LIFT_MAX = 0.5           # smooth mode: mood lift at the seam (dark/relaxed → happy/energetic) above this jars
EXIT_MAX_EXTRA = 16      # bars A may keep playing after its last chorus
SKIP_COST = 10.0         # leaving a song out of the mix costs this much (vs. a bad transition)
CUT_MAX_TEMPO = 0.10     # felt-tempo gap a hard cut still sounds OK at
GRID_MIN = 0.75          # beat-grid confidence needed to beat-match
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
    rms_drums: np.ndarray
    rms_vocals: np.ndarray
    mood: dict               # name → per-window probability, plus "times"
    words: np.ndarray        # Whisper words: (start, end) rows
    entry: float = 0.0
    exit: float = 0.0
    notes: list = field(default_factory=list)

    def bar_at(self, t: float) -> int:
        return int(np.argmin(np.abs(self.downbeats - t)))

    def vibe(self, t0: float | None = None, t1: float | None = None) -> dict:
        """Feel of a stretch of the song (default: the part that plays, entry → exit).

        valence: happy (+) vs sad / dark (−); energy: party + aggressive vs relaxed (0…1);
        bass_db: bass stem vs the whole mix — how much the 808 / bassline dominates the beat."""
        t0, t1 = (self.entry if t0 is None else t0), (self.exit if t1 is None else t1)
        out = {}
        if self.mood:
            i = (self.mood["times"] >= t0) & (self.mood["times"] < t1)
            m = {k: float(v[i].mean() if i.any() else v.mean()) for k, v in self.mood.items() if k != "times"}
            out["valence"] = m["happy"] - m["sad"] - 2 * (m["dark"] - 0.5)
            out["energy"] = (m["party"] + m["aggressive"] + 1 - m["relaxed"]) / 3
        j = (self.beats >= t0) & (self.beats < t1)
        p = lambda db: 10 * np.log10(np.mean(10 ** (db[j] / 10)) + 1e-12)  # noqa: E731
        out["bass_db"] = p(self.rms_bass) - p(self.rms_mix) if j.any() else 0.0
        return out

    def rms_db(self, a: float, b: float, key: str) -> float:
        """Average level (dB, power mean) of a per-beat feature between two times."""
        i = (self.beats >= a - 0.02) & (self.beats < b - 0.02)
        x = getattr(self, key)[i]
        return float(10 * np.log10(np.mean(10 ** (x / 10)) + 1e-12)) if i.any() else -120.0

    def lyric_share(self, a: float, b: float) -> float:
        i = (self.beats >= a - 0.02) & (self.beats < b - 0.02)
        return float(self.lyric[i].mean()) if i.any() else 0.0

    def sung(self, a: float, b: float) -> float:
        """Seconds of Whisper words inside [a, b]."""
        if not len(self.words):
            return 0.0
        return float(np.clip(np.minimum(self.words[:, 1], b) - np.maximum(self.words[:, 0], a), 0, None).sum())

    def cut_words(self, t: float) -> float:
        """How much singing a stop at t chops off: words still going (or starting) after A's last half beat rings out.
        0 = t sits between lines."""
        return self.sung(t + self.ibi * 0.5, t + self.ibi * 1.5)

    def pickup(self, t: float) -> float:
        """Seconds of B's line that start before its entry downbeat t ("His palms…" starts 0.6 s before the 1)."""
        w = self.words
        if not len(w):
            return 0.0
        i = int(np.searchsorted(w[:, 0], t - 0.05))                   # first word on/after the 1
        if i >= len(w) or w[i, 0] > t + self.ibi:                     # the line doesn't run through the 1
            return 0.0
        j = i
        while j > 0 and w[j - 1, 0] >= t - self.ibi and w[j, 0] - w[j - 1, 1] < 0.35:
            j -= 1
        return float(max(0.0, t - w[j, 0] + 0.05)) if j < i else 0.0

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
    # the song stops inside its last bar (FE!N's final chant): add the downbeat that bar would end on, so A can
    # finish the line and B can land on the next 1
    bar = float(np.median(np.diff(downbeats)))
    music_end = next((x["start"] for x in prof["segments"] if x["label"] == "end"), prof["duration"])
    if downbeats[-1] < music_end < downbeats[-1] + 1.25 * bar:
        downbeats = np.append(downbeats, downbeats[-1] + bar)
    conf = 0.0
    bt_p = cache_path("beatthis", t)
    if bt_p.exists():
        bt = np.asarray(load_json(bt_p)["beats"])
        doubled = np.sort(np.concatenate([bt, (bt[:-1] + bt[1:]) / 2]))
        conf = max(_f_measure(beats, bt), _f_measure(beats, doubled), _f_measure(beats, bt[::2]))
    parents = prof.get("genre_parents") or {}
    mood_p = cache_path("mood", t, ".npz")
    mood = dict(np.load(mood_p)) if mood_p.exists() else {}
    lyr_p = cache_path("lyrics", t)
    words = [(w[0], w[1]) for seg in load_json(lyr_p)["segments"] for w in seg["words"]] if lyr_p.exists() else []
    words = np.array(sorted(words), dtype=float).reshape(-1, 2)
    return Song(
        name=prof["track"], path=str(t), duration=prof["duration"], bpm=prof["bpm_median_ibi"] or prof["bpm"],
        key=prof["key"], lufs=prof["lufs_mono"], genre=max(parents, key=parents.get) if parents else "?",
        beats=beats, downbeats=downbeats, segments=prof["segments"], grid_conf=round(conf, 3),
        lyric=npz["lyric_active"], rms_bass=npz["rms_bass"], rms_mix=npz["rms_mix"], rms_drums=npz["rms_drums"],
        rms_vocals=npz["rms_vocals"], mood=mood, words=words,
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

    song.entry = float(song.downbeats[song.bar_at(entry)])
    song.exit = pick_exit(song, m)


def pick_exit(song: Song, m: list) -> float:
    """Where A stops: the end of its last sung chorus, or the end of a section that follows it (up to 16 bars),
    moved by up to 2 bars so A's last line is finished (owner, v3 review: "finish the bars before being cut").

    A chorus with no lyrics is an outro chant, not a chorus ("too much outro time", v3 review #1)."""
    clean = lambda s: "tempo_change" not in s.get("flags", [])  # noqa: E731
    sung = lambda s: song.lyric_share(s["start"], s["end"]) >= 0.3  # noqa: E731
    ch = [k for k, s in enumerate(m) if s["label"] == "chorus" and clean(s) and sung(s) and s["start"] >= song.entry]
    if ch:
        k = ch[-1]
    else:
        k = max([j for j, s in enumerate(m) if clean(s) and s["start"] >= song.entry] or [len(m) - 1])
    targets, ends = [m[k]["end"]], m[k]["end"]
    extra = EXIT_MAX_EXTRA * (2 if ends - song.entry < 75 else 1)  # a short song may run on (SICKO MODE: 37 s)
    for s in m[k + 1:]:                                              # sections that follow, while they stay in tempo
        if not clean(s) or abs(s["start"] - ends) > 0.5 or song.bar_at(s["end"]) - song.bar_at(m[k]["end"]) > extra:
            break
        ends = s["end"]
        targets.append(ends)
    if any(not clean(s) for s in m if s["start"] >= ends - 0.5):
        song.notes.append("stops before the tempo change")
    lo = song.bar_at(m[k]["start"]) + 4
    hi = min(song.bar_at(ends) + 2, len(song.downbeats) - 1)
    tb = np.array([song.bar_at(t) for t in targets])
    pref = min(1, len(targets) - 1)                                  # chorus + the section after it (hand review)
    best = None
    for i in range(lo, hi + 1):
        t = float(song.downbeats[i])
        n = int(np.argmin(np.abs(tb - i)))
        cost = 10 * song.cut_words(t) + 0.25 * min(abs(i - tb[n]), 4) + (0.0 if n == pref else 0.1) \
            + (1.5 if t - song.entry < 60 else 0.0)                 # owner: "why was it so short" (SICKO MODE)
        if best is None or cost < best[0]:
            best = (cost, t)
    if best is None:
        return float(song.downbeats[song.bar_at(m[k]["end"])])
    if song.cut_words(best[1]) > 0.3:
        song.notes.append("no clean line end near the exit")
    return best[1]


# --------------------------------------------------------------------------- transitions
#
# Main move = phrase mix (docs/dj-techniques-bpm-supreme.md, techniques 5–7): B's intro plays under the end of A's
# last chorus, beat-locked, so B's first verse/chorus lands exactly when A's chorus ends. A is never stretched or
# split into stems; only B's intro is nudged to A's tempo. A pair gets a phrase mix only when it really fits;
# otherwise the planner looks for another neighbour, and "brake" / "cut" are the last-resort bridges.


def beat_ratio(a: Song, b: Song) -> float:
    """B beats per A beat for beat-matching: 1, or 2 / 0.5 when one song is in half time (75 vs 140)."""
    r = b.bpm / a.bpm
    return 2.0 if r > 2**0.5 else 0.5 if r < 2**-0.5 else 1.0


def _music_start_bar(s: Song) -> int:
    start = next((x["start"] for x in s.segments if x["label"] != "start"), 0.0)
    return int(np.searchsorted(s.downbeats, start - 0.05))


def intro_options(b: Song, nb: int) -> list[dict]:
    """Ways to give B an nb-bar intro to play under A (docs/dj-techniques-bpm-supreme.md, techniques 5–7):
    its real intro right before the entry, or a hot cue on a clean stretch of beat (in its intro, its outro or a
    break inside the song), played once or looped (an L-bar loop played nb/L times).

    Clean = carries a beat (not a quiet fade-in), no singing and no talk / crowd noise: two voices at once clash
    (owner, v3 review #1, #8), and music-video skits leak speech into the vocal stem (#4).
    blocks = [(first bar index, bars), ...] played in order, then B continues from its entry."""
    ib, io, db = b.bar_at(b.entry), b.bar_at(b.exit), b.downbeats
    m0 = _music_start_bar(b)
    end = next((x["start"] for x in b.segments if x["label"] == "end" and x["start"] > b.exit), b.duration)
    last = int(np.searchsorted(db, end + 0.1)) - 1
    voc = lambda i, n: b.lyric_share(db[i], db[i + n])  # noqa: E731
    lvl = b.rms_db(b.entry, b.exit, "rms_mix")

    def clean(i: int, n: int) -> bool:
        if i < 0 or i + n >= len(db) or voc(i, n) > INTRO_MAX_VOCALS:
            return False
        mix = b.rms_db(db[i], db[i + n], "rms_mix")
        return mix > lvl + INTRO_MIN_DB and b.rms_db(db[i], db[i + n], "rms_vocals") - mix < INTRO_MAX_VOX_DB

    opts = []
    if ib - m0 >= nb and clean(ib - nb, nb):
        opts.append({"intro": "intro", "blocks": [(ib - nb, nb)], "base": 0.0})
    for L in (nb, nb // 2, nb // 4):
        if L < 1 or nb % L:
            continue
        reps = nb // L
        extra = 0.0 if reps == 1 else 0.2 if reps == 2 else 0.4
        for name, rng, base in (("intro-cue", range(m0, ib - L + 1), 0.3), ("outro", range(io, last - L + 1), 0.5),
                                ("break", range(ib, io - L + 1), 0.6)):
            cand = [i for i in rng if clean(i, L)]
            if cand:
                i = min(cand, key=lambda i: (round(voc(i, L), 1), abs(i - ib)))
                opts.append({"intro": name, "loop": reps, "blocks": [(i, L)] * reps, "base": base + extra})
    for o in opts:
        o["vocals"] = float(np.mean([voc(i, n) for i, n in o["blocks"]]))
    return opts


def choose_transition(a: Song, b: Song) -> dict:
    m = beat_ratio(a, b)
    gap = abs(b.bpm / (a.bpm * m) - 1)
    ia = a.bar_at(a.exit)
    kd = camelot_distance(camelot(a.key), camelot(b.key))
    why = []
    if gap > PHRASE_MAX_TEMPO:
        why.append(f"tempo {a.bpm:.0f}→{b.bpm:.0f} too far apart")
    if min(a.grid_conf, b.grid_conf) < GRID_MIN:
        why.append("beat grid not trusted")
    best = None
    if not why:
        for n in (8, 4):
            nb = int(round(n * m))
            if n * a.bar_s > PHRASE_MAX_S or ia - n < a.bar_at(a.entry) or nb < 1 or n * m != nb:
                continue
            for o in intro_options(b, nb):
                if o["vocals"] > INTRO_MAX_VOCALS:
                    continue
                c = o["base"] + 3 * o["vocals"] + (0.0 if n == 8 else 0.2)
                if best is None or c < best[0]:
                    best = (c, n, nb, o)
        if best is None:
            why.append("B has no vocal-free intro/outro to play under A")
    if best:
        _, n, nb, o = best
        half = " (half-time match)" if m != 1 else ""
        src = {"intro": "B's intro", "intro-cue": "a clean part of B's intro", "outro": "B's outro as its intro",
               "break": "a beat break from inside B"}[o["intro"]]
        if o.get("loop", 1) > 1:
            src += f" ({o['blocks'][0][1]}-bar loop ×{o['loop']})"
        return {"type": "phrase", "bars": n, "b_bars": nb, "ratio": m, "intro": o["intro"], "blocks": o["blocks"],
                "pickup": round(b.pickup(b.entry), 3),
                "fit": round(best[0] + gap / PHRASE_MAX_TEMPO + (0, 0.3, 1.0, 2.5)[min(kd, 3)], 2),
                "reason": f"{n}-bar phrase mix, {a.bpm:.0f}→{b.bpm:.0f} BPM{half}, keys {camelot(a.key)}→{camelot(b.key)}: "
                          f"{src} under A's last chorus, B's first section starts as A's chorus ends"}
    if abs(fold(a.bpm / b.bpm) - 1) <= CUT_MAX_TEMPO and min(a.grid_conf, b.grid_conf) >= GRID_MIN:
        return {"type": "cut", "bars": 0, "fit": 4.5, "reason": "cut on the 1 (" + "; ".join(why) + ")"}
    return {"type": "brake", "bars": 0, "fit": 4.0, "reason": "vinyl break, then drop B (" + "; ".join(why) + ")"}


def vibe_cost(a: Song, b: Song) -> float:
    """How different the two songs feel: mood (valence, energy) and beat weight (bass dominance)."""
    va, vb = a.vibe(), b.vibe()
    mood = np.hypot(va["valence"] - vb["valence"], va["energy"] - vb["energy"]) if "energy" in va and "energy" in vb else 0.3
    bass = lambda v: max(v["bass_db"], -12.0)  # noqa: E731  (Demucs sometimes leaves the bass stem nearly empty)
    return 3 * mood + abs(bass(va) - bass(vb)) / 4


def seam_lift(a: Song, b: Song, bars: int = 12) -> float:
    """How much the mood lifts across the seam: A's last bars vs B's first bars, counting only rises in valence
    (dark → happy) and energy (relaxed → hype). v3 review: the seams the owner rated worst were such lifts
    (rockstar → Like That 0, FE!N → Sprinter 2); drops into something darker or harder were rated 4."""
    va = a.vibe(float(a.downbeats[max(0, a.bar_at(a.exit) - bars)]), a.exit)
    vb = b.vibe(b.entry, float(b.downbeats[min(len(b.downbeats) - 1, b.bar_at(b.entry) + bars)]))
    if "energy" not in va or "energy" not in vb:
        return 0.0
    return max(0.0, vb["valence"] - va["valence"]) + max(0.0, vb["energy"] - va["energy"])


def pair_cost(a: Song, b: Song, smooth: bool = False) -> float:
    tr = choose_transition(a, b)
    vibe, lift = vibe_cost(a, b), seam_lift(a, b)
    if smooth and (tr["type"] != "phrase" or vibe > VIBE_MAX or lift > LIFT_MAX):
        return np.inf  # smooth mode: real blends between songs whose vibe fits
    genre = 0.0 if a.genre == b.genre else 3.0
    return tr["fit"] + genre + 2 * vibe + 3 * lift  # vibe/beat-feel match weighs most


def best_order(songs: list[Song], beam: int = 4000, smooth: bool = False) -> list[int]:
    """Prize-collecting path by beam search: an order of a subset of the songs that minimises transition cost,
    where leaving a song out costs SKIP_COST (so a song is dropped only when it fits nowhere).
    smooth: only real blends (phrase mixes) are allowed, so the mix is the longest chain of songs that blend."""
    n = len(songs)
    if n <= 1:
        return list(range(n))
    c = np.array([[pair_cost(songs[i], songs[j], smooth) if i != j else np.inf for j in range(n)] for i in range(n)])
    states = {(1 << i, i): (0.0, (i,)) for i in range(n)}
    best = min(((v[0] + SKIP_COST * (n - 1), v[1]) for v in states.values()))
    for _ in range(n - 1):
        nxt = {}
        for (mask, last), (cost, path) in states.items():
            for k in range(n):
                if mask >> k & 1:
                    continue
                key, v = (mask | 1 << k, k), cost + c[last, k]
                if not np.isfinite(v):
                    continue
                if key not in nxt or v < nxt[key][0]:
                    nxt[key] = (v, path + (k,))
        if not nxt:
            break
        states = dict(sorted(nxt.items(), key=lambda kv: kv[1][0])[:beam])
        for (mask, _), (cost, path) in states.items():
            total = cost + SKIP_COST * (n - len(path))
            if total < best[0]:
                best = (total, path)
    return list(best[1])


# --------------------------------------------------------------------------- MixScript


def plan(tracks: list[Path], smooth: bool = False) -> dict:
    songs = [load_song(t.stem, str(t)) for t in tracks]
    for s in songs:
        pick_excerpt(s)
    order = best_order(songs, smooth=smooth)
    skipped = [s.name for i, s in enumerate(songs) if i not in order]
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
    return {"version": 0, "target_lufs": TARGET_LUFS, "tracks": tracks, "transitions": transitions, "skipped": skipped}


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
