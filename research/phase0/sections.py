"""Refine allin1's raw sections into DJ-usable sections.

allin1 listens to the audio only and was trained on pop/rock. Checked against a hand-labeled review of 10
hip-hop tracks, its typical mistakes are:

1. tiny or zero-length fragments at the edges
2. boundaries one bar off the 4/8-bar phrase grid (9+7 instead of 8+8)
3. short beatless, vocal-less openings swallowed into the first verse
4. chorus vs. verse confusions that the lyrics can settle (a chorus repeats its words, a verse doesn't)
5. intros/outros cut into pieces that sound the same

`refine()` fixes those in that order and then measures each section. Labels stay descriptive: whether to play
or skip a section is the mixer's call, not this module's.
"""

import re

import numpy as np

from .common import STEMS

EDGE_LABELS = {"start", "end", "intro", "outro"}

# Tuned on the 10-track hip-hop review (research/labels/review.md).
MIN_BARS = 1.5           # shorter sections are merged into their neighbor
EMPTY_DRUMS_DB = -20     # drums this far under the song body = no beat
LYRICS_ON_WPB = 1.5      # words per bar to count as "someone is rapping/singing"
REPEAT_SIM = 0.5         # lyric-bigram overlap that marks two sections as the same words
UNIQUE_SIM = 0.15        # under this, a section's words appear nowhere else
THIN_BEAT_DB = -12       # section drums this far under the body → flag thin_beat
TEMPO_CHANGE = 0.10      # local tempo off the song tempo by >10% → flag tempo_change


# --------------------------------------------------------------------------- helpers


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    return {(a, b) for a, b in zip(tokens, tokens[1:])}


def _overlap(a: set, b: set) -> float:
    return len(a & b) / max(1, min(len(a), len(b))) if a and b else 0.0


class _Ctx:
    """Per-track arrays shared by the refinement steps."""

    def __init__(self, beats, downbeats, npz, words, duration):
        self.beats = beats
        self.db = downbeats
        self.npz = npz
        self.words = words  # [(start, end, text, prob)]
        self.duration = duration
        body = (beats > 0.2 * duration) & (beats < 0.8 * duration)
        if not body.any():
            body = np.ones_like(beats, dtype=bool)
        self.body_db = {k: float(np.median(npz[f"rms_{k}"][body])) for k in (*STEMS, "mix")}
        ibi = np.diff(beats)
        self.ibi = float(np.median(ibi)) if len(ibi) else 0.5
        self.bar_s = float(np.median(np.diff(downbeats))) if len(downbeats) > 1 else 4 * self.ibi

    def idx(self, a, b):
        return (self.beats >= a) & (self.beats < b)

    def bars(self, a, b) -> int:
        return int(((self.db >= a - 0.05) & (self.db < b - 0.05)).sum())

    def rel(self, stem, a, b) -> float | None:
        i = self.idx(a, b)
        return float(self.npz[f"rms_{stem}"][i].mean() - self.body_db[stem]) if i.any() else None

    def text(self, a, b) -> str:
        return " ".join(w[2] for w in self.words if a <= w[0] < b)

    def wpb(self, a, b) -> float:
        n = sum(a <= w[0] < b for w in self.words)
        return n / max(1.0, (b - a) / self.bar_s)

    def texture(self, a, b) -> tuple[bool, bool, bool]:
        """(has a beat grid, drums playing, lyrics present)"""
        d = self.rel("drums", a, b)
        return (self.bars(a, b) >= 2, d is not None and d > EMPTY_DRUMS_DB, self.wpb(a, b) >= LYRICS_ON_WPB)

    def local_tempo_ratio(self, a, b) -> float | None:
        bt = self.beats[self.idx(a, b)]
        if len(bt) < 8:
            return None
        return self.ibi / float(np.median(np.diff(bt)))


def _seg(a, b, label, **kw):
    return {"start": round(float(a), 2), "end": round(float(b), 2), "label": label, **kw}


# --------------------------------------------------------------------------- steps


def _drop_fragments(segs, ctx):
    """Merge zero-length and sub-MIN_BARS sections into the previous one (or the next, at the start)."""
    out = []
    for s in segs:
        short = s["end"] - s["start"] < MIN_BARS * ctx.bar_s
        if short and s["label"] not in ("start", "end") and out:
            out[-1]["end"] = s["end"]
        elif short and s["label"] not in ("start", "end") and not out:
            out.append(s)  # leading fragment: merged forward below
        else:
            if out and out[-1]["end"] - out[-1]["start"] < MIN_BARS * ctx.bar_s and out[-1]["label"] not in ("start", "end"):
                s = {**s, "start": out.pop()["start"]}
            out.append(s)
    return [s for s in out if s["end"] - s["start"] > 0.05]


def _snap_to_phrases(segs, ctx):
    """Fix the classic off-by-one-bar boundary between two musical sections.

    If neighbors A and B are both off the 4-bar grid (9+7, 7+9, ...), together span whole 8-bar phrases, and
    moving their shared boundary by one bar puts both on the grid, move it. Deliberately conservative: allin1's bar grid can be the wrong size
    on half/double-tempo songs, and a wider search moved correct boundaries in testing.
    """
    db = ctx.db
    if len(db) < 4:
        return segs
    out = [dict(s) for s in segs]

    def at(t):
        return int(np.argmin(np.abs(db - t)))

    for i in range(1, len(out)):
        a, b = out[i - 1], out[i]
        if a["label"] in EDGE_LABELS or b["label"] in EDGE_LABELS:
            continue
        ia, ib, ie = at(a["start"]), at(b["start"]), at(b["end"])
        n, m = ib - ia, ie - ib
        # only when the pair together spans whole 8-bar phrases, i.e. the outer edges are trustworthy
        if n % 4 == 0 or m % 4 == 0 or (n + m) % 8:
            continue
        for step in (-1, 1):
            if (n + step) % 4 == 0 and (m - step) % 4 == 0 and n + step > 0 and m - step > 0:
                a["end"] = b["start"] = round(float(db[ib + step]), 2)
                break
    return out


def _split_empty_opening(segs, ctx):
    """If the first musical section starts with ≥2 bars of no drums and no lyrics, split that off as intro."""
    i = next((k for k, s in enumerate(segs) if s["label"] != "start"), None)
    if i is None or segs[i]["label"] == "intro":
        return segs
    s = segs[i]
    first_db = ctx.db[(ctx.db >= s["start"] - 0.05) & (ctx.db < s["end"])]
    cut = None
    for a, b in zip(first_db, first_db[1:]):
        _, drums_on, _ = ctx.texture(a, b)
        voc = ctx.npz["vocal_active"][ctx.idx(a, b)]
        if drums_on or (len(voc) and voc.mean() >= 0.75):
            cut = a
            break
    if cut is None or ctx.bars(s["start"], cut) < 2:
        return segs
    return segs[:i] + [_seg(s["start"], cut, "intro"), {**s, "start": round(float(cut), 2)}] + segs[i + 1 :]


def _split_tempo_changes(segs, ctx):
    """Split a section where the tempo changes and stays changed for 4+ bars (beat switch, slowed part)."""
    db = ctx.db
    if len(db) < 8:
        return segs
    ratio = ctx.bar_s / np.diff(db)  # per bar: >1 faster, <1 slower than the song
    off = np.abs(ratio - 1) > TEMPO_CHANGE
    out = []
    for s in segs:
        cut = None
        if s["label"] not in EDGE_LABELS:
            bars = np.where((db[:-1] >= s["start"] - 0.05) & (db[:-1] < s["end"] - 0.05))[0]
            for j, bi in enumerate(bars[2:], start=2):  # not in the first 2 bars: that's the boundary's job
                run = off[bi : bi + 4]
                if len(run) == 4 and run.all() and not off[bars[0] : bi].any():
                    cut = float(db[bi])
                    break
        if cut is not None and ctx.bars(cut, s["end"]) >= 2:
            out += [{**s, "end": round(cut, 2)}, {**s, "start": round(cut, 2)}]
        else:
            out.append(s)
    return out


def _fix_labels_with_lyrics(segs, ctx):
    """Use lyric repetition to settle chorus vs. verse. Skipped when the lyrics look unreliable."""
    grams = [_bigrams(_tokens(ctx.text(s["start"], s["end"]))) for s in segs]
    n = len(segs)
    sim = np.zeros((n, n))
    for a in range(n):
        for b in range(a + 1, n):
            sim[a, b] = sim[b, a] = _overlap(grams[a], grams[b])
    musical = [k for k, s in enumerate(segs) if s["label"] not in EDGE_LABELS]
    # Lyrics are trusted only if the transcript finds at least one repeated block (a hook, usually).
    if not any(sim[a, b] >= REPEAT_SIM for a in musical for b in musical if a != b):
        return segs

    labels = [s["label"] for s in segs]
    original = list(labels)
    is_chorus = [lab == "chorus" for lab in labels]
    repeats = [max((sim[k, j] for j in musical if j != k), default=0.0) for k in range(n)]

    # verse → chorus: its words match a chorus elsewhere
    for k in musical:
        if labels[k] != "chorus" and any(is_chorus[j] and sim[k, j] >= REPEAT_SIM for j in musical if j != k):
            labels[k] = "chorus"
    confirmed = [labels[k] == "chorus" and repeats[k] >= REPEAT_SIM for k in range(n)]

    # chorus → verse: its words appear nowhere else and it isn't half of a confirmed hook block
    for k in musical:
        if labels[k] != "chorus" or repeats[k] >= UNIQUE_SIM:
            continue
        neighbor_hook = (k > 0 and confirmed[k - 1]) or (k + 1 < n and confirmed[k + 1])
        if neighbor_hook or len(grams[k]) < 8:
            continue
        labels[k] = "verse"

    # a leading "chorus" whose sparse words never come back (ad-libs before the first verse) is an intro build
    for k in range(n):
        if labels[k] in ("start", "intro"):
            continue
        s = segs[k]
        if original[k] == "chorus" and repeats[k] < UNIQUE_SIM and ctx.wpb(s["start"], s["end"]) < 3.0:
            labels[k] = "intro"
            continue
        break

    return [{**s, "label": lab} for s, lab in zip(segs, labels)]


def _merge_same_texture(segs, ctx):
    """Merge neighboring intro/intro or outro/outro pieces when the beat and the vocals don't change."""
    out = [dict(segs[0])] if segs else []
    for s in segs[1:]:
        p = out[-1]
        if (
            s["label"] == p["label"]
            and s["label"] in ("intro", "outro")
            and ctx.texture(p["start"], p["end"]) == ctx.texture(s["start"], s["end"])
        ):
            p["end"] = s["end"]
        else:
            out.append(dict(s))
    return out


def _trailing_outro(segs, ctx):
    """A short, wordless last section is an outro, whatever allin1 called it."""
    k = next((i for i in range(len(segs) - 1, -1, -1) if segs[i]["label"] != "end"), None)
    if k is None:
        return segs
    s = segs[k]
    if s["label"] not in EDGE_LABELS and ctx.bars(s["start"], s["end"]) < 8 and ctx.wpb(s["start"], s["end"]) < 0.5:
        segs = [*segs[:k], {**s, "label": "outro"}, *segs[k + 1 :]]
    return segs


def _tag_and_measure(segs, ctx):
    """Attach bars, energy, vocals, lyrics and descriptive flags to each section."""
    out = []
    for s in segs:
        a, b = s["start"], s["end"]
        seg = {**s, "bars": ctx.bars(a, b)}
        i = ctx.idx(a, b)
        if i.any():
            seg["energy_rel_db"] = round(ctx.rel("mix", a, b), 2)
            seg["drums_rel_db"] = round(ctx.rel("drums", a, b), 1)
            seg["vocal_ratio"] = round(float(ctx.npz["vocal_active"][i].mean()), 2)
            seg["lyric_ratio"] = round(float(ctx.npz["lyric_active"][i].mean()), 2)
            seg["stem_db"] = {k: round(float(ctx.npz[f"rms_{k}"][i].mean()), 1) for k in STEMS}
        flags = []
        if s["label"] == "intro" and out and out[-1]["label"] == "intro":
            seg["tag"] = "build"
        if s["label"] not in EDGE_LABELS:
            if seg.get("drums_rel_db") is not None and seg["drums_rel_db"] < THIN_BEAT_DB:
                flags.append("thin_beat")
            r = ctx.local_tempo_ratio(a, b)
            if r is not None and abs(r - 1) > TEMPO_CHANGE:
                flags.append("tempo_change")
                seg["tempo_ratio"] = round(r, 2)
        if flags:
            seg["flags"] = flags
        txt = ctx.text(a, b)
        if txt:
            seg["lyrics"] = txt
        out.append(seg)
    return out


def _beat_drops(segs, ctx):
    """Runs of bars inside the song body where the drums vanish: natural cut points."""
    drops, run = [], None
    db = ctx.db
    for a, b in zip(db, db[1:]):
        inside = any(s["start"] <= a < s["end"] and s["label"] not in EDGE_LABELS for s in segs)
        d = ctx.rel("drums", a, b)
        empty = inside and d is not None and d < EMPTY_DRUMS_DB
        if empty and run is None:
            run = [a, b]
        elif empty:
            run[1] = b
        elif run is not None:
            drops.append(run)
            run = None
    if run:
        drops.append(run)
    return [{"start": round(float(a), 2), "end": round(float(b), 2), "bars": ctx.bars(a, b)} for a, b in drops]


# --------------------------------------------------------------------------- entry point


def refine(raw_segments, beats, downbeats, npz, words, duration):
    """Return (refined sections, beat drops) for one track."""
    ctx = _Ctx(np.asarray(beats), np.asarray(downbeats), npz, words, duration)
    segs = [_seg(s["start"], s["end"], s["label"]) for s in raw_segments]
    segs = _drop_fragments(segs, ctx)
    segs = _snap_to_phrases(segs, ctx)
    segs = _split_empty_opening(segs, ctx)
    segs = _split_tempo_changes(segs, ctx)
    segs = _fix_labels_with_lyrics(segs, ctx)
    segs = _merge_same_texture(segs, ctx)
    segs = _trailing_outro(segs, ctx)
    return _tag_and_measure(segs, ctx), _beat_drops(segs, ctx)
