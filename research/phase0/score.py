"""Score the analysis against hand labels in labels/review.md.

Usage:
    uv run python -m phase0.score            # refined sections
    uv run python -m phase0.score --raw      # allin1's raw sections, for comparison

Boundaries: a labeled boundary counts as found if a predicted one is within --tol seconds.
Labels: share of song seconds where the predicted label matches the hand label, after normalizing
variants (chorus1/chorus2 → chorus, "intro (build)" → intro, slowed-verse → verse).
"""

import argparse
import re

from .common import CACHE, ROOT, load_json

LABELS = ROOT / "labels" / "review.md"
ROW = re.compile(r"^\|\s*(\d+):(\d+)\s*[–-]\s*(\d+):(\d+)\s*\|\s*([^|]+?)\s*\|")


def norm(label: str) -> str:
    label = label.lower()
    for k in ("intro", "outro", "chorus", "bridge", "break", "inst", "solo", "start", "end", "verse"):
        if k in label:
            return k
    return label


def parse_labels() -> dict[str, list[tuple[float, float, str]]]:
    songs, cur = {}, None
    for line in LABELS.read_text().splitlines():
        if line.startswith("## "):
            cur = line[3:].strip()
            songs[cur] = []
        elif cur and (m := ROW.match(line)):
            a = int(m[1]) * 60 + int(m[2])
            b = int(m[3]) * 60 + int(m[4])
            songs[cur].append((a, b, m[5]))
    return songs


def visible(segs) -> list[tuple[float, float, str]]:
    """Same filter as the review sheet: hide start/end blips under 5 s."""
    return [(s["start"], s["end"], s["label"]) for s in segs
            if not (s["label"] in ("start", "end") and s["end"] - s["start"] < 5)]


def score_song(pred, gold, tol):
    pb = [a for a, _, _ in pred[1:]]
    gb = [a for a, _, _ in gold[1:]]
    found = sum(any(abs(g - p) <= tol for p in pb) for g in gb)
    correct = sum(any(abs(p - g) <= tol for g in gb) for p in pb)
    end = int(max(b for _, b, _ in gold))
    ok = tot = 0
    for t in range(end):
        g = next((norm(lab) for a, b, lab in gold if a <= t < b), None)
        # pred times are floats; gold is whole seconds, so compare on the same floor
        p = next((norm(lab) for a, b, lab in pred if int(a) <= t < int(b)), None)
        if g and p:
            tot += 1
            ok += g == p
    return found, len(gb), correct, len(pb), ok, tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="store_true", help="score allin1's raw sections")
    ap.add_argument("--tol", type=float, default=2.0)
    args = ap.parse_args()

    key = "segments_raw" if args.raw else "segments"
    totals = [0] * 6
    print(f"{'track':42s} {'found':>7s} {'extra':>5s} {'labels':>7s}")
    for name, gold in parse_labels().items():
        p = CACHE / "profiles" / f"{name}.json"
        if not p.exists() or not gold:
            continue
        pred = visible(load_json(p)[key])
        r = score_song(pred, gold, args.tol)
        totals = [x + y for x, y in zip(totals, r)]
        f, ng, c, npred, ok, tot = r
        print(f"{name[:42]:42s} {f:3d}/{ng:<3d} {npred - c:5d} {ok / max(1, tot):7.0%}")
    f, ng, c, npred, ok, tot = totals
    print(f"\n{'ALL':42s} {f:3d}/{ng:<3d} {npred - c:5d} {ok / max(1, tot):7.0%}"
          f"   (recall {f / max(1, ng):.0%}, precision {c / max(1, npred):.0%}, ±{args.tol:g}s)")


if __name__ == "__main__":
    main()
