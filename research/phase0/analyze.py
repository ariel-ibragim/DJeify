"""Phase 0 analysis pipeline.

Usage:
    uv run python -m phase0.analyze /mnt/d/Music/test-set
    uv run python -m phase0.analyze /mnt/d/Music/test-set --stages features profile plot --force
"""

import argparse
from pathlib import Path

from .common import CACHE, list_tracks, load_json, timed
from .stages import build_profiles, run_beats, run_features, run_genre, run_lyrics, run_mood, run_structure

STAGES = {
    "structure": run_structure,
    "beats": run_beats,
    "genre": run_genre,
    "lyrics": run_lyrics,
    "features": run_features,
    "mood": run_mood,
    "profile": build_profiles,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("music_dir", type=Path)
    ap.add_argument("--stages", nargs="+", choices=[*STAGES, "plot"], default=[*STAGES, "plot"])
    ap.add_argument("--force", action="store_true", help="recompute selected stages even if cached")
    args = ap.parse_args()

    tracks = list_tracks(args.music_dir)
    print(f"{len(tracks)} tracks in {args.music_dir}")

    for name, fn in STAGES.items():
        if name in args.stages:
            fn(tracks, args.force)

    if "plot" in args.stages:
        from .plot import plot_track

        with timed(f"plots for {len(tracks)} tracks"):
            for t in tracks:
                plot_track(t)

    print(f"\n{'track':48s} {'bpm':>4s} {'key':10s} {'agree':>5s} {'voc':>4s}  top genre")
    for t in tracks:
        p = CACHE / "profiles" / f"{t.stem}.json"
        if not p.exists():
            print(f"{t.stem[:48]:48s}  (incomplete)")
            continue
        d = load_json(p)
        g = d["genre_top"][0][0].split("---")[-1] if d["genre_top"] else "-"
        print(f"{t.stem[:48]:48s} {d['bpm']:>4} {d['key']:10s} {d['beat_agreement_f'] or 0:5.2f} {d['vocal_ratio']:4.2f}  {g}")


if __name__ == "__main__":
    main()
