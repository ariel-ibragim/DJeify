"""Plan and render a mix from the analyzed songs in a folder.

Usage:
    uv run python -m phase0.mix /mnt/d/Music/test-set
    uv run python -m phase0.mix /mnt/d/Music/test-set --plan-only
"""

import argparse
from datetime import date
from pathlib import Path

from .common import CACHE, OUT, ROOT, list_tracks, save_json, timed
from .plan import mmss, plan
from .render import render, timeline, tracklist


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("music_dir", type=Path)
    ap.add_argument("--plan-only", action="store_true", help="write the plan and tracklist, skip audio")
    ap.add_argument("--name", default=f"mix-{date.today().isoformat()}")
    ap.add_argument("--smooth", action="store_true", help="real blends only: the longest chain of songs that blend")
    args = ap.parse_args()

    tracks = [t for t in list_tracks(args.music_dir) if (CACHE / "profiles" / f"{t.stem}.json").exists()]
    print(f"{len(tracks)} analyzed songs")
    ms = plan(tracks, smooth=args.smooth)
    timeline(ms)  # fills in each transition's time on the mix clock
    out_dir = OUT / "mix"
    save_json(out_dir / f"{args.name}.mixscript.json", ms)
    tl = tracklist(ms)
    (out_dir / f"{args.name}.tracklist.txt").write_text(tl)
    print("\n" + tl)
    if not args.plan_only:
        with timed("render"):
            path = render(ms, out_dir / f"{args.name}.mp3")
        save_json(out_dir / f"{args.name}.mixscript.json", ms)  # now with the measured gains
        print(path)
    sheet = ROOT / "labels" / f"{args.name}-review.md"
    if not sheet.exists():  # never overwrite the owner's ratings
        sheet.write_text(review_sheet(args.name, ms))
        print(sheet)


def review_sheet(name: str, ms: dict) -> str:
    out = [f"# Mix review: {name}", "",
           "For each transition rate three things from 1 (bad) to 5 (like a real DJ):",
           "- **Beats**: did the beats connect smoothly?",
           "- **Vibe**: does the next song fit the mood of the one before?",
           "- **Cool**: did it sound cool / creative?",
           "Write what you heard (and the time, e.g. 5:20) after `Feedback:`.", ""]
    for i, x in enumerate(ms["transitions"], 1):
        a, b = ms["tracks"][x["from"]], ms["tracks"][x["to"]]
        out += ["---", "", f"## {i}. {mmss(x['at'])} — {x['type']}", "", f"- **From:** {a['name']}",
                f"- **To:** {b['name']}", f"- **Why this move:** {x['reason']}"]
        out += [f"- **Note:** {n}" for n in b["notes"]]
        out += ["", "Beats (1–5):", "", "Vibe (1–5):", "", "Cool (1–5):", "", "Feedback:", ""]
    out += ["---", "", "## Overall", "", "Song order / song parts / anything else:", ""]
    return "\n".join(out)


if __name__ == "__main__":
    main()
