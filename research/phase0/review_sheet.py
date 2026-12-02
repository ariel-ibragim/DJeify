"""Write a human-readable review sheet (one block per song) to out/REVIEW.md.

Usage: uv run python -m phase0.review_sheet
"""

from .common import CACHE, OUT, load_json


def mmss(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def main() -> None:
    lines = [
        "# DJeify analysis review",
        "",
        "For each song: play it, follow the section list, and write what's wrong after `Feedback:`.",
        "Times within ~1 second are fine. Leave `Feedback:` empty if everything looks right.",
        "",
    ]
    for p in sorted((CACHE / "profiles").glob("*.json")):
        d = load_json(p)
        genres = ", ".join(g.split("---")[-1] for g, _ in (d["genre_top"] or [])[:3])
        lines += [
            "---",
            "",
            f"## {d['track']}",
            "",
            f"- **Tempo:** {d['bpm']} BPM",
            f"- **Key:** {d['key']}",
            f"- **Genre:** {genres}",
            "",
            "| Time | Section | Bars |",
            "|---|---|---|",
        ]
        for s in d["segments"]:
            if s["label"] in ("start", "end") and s["end"] - s["start"] < 5:
                continue
            label = s["label"] + (f" ({s['tag']})" if s.get("tag") else "")
            lines.append(f"| {mmss(s['start'])}–{mmss(s['end'])} | {label} | {s['bars']} |")
        notes = [f"{mmss(s['start'])} {s['label']}: {', '.join(s['flags'])}"
                 + (f" (tempo ×{s['tempo_ratio']})" if s.get("tempo_ratio") else "")
                 for s in d["segments"] if s.get("flags")]
        drops = [f"{mmss(x['start'])} ({x['bars']} bar{'s' if x['bars'] != 1 else ''})" for x in d.get("beat_drops", [])]
        lines += [""]
        if notes:
            lines += [f"- **Flags:** {'; '.join(notes)}"]
        if drops:
            lines += [f"- **Drum drops:** {', '.join(drops)}"]
        lines += [
            "",
            "Feedback:",
            "",
            "Best part for a mix (from–to):",
            "",
        ]
    out = OUT / "REVIEW.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print(out)


if __name__ == "__main__":
    main()
