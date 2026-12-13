# DJeify

Open-source AI DJ: turns a playlist into a continuous mix of each song's best part, joined with DJ transitions.
Hip-hop is the owner's favorite and must sound right, but the app is multi-genre.
Design: `docs/ARCHITECTURE-v1.md` (mixing rules from the listening review are in section 8.2).

## Working with the owner

- They write in Hebrew or English (often with typos); always reply in English.
- They judge results by ear and give feedback by editing the review markdown files in `research/labels/`. Their labels are the only ground truth.
- Explain UI and steps concretely: exact buttons, menus, where on screen, which terminal. Don't assume tool jargon is known.
- Commit only when asked. If on `main`, branch first; merge into `main` only when asked.
- They listen on Windows: give audio paths as `\\wsl.localhost\Ubuntu\home\ariel\DJeify\...`.
- Hardware: RTX 2060 6 GB. Music lives on Windows `D:\Music\test-set` = `/mnt/d/Music/test-set`.

## Running the research pipeline (Phase 0)

From `research/` (uv is at `~/.local/bin/uv`, not always on PATH):

```bash
~/.local/bin/uv run python -m phase0.analyze /mnt/d/Music/test-set   # analyze songs (GPU, cached)
~/.local/bin/uv run python -m phase0.review_sheet                    # regenerate the review sheet
~/.local/bin/uv run python -m phase0.score [--raw]                   # score sections vs labels/review.md
~/.local/bin/uv run python -m phase0.mix /mnt/d/Music/test-set [--plan-only] [--name NAME]
```

Pipeline: `analyze`/`stages` (allin1, Beat This!, Whisper lyrics, stems, key, genre) → `sections.refine` (fixes allin1 sections) → `plan` (excerpt, order, transition choice → MixScript JSON) → `render` (pedalboard stretch on blend overlaps, EQ bass swap, echo-out, loudness to -11 LUFS) → `research/out/mix/`.

Rule: section analysis only *describes* a song; choices like "skip the opening chorus" are mixer rules (in `plan.py`).

## Current state (2026-12-07)

- Owner's direction: the main output is smooth, cool DJ transitions; cuts are only a fallback / a "cuts mode".
  Smoothness = beat feel + vibe match; coolness = lyric links (wordplay). Keep adding transition techniques.
- Feedback so far: all-cuts mix rated 1–2; v2 (stem blends + fake echo) "mostly bad": low audio quality, A's last
  line sounded quiet/wrong over B's beat, repeated-word echo = cringe. Blend only pairs that truly fit.
- Learned from a pro tutorial (`docs/dj-techniques-bpm-supreme.md`): the main method is phrase mixing.
- Branch `mixer-transitions` (uncommitted). Mixer v3: "phrase" = B's intro (or a clean part of its intro/outro, or a
  loop) under A's last chorus, A untouched, only B's intro stretched (≤6%), bass swap on the last bar, B's first
  section on A's chorus end. Bridges: "brake" (vinyl break), "cut". Echo removed. `--smooth` = real blends only,
  longest chain (vibe_cost > 3 forbidden). `mood` stage + bass dominance → `vibe_cost`.
- Test set: `/mnt/d/Music/2nd test-set` (25 hip-hop songs). v3 smooth mix (`labels/mix-v3-smooth-review.md`): phrase
  mixes rated up to 5/4/4; complaints: A cut mid-line, two voices at once, B's first word clipped, B's intro too loud,
  dark→happy mood lifts, music-video skits used as intros, SICKO MODE too short.
- Mixer v4 (from that review): A's exit moves to a line end (Whisper words, `cut_words`); B's intro must be free of
  singing/talk (lyrics ≤ 0.2, vocal stem ≤ −9 dB vs mix) and carry a beat; hot cues + loops (1/2/4 bars) from B's
  intro, outro or an inside beat break; B's pickup words kept; B's fader steps 20%→80% per bar; `seam_lift` (mood
  rise over 12 bars) > 0.5 is forbidden in smooth mode; a virtual last downbeat when a song ends mid-bar.
  `research/out/mix/mix-v4-smooth.mp3` = 13 songs; sheet `research/labels/mix-v4-smooth-review.md`.

## Next steps

1. Read the owner's v4 ratings; fix what they disliked. Idea from v3 #8: a custom beat bridge for pairs whose vibe differs.
2. More songs (DJ-intro versions help a lot) → more blendable pairs.
3. Lyric links: find shared words / rhymes between A's last lines and B's lines (Whisper word timestamps), end A on
   the word, drop B on its line.
4. Owner is filling `/mnt/d/Music/2nd test-set`: analyze it, add review blocks to `research/labels/review.md`
   without touching existing ones, rescore with `phase0.score` to test for overfitting.
