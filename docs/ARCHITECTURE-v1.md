# DJeify — Architecture & Algorithms (v1)

> Status: **design proposal, nothing implemented yet.**
> Scope: backend architecture, the analysis pipeline, and the core "DJ brain" algorithms.

---

## Table of contents

1. [Vision](#1-vision)
2. [Decisions so far](#2-decisions-so-far)
3. [The constraint that shapes everything: where the audio comes from](#3-the-constraint-that-shapes-everything-where-the-audio-comes-from)
4. [Product ideas](#4-product-ideas)
5. [Core principle: analyze once, plan cheaply, render last](#5-core-principle-analyze-once-plan-cheaply-render-last)
6. [Services](#6-services)
7. [Analysis pipeline](#7-analysis-pipeline)
8. [The DJ brain: main algorithms](#8-the-dj-brain-main-algorithms)
9. [Multi-genre strategy (hip-hop as a must-pass genre)](#9-multi-genre-strategy-hip-hop-as-a-must-pass-genre)
10. [Where AI goes: use / fine-tune / build](#10-where-ai-goes-use--fine-tune--build)
11. [TransitionNet: the model worth building](#11-transitionnet-the-model-worth-building)
12. [MixScript & rendering](#12-mixscript--rendering)
13. [Hardware budget (RTX 2060, 6 GB)](#13-hardware-budget-rtx-2060-6-gb)
14. [Deployment: personal now, publishable later](#14-deployment-personal-now-publishable-later)
15. [Tech stack & repo layout](#15-tech-stack--repo-layout)
16. [Roadmap](#16-roadmap)
17. [Risks & open questions](#17-risks--open-questions)
18. [References](#18-references)

---

## 1. Vision

Spotify's "Mix" feature connects playlist tracks by crossfading roughly the last ~10 seconds of one song
into the first ~10 seconds of the next. That sounds bad, especially because most tracks start and end
quietly, and it is particularly weak for conceptual, vocal-heavy genres such as hip-hop.

**DJeify** takes a user's favorite tracks and turns them into a continuous set the way a good DJ would:

- plays the **best parts** of each track (hooks, strongest verses, drops) and skips dead air, skits and fades;
- transitions at musically correct moments (beat-, bar- and phrase-aligned) using real DJ techniques;
- keeps energy high and flowing ("no dopamine drops");
- chooses **which track should come next** out of a library of 300–3000 tracks.

The project is open source and leans heavily on AI models for music understanding.
Mashups are a planned future feature; the architecture supports them but they are out of scope for v1.

---

## 2. Decisions so far

| Topic | Decision |
|---|---|
| Primary audio source | **Local library the user owns** (MP3/FLAC). Spotify is a *library connector*, not an audio source. |
| Genres | **Multi-genre.** Hip-hop is the origin of the idea and the author's favorite, so it is a **must-pass genre** with its own evaluation gate. |
| Hardware | **RTX 2060, 6 GB VRAM** (local). Cloud GPUs only if results justify it. |
| Users | **Personal + one trusted friend** for now; designed to be publishable later. |
| Architecture | **Microservices in a monorepo**, split by compute profile (GPU / CPU / API). Docker Compose first. |
| License | Open source (Apache-2.0 or MIT for code). Model licenses audited separately. |

---

## 3. The constraint that shapes everything: where the audio comes from

Everything — beat grids, stems, structure, real overlapping blends — requires **raw audio**. Spotify does not provide it:

- **No raw audio.** Spotify playback (Web Playback SDK, apps) is DRM-protected; the audio cannot be analyzed, EQ'd, filtered or time-stretched.
- **Analysis endpoints are gone for new apps.** Since November 2024, new apps cannot use `audio-features`,
  `audio-analysis`, `recommendations` or 30-second previews.
- **One stream per account** — two tracks cannot overlap.
- **Terms.** Spotify's developer terms prohibit modifying Spotify content and using it to train ML models,
  and Spotify ended DJ-app integrations (djay, Serato, etc.) in 2020. *(Re-verify current terms.)*
- **Quota.** Development-mode apps are limited to a small allowlist of users; extended access has become
  restricted to established organizations.

### Audio source strategy

| Source | Role | Capability |
|---|---|---|
| **Local library** | Primary audio | Everything: stems, blends, EQ, stretch, mashups |
| **Spotify** | Import playlists / liked songs → match to local files | Selection + metadata |
| **Spotify playback mode** (optional, later) | Cut-style transitions only (seek to cue, fade, play next) | Limited; imprecise timing |
| **Audius / Jamendo** (open catalogs) | Legal full-audio streaming for demos & tests | Full, smaller catalog |
| **Beatsource / Tidal DJ streaming** | Partner APIs used by DJ software | Long-term, only if the project gets serious |

**Matching:** Chromaprint/AcoustID fingerprint → MusicBrainz ID → ISRC → Spotify track.

**Self-hosting bonus:** each user registers their *own* Spotify developer app, so quota limits don't matter.
For now, one Spotify app with you and your friend on the allowlist is enough.

---

## 4. Product ideas

1. **Hip-hop-aware transitions.** Most academic auto-DJ research is EDM-centric (long 32-bar blends between
   instrumental intros/outros). Hip-hop DJs play verse + hook and switch fast: cut on the 1, quick bass swap,
   echo-out, rewind, wordplay transitions. These are first-class techniques in DJeify.
2. **"No dopamine drops" as an objective.** Penalize energy dips and long low-energy stretches; skip intros, skits and fades.
3. **Vibe prompts.** "late-night drive, start smooth, end with bangers" → constraints, via CLAP (text↔audio) and optionally an LLM.
4. **Human-in-the-loop set editor.** Waveforms + segments + transitions; drag cue points, swap techniques. Every edit is training data.
5. **Lyrical flow for conceptual genres.** Vocals are transcribed; tracks can be linked by theme or wordplay
   (A's last line ends on a word that B's hook starts with).
6. **Shareable mixes without audio.** A set is a **MixScript** (JSON timeline); anyone owning the same tracks renders the identical mix.
7. **Mashups later.** Stems exist from day 1 and MixScript supports per-stem layers.

---

## 5. Core principle: analyze once, plan cheaply, render last

```
  ┌──────────── EXPENSIVE, once per track (GPU) ────────────┐
  audio ──► stems ──► beats/bars/phrases ──► segments ──► key/chroma
                   └► genre/mood/embeddings └► vocals → lyrics
                                   │
                              TrackProfile  (cached, versioned)
                                   │
  ┌──────────── CHEAP, per request (CPU) ───────────────────┐
  TrackProfiles ──► candidate graph ──► transition scoring ──► sequencer
                                                              │
                                                         MixScript (JSON timeline)
                                                              │
  ┌──────────── RENDER (CPU, or in the browser) ────────────┐
  MixScript + audio/stems ──► time-stretch, EQ, FX, gain ──► stream / file
```

Three data products tie the system together:

- **TrackProfile** — everything known about a track: beat/bar/phrase grid, tempo curve, segments, cue candidates,
  per-segment features, embeddings, genre distribution, lyrics.
- **TransitionCandidate** — the best way to go from A (exit cue) to B (entry cue): technique, parameters, score.
- **MixScript** — a declarative timeline describing a whole set.

Every analysis output is stamped with a **model version**, so upgrading one model re-runs only that stage and its dependents.

---

## 6. Services

```
                    ┌──────────────┐
   Web app ◄──────► │  api-gateway │  auth, REST + WebSocket progress
   (player, editor) └──────┬───────┘
          ┌────────────────┼──────────────────┬──────────────────┐
          ▼                ▼                  ▼                  ▼
   ┌────────────┐   ┌─────────────┐   ┌──────────────┐   ┌────────────┐
   │  library   │   │ track-know- │   │  set-planner │   │  renderer  │
   │ (users,    │   │ ledge       │◄──┤  (sequencer) │──►│ MixScript→ │
   │ connectors,│   │ (profiles,  │   └──────┬───────┘   │ audio/HLS  │
   │ matching)  │   │ vectors)    │          ▼           └────────────┘
   └─────┬──────┘   └──────▲──────┘   ┌──────────────┐
         │ ingest job      │ results  │  transition  │
         ▼                 │          │  engine      │
   ┌───────────┐    ┌──────┴───────────┐ (pairwise)  │
   │  ingest   │───►│ analysis-worker  │─────────────┘
   │ (decode,  │    │ GPU, stage-by-stage model swapping
   │ fingerprnt│    │ separate → rhythm/structure → harmony → tagging → lyrics
   └───────────┘    └──────────────────┘
        Infra: Postgres + pgvector · MinIO (S3) · Redis Streams / RabbitMQ · (later) feedback + training
```

| Service | Responsibility | Compute | AI? |
|---|---|---|---|
| **api-gateway** | Auth, public API, WebSocket job progress | Light | No |
| **library** | Users, Spotify OAuth, playlist import, local library scanning, AcoustID/ISRC matching, metadata | Light | No |
| **ingest** | Decode to canonical 44.1 kHz, Chromaprint fingerprint, dedupe, store in MinIO | CPU | No |
| **analysis-worker** | GPU DAG (section 7). Queue consumer with a model-swapping scheduler (section 13), not a REST service | **GPU** | **Yes** |
| **track-knowledge** | Owns TrackProfiles, segments, cues, embeddings; vector search | DB | No |
| **transition-engine** | Best transition for (A, B); batch-precomputes candidate edges; hosts TransitionNet | CPU/GPU | **Yes** |
| **set-planner** | Selects and orders tracks under constraints → MixScript; live "next track" mode | CPU | Optimization + light LLM |
| **renderer** | MixScript → audio (stretch, EQ, FX, loudness), HLS output; browser Web Audio renderer as alternative | CPU | No (DSP) |
| **feedback** *(phase 3)* | Skips, ratings, editor edits, training pipelines, model registry | — | Training |

**Why microservices here:** the real driver is **compute profile** — the GPU worker, CPU renderer and light API
scale completely differently. Start as a monorepo with these boundaries and shared schemas, run via Docker Compose,
and split deployables further only when something actually needs to scale independently.

**Multi-user from day 1:** accounts, per-user libraries, and audio-source providers behind one interface.

---

## 7. Analysis pipeline

Separation runs first because every later stage works better on stems.

### Stage A — Source separation
- **HTDemucs** (drums / bass / other / vocals). **BS-RoFormer / Mel-RoFormer** for cleaner vocals. Pretrained.
- Essential for: vocal activity (the most important hip-hop feature), drum-free chroma, stem-level transitions.

### Stage B — Rhythm & structure (capability: song sections)
- **Beats/downbeats:** **Beat This!** (CPJKU, ISMIR 2024; robust to swing). Fallback: madmom.
- **Structure:** **All-In-One (`allin1`)** — beats, downbeats, tempo and functional labels
  (intro / verse / chorus / bridge / inst / outro) in one model, using Demucs stems.
- **Post-processing (rule-based):**
  - build the bar grid; snap segment boundaries to **phrases** (4 / 8 / 16 bars);
  - **hook detection** via self-similarity matrix on beat-synchronous features + repeated lyric lines (Stage E);
  - **tempo curve** instead of a single BPM (live / sampled hip-hop drifts);
  - half/double-time disambiguation (70 vs 140 in trap) using onset density and genre.
- **Known gap:** `allin1` is trained mostly on pop (Harmonix). Plan to **fine-tune on ~200 hand-labeled hip-hop tracks**
  (labeling UI inside the set editor).

### Stage C — Harmony
- Global key + **per-segment key** + **beat-synchronous chroma** computed from bass + other stems (no drums).
- Store **Tonal Interval Vectors (TIV)** for harmonic compatibility — far better than Camelot distance (section 8.4).

### Stage D — Tagging & embeddings (capability: genre)
- **Genre/style:** **MAEST** or **Discogs-EffNet** (400 Discogs styles, incl. Boom Bap, Trap, Conscious,
  Jazzy Hip-Hop, Gangsta, Cloud Rap, House, Techno, …). Store the full probability distribution.
- **Mood / danceability / energy:** Essentia classifier heads on the same embeddings.
- **Embeddings:** MAEST/MERT (style) **per track and per segment**; **CLAP** for text↔audio search (vibe prompts).
- **Low-level per segment:** EBU R128 loudness, RMS, spectral centroid, onset density, per-stem energy.

### Stage E — Vocals & lyrics
- **WhisperX** on the vocal stem (faster-whisper `large-v3-turbo`, int8) → word-level timestamps.
- Outputs: precise vocal-activity regions (never overlap two vocals), repeated lines (hook confirmation),
  lyric embeddings / themes, first & last lines (wordplay transitions).

---

## 8. The DJ brain: main algorithms

### 8.1 Cue grid
From downbeats + phrases, each track gets **cue candidates**: phrase-aligned points where it can be **entered**
or **exited**. Each cue stores: type (drums-only, instrumental, vocal, hook start, post-hook, drop), local energy,
vocal activity in the next/previous N bars, local chroma/TIV, segment embedding.

### 8.2 Excerpt selection — which part of each song to play

Segment quality:

```
q(s) = α·energy(s) + β·[label ∈ {hook, chorus}] + γ·repetition_count(s)
     + δ·vocal_presence(s) − ε·[label ∈ {intro, skit, outro, fade}]
```

An excerpt is a contiguous range `[i..j]` of segments that starts on an *entry-able* cue, ends on an *exit-able* cue,
and fits a length window set by mix style (quick hip-hop mix ≈ 60–120 s, club ≈ 2–3 min).
Maximize `Σ q − λ·length_deviation` — O(n²) per track.

Because the best excerpt depends on its neighbors, keep the **top M ≈ 5 excerpt options per track** and let the
sequencer choose (8.5).

**Mixing rules from the first listening review (10 hip-hop tracks, Dec 2026).** These belong to the mixer, not
the analysis: analysis labels and measures, and the mixer decides what to play.

- **Default excerpt = the song without its intro and outro.** Every hand-picked "best part" ran from the first
  full-beat section to the end of the last chorus, about 75–85% of the track. Shorter cuts are an option, not
  the default.
- **Skip an opening chorus** when it comes right after the intro and the chorus repeats later (a hook split
  into two halves counts as one repeat). Don't apply this when the song opens with a verse.
- **Skip sections flagged low-energy or tempo-change** (a verse where the beat thins out, a slowed verse) in
  party-style mixes.
- **An intro build** (partial beat with ad-libs or quiet talking before the first full-beat section) is a
  prime place to bring the next song in, and the full-beat drop after it is the natural "cut on the 1" target.
- **A 1-bar beat drop** (`break`) inside the song is a natural cut point.

### 8.3 Transition technique library ("DJ moves")

| Technique | Requirements | Typical use |
|---|---|---|
| **Cut on the 1** (drop-swap) | Phrase-aligned exit/entry; tempo-independent | Hip-hop staple |
| **Quick blend + bass swap** (4–8 bars) | Tempo within ±6–8% (after ×2/×½); little vocal overlap | Same-tempo tracks |
| **Long EQ blend** (16–32 bars) | Tempo match, harmonic fit, instrumental regions | House / electronic / smooth |
| **Stem swap** (B's drums under A's vocals, then switch) | Tempo match; key matters less | Signature move |
| **Echo-out / delay freeze → drop B** | None | Tempo or key mismatch |
| **Filter sweep** (HPF out A / LPF in B) | Loose tempo match | Energy shifts |
| **Loop + tempo ramp** (loop A's last bar, ramp to B's BPM) | Loopable bar | Large BPM gaps |
| **Rewind / spinback** | None | Hype moments, hip-hop |
| **Wordplay cut** | Lyric link found | Conceptual hip-hop |
| **Acapella over beat** | Tempo + harmonic fit | Later (mashups) |

### 8.4 Pairwise transition scoring

For exit option of A, entry option of B and technique T:

```
C = w_t·tempo_cost(T)          # stretch ratio after ×2/×½; 0 if T is tempo-independent
  + w_h·harmonic_cost(T)       # only over regions that actually overlap
  + w_v·vocal_clash            # seconds of overlapping vocals (very high weight)
  + w_e·energy_jump            # |E_A(exit) − E_B(entry)| relative to the target arc
  + w_p·phrase_misalignment
  + w_s·style_distance         # embedding distance; mild penalty for being too similar too
  − w_l·lyric_bonus
  + T.base_penalty(genre_A, genre_B)   # genre-aware technique prior (section 9)
```

**Harmonic cost:** beat-synchronous drum-free chroma of A's tail and B's head over the overlap; try transposing B by
k ∈ {−1, 0, +1} semitones (key-locked pitch shift); score per-beat consonance via TIV distance; average.
For stem techniques, only the overlapping stems count.

**Render-and-judge:** render the top-3 candidates as short clips and score the actual audio with TransitionNet
(section 11) to catch artifacts the feature math misses.

### 8.5 Sequencing 300–3000 tracks

A **prize-collecting path problem**: pick a subset and order that maximize "good music" minus "bad transitions",
subject to set duration and an energy arc.

1. **Nodes:** (track, excerpt option) → ~3000 × 5 = 15k.
2. **Candidate edges:** approximate nearest neighbors over
   `[style embedding, tempo features (log BPM incl. ×2/×½), key/TIV, energy]` → top K ≈ 40 per track (~600k edges).
   Score with the transition engine and **cache**; only changed tracks need re-scoring.
3. **Search:** beam search (width ≈ 200) with partial-set score
   ```
   Σ edge_score
   − arc_penalty      # Σ (E(t) − E*(t))²; presets: steady-high / waves / warmup→peak→cooldown
   − diversity        # same artist within 3 tracks, same sub-style streak > 4, BPM monotony
   − style_jump       # abrupt genre changes (section 9)
   + prize            # liked / high play count / vibe-prompt match (CLAP)
   ```
4. **Refinement:** 2-opt / Or-opt + simulated annealing on the best beam result.
5. **Baseline:** without the time-dependent arc this maps onto **OR-Tools Routing with disjunction penalties**
   (prize-collecting TSP) — use it to benchmark the beam search.

### 8.6 Live mode (later)
**Model-predictive control:** plan H = 5 tracks ahead, commit one, replan. Skips and likes update prizes immediately;
a skip down-weights the skipped track's embedding neighbors.

---

## 9. Multi-genre strategy (hip-hop as a must-pass genre)

- **Genre-pair technique priors.** `T.base_penalty` depends on the genre pair:
  - hip-hop → hip-hop: favor cut on the 1, quick bass swap, echo-out, wordplay;
  - house → house: favor long phrase-aligned EQ blends;
  - cross-genre: favor echo-out, filter sweep, loop + tempo ramp.
  Configured by hand first, learned later.
- **Cross-genre is a sequencing problem.** The sequencer penalizes abrupt style jumps, so trap → house goes through
  bridging tracks rather than happening in one cut.
- **Training data imbalance.** Public DJ-mix data is mostly EDM; a model trained on it would be great at electronic and
  weak at hip-hop. Counter with self-supervised data from the hip-hop library, user ratings, and **genre conditioning**.
- **Evaluation gate.** The evaluation set has a dedicated **hip-hop bucket that may not regress**, even if overall
  averages improve.
- **Structure fine-tuning** on hip-hop (Stage B) stays in phase 2.

---

## 10. Where AI goes: use / fine-tune / build

| Capability | Approach | New model? |
|---|---|---|
| Genre / style | Pretrained MAEST / Discogs-EffNet; optional small head for a custom taxonomy | No (small head at most) |
| Song structure | `allin1` + Beat This! + rule-based phrase/hook logic; **fine-tune on hip-hop** | Fine-tune |
| Beat / key / chroma | Pretrained + DSP | No |
| Transition quality | Rule-based scoring → **TransitionNet** | **Yes — flagship** |
| Highlight detection | Heuristic `q(s)` → learned highlight model from listening data | Later |
| Next track / sequencing | Combinatorial optimization over learned edge costs (RL only as research) | No |
| Vibe prompt → constraints | CLAP + an LLM (e.g. Claude) for parameters and lyrical-theme reasoning | No (API) |
| Mixing | DSP: Rubber Band R3, Spotify `pedalboard`, `pyloudnorm` | No |

---

## 11. TransitionNet: the model worth building

**Task:** given A's last 8–16 bars and B's first 8–16 bars *as they would overlap after alignment*, plus technique
and genre, predict "would a DJ do this, and does it sound good?"

- **Input:** bar-level tokens — frozen MERT/MAEST embeddings per stem per bar + beat-synchronous chroma + energy +
  vocal activity; two sequences + technique embedding + genre embedding.
- **Architecture:** small transformer (~2–10M params) on precomputed, frozen embeddings — trains comfortably on 6 GB.
- **Training data:**
  1. **Self-supervised (free, unlimited):** inside any song, phrase n → phrase n+1 is a perfect transition.
     Negatives by corruption: fractional-beat shift, semitone transposition, tempo mismatch, overlaid second vocal.
  2. **Real DJ mixes:** mix-to-track subsequence alignment (Kim et al., ISMIR 2020) recovers real cue points, tempo
     changes and EQ curves. Positives = real transitions, negatives = random pairs. Mind tracklist-site terms.
  3. **User feedback:** transition ratings, set-editor edits, skips right after a transition.
- **Uses:** rerank candidates (8.4), judge rendered audio, later predict parameters (cue offset, blend length, EQ curve).

---

## 12. MixScript & rendering

```json
{
  "version": 1,
  "tracks": [{"id": "t1", "ref": "musicbrainz:..."}, {"id": "t2", "ref": "musicbrainz:..."}],
  "timeline": [
    {"track": "t1", "region": [32.4, 118.9], "at": 0.0, "stretch": 1.0},
    {"track": "t2", "stems": ["drums"], "region": [12.0, 27.1], "at": 103.8, "stretch": 1.04,
     "gain": [[0, "-inf"], [4, 0]], "transition": "stem_swap"},
    {"track": "t2", "region": [27.1, 160.0], "at": 118.9, "stretch": 1.04,
     "eq": {"low": [[0, -26], [1, 0]]}}
  ]
}
```

- **Server renderer:** Rubber Band R3 (time-stretch / pitch-shift) + `pedalboard` (3-band isolator EQ, filters, delay,
  reverb) + loudness normalization + limiter → HLS chunks so playback starts before the full render finishes.
- **Browser renderer:** Web Audio API plays the same MixScript, enabling instant edits in the set editor.
- **Sharing:** a MixScript contains no audio; recipients render it from their own copies.

---

## 13. Hardware budget (RTX 2060, 6 GB)

**Batch by stage, not by track.** Run the whole batch through separation, unload, then beats/structure, and so on.
Loading five models per track would run out of VRAM and thrash. The analysis-worker is **one GPU worker with a
model-swapping scheduler**, not a pool of parallel GPU services.

| Model | Approx. VRAM (fp16 / chunked) |
|---|---|
| HTDemucs | 2–3 GB |
| `allin1` | ~2–3 GB (includes Demucs) |
| Beat This! | < 1 GB |
| MAEST / Discogs-EffNet | ~1 GB |
| CLAP | ~1 GB |
| WhisperX `large-v3-turbo` (int8) | ~3–4 GB |

- **CPU offload:** key detection and Essentia classifier heads run on CPU.
- **Training:** TransitionNet trains on embeddings precomputed to disk. `allin1` fine-tuning uses small batches,
  fp16 and gradient accumulation. (Turing supports fp16, not bf16.)
- **Out of scope locally:** training large models from scratch and generative audio — cloud GPUs in phase 4 if needed.
- **Throughput:** ~30–60 s GPU per track → 3000 tracks ≈ 1–2 days one-time, resumable. New tracks take seconds.

---

## 14. Deployment: personal now, publishable later

**Now (author + one trusted friend)**
- Each person runs their **own DJeify node** on music they own. Streaming one person's files to another is a legal
  gray area even between two people; separate nodes keep it clean.
- If the friend uses the author's machine instead, access it over a private network (e.g. Tailscale) with the friend
  adding their own music.
- One Spotify developer app (development mode) with both users on the allowlist.

**Publishable shape (later)**
- **Local node** — audio, analysis and rendering stay on each user's machine (desktop app or Docker).
- **Optional cloud hub** — accounts, Spotify import & matching, MixScript sharing, opt-in feedback for training better models.
- **No copyrighted audio ever touches project servers.**

**Open-source hygiene from the start**
- Apache-2.0 or MIT for code.
- Audit each model's license before depending on it: some Essentia/MTG models are **CC BY-NC-SA** (fine for personal
  use; blocks commercial use).
- No audio files in the repository.

---

## 15. Tech stack & repo layout

- **Python 3.12 + FastAPI** for services (the audio/ML ecosystem is in Python); optional TypeScript BFF.
- **Postgres + pgvector** (→ Qdrant if needed), **MinIO**, **Redis Streams or RabbitMQ** (Temporal later for durable pipelines).
- **Docker Compose** + NVIDIA Container Toolkit (works on WSL2); OpenTelemetry, Prometheus, Grafana.
- **Frontend:** React / Next.js, wavesurfer.js (waveforms + segments), Web Audio player.
- **Contracts:** shared Pydantic schemas → JSON Schema / OpenAPI; CloudEvents for events.

```
DJeify/
  services/   api-gateway, library, ingest, analysis-worker, track-knowledge,
              transition-engine, set-planner, renderer
  libs/       djeify-schemas (TrackProfile, MixScript, ...), djeify-dsp, djeify-features
  models/     transition-net/, structure-finetune/, highlight/
  research/   notebooks, evaluation, listening tests
  web/        frontend
  deploy/     docker-compose, k8s (later)
  docs/       architecture, ADRs
```

---

## 16. Roadmap

1. **Phase 0 — research spike (most important).** Notebooks only. Analyze ~50 tracks (hip-hop plus a few other genres)
   with Demucs, `allin1`, Beat This!, Essentia and WhisperX; visualize. Hand-code three techniques (cut on the 1,
   quick bass-swap blend, echo-out); render a 20-minute mix and **listen**. If it beats Spotify Mix, the idea is proven
   before any infrastructure exists.
2. **Phase 1 — MVP.** Local library ingest → analysis worker → rule-based transition engine → beam-search planner →
   server render → web player. Multi-user (two accounts).
3. **Phase 2.** Spotify import & matching, stem transitions, energy arcs, vibe prompts, set editor, genre-pair priors,
   `allin1` hip-hop fine-tune.
4. **Phase 3.** TransitionNet, feedback loop, render-and-judge, evaluation harness (objective metrics + blind A/B,
   hip-hop gate).
5. **Phase 4.** Live mode, mashups, cloud GPUs, local-node + cloud-hub split for public release, partner streaming APIs.

---

## 17. Risks & open questions

- **Legal / catalog access** — the biggest risk; mitigated by the local-first design.
- **Beat tracking on hip-hop** — drumless intros, swing, live drift. Mitigations: tempo curves, confidence scores,
  fallback to cut-style transitions when the grid is unreliable.
- **Subjective quality** — build the evaluation harness early: beat error, key-clash rate, vocal-overlap seconds,
  loudness jumps, plus blind A/B listening tests per genre.
- **EDM-heavy training data** — counter with self-supervised hip-hop data and genre conditioning (section 9).
- **Open questions**
  - Default set length and excerpt length per mix style?
  - Hosted renderer vs browser renderer as the default player?
  - Which job queue (Redis Streams vs RabbitMQ) — decide in phase 1 via an ADR.

---

## 18. References

- Foscarin, Schlüter, Widmer — *Beat This! Accurate beat tracking without DBN postprocessing* (ISMIR 2024).
- Kim, Nam — *All-In-One Metrical and Functional Structure Analysis with Neighborhood Attentions on Demixed Audio* (2023) — `allin1`.
- Défossez et al. — *Hybrid Transformers for Music Source Separation* (HTDemucs).
- Lu et al. — *Music Source Separation with Band-Split RoPE Transformer* (BS-RoFormer).
- Alonso-Jiménez et al. — *Efficient Supervised Training of Audio Transformers for Music Representation Learning* (MAEST); Essentia / Discogs-EffNet models.
- Li et al. — *MERT: Acoustic Music Understanding Model with Large-Scale Self-supervised Training*.
- Wu et al. — *Large-scale Contrastive Language-Audio Pretraining* (LAION-CLAP).
- Bain et al. — *WhisperX: Time-Accurate Speech Transcription of Long-Form Audio*.
- Bernardes et al. — *A multi-level tonal interval space for modelling pitch relatedness and musical consonance* (TIV); harmonic mixing work using TIV.
- Kim, Choi, Sacks, Yang, Nam — *A Computational Analysis of Real-World DJ Mixes using Mix-To-Track Subsequence Alignment* (ISMIR 2020).
- Rubber Band Library (R3 engine); Spotify `pedalboard`; `pyloudnorm`; Google OR-Tools; pgvector.
