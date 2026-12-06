"""Analysis stages. Each stage runs over the whole batch with one model loaded at a time
(6 GB VRAM budget), and skips tracks whose output is already cached."""

from pathlib import Path

import librosa
import numpy as np

from .common import (
    CACHE,
    SR,
    STEMS,
    cache_path,
    free_gpu,
    has_stems,
    load_json,
    load_stems,
    save_json,
    stem_path,
    timed,
    todo,
)
from .sections import refine

MAEST_NAME = "mtg-upf/discogs-maest-30s-pw-129e-519l"
MAEST_REVISION = "6c35f32a350f74351870937d5ae0bae1d898d1df"  # pinned: model ships remote code
WHISPER_MODEL = "large-v3-turbo"


# --------------------------------------------------------------------------- GPU stages


def run_structure(tracks: list[Path], force: bool) -> None:
    """allin1: HTDemucs stems + beats/downbeats + functional section labels."""
    pending = [t for t in tracks if force or not cache_path("allin1", t).exists() or not has_stems(t)]
    if not pending:
        return
    import allin1

    with timed(f"structure (allin1) on {len(pending)} tracks"):
        allin1.analyze(
            pending,
            out_dir=CACHE / "allin1",
            demix_dir=CACHE / "demix",
            spec_dir=CACHE / "spec",
            keep_byproducts=True,
            overwrite=True,
            multiprocess=False,
        )
    free_gpu()


def run_beats(tracks: list[Path], force: bool) -> None:
    """Beat This!: independent beat/downbeat estimate, used to measure grid confidence."""
    pending = todo("beatthis", tracks, force)
    if not pending:
        return
    from beat_this.inference import Audio2Beats

    with timed(f"beats (Beat This!) on {len(pending)} tracks"):
        a2b = Audio2Beats(checkpoint_path="final0", device="cuda", dbn=False)
        for t in pending:
            y, sr = librosa.load(t, sr=22050, mono=True)
            beats, downbeats = a2b(y, sr)
            save_json(cache_path("beatthis", t), {"beats": beats.tolist(), "downbeats": downbeats.tolist()})
        del a2b
    free_gpu()


def run_genre(tracks: list[Path], force: bool) -> None:
    """MAEST (Discogs, 519 styles): mean sigmoid over 30 s windows (15 s hop)."""
    pending = todo("genre", tracks, force)
    if not pending:
        return
    import torch
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

    with timed(f"genre (MAEST) on {len(pending)} tracks"):
        fe = AutoFeatureExtractor.from_pretrained(MAEST_NAME, revision=MAEST_REVISION, trust_remote_code=True)
        model = AutoModelForAudioClassification.from_pretrained(
            MAEST_NAME, revision=MAEST_REVISION, trust_remote_code=True
        )
        model = model.cuda().eval()
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        win, hop = 30 * 16000, 15 * 16000
        for t in pending:
            y, _ = librosa.load(t, sr=16000, mono=True)
            starts = list(range(0, max(len(y) - win, 0) + 1, hop)) or [0]
            chunks = [y[s : s + win] for s in starts]
            probs = []
            for i in range(0, len(chunks), 8):
                x = fe(chunks[i : i + 8], sampling_rate=16000, return_tensors="pt")
                with torch.no_grad():
                    logits = model(**{k: v.cuda() for k, v in x.items()}).logits
                probs.append(torch.sigmoid(logits).float().cpu().numpy())
            p = np.concatenate(probs).mean(0)
            np.save(cache_path("genre", t, ".npy"), p.astype(np.float32))
            top = np.argsort(-p)[:10]
            parents: dict[str, float] = {}
            for i, v in enumerate(p):
                parent = labels[i].split("---")[0]
                parents[parent] = max(parents.get(parent, 0.0), float(v))
            save_json(
                cache_path("genre", t),
                {
                    "model": f"{MAEST_NAME}@{MAEST_REVISION[:8]}",
                    "top": [[labels[i], round(float(p[i]), 4)] for i in top],
                    "parents": dict(sorted(parents.items(), key=lambda kv: -kv[1])[:5]),
                },
            )
        del model
    free_gpu()


def run_lyrics(tracks: list[Path], force: bool) -> None:
    """faster-whisper on the vocal stem, with word timestamps."""
    pending = todo("lyrics", [t for t in tracks if has_stems(t)], force)
    if not pending:
        return
    import soundfile as sf
    from faster_whisper import WhisperModel

    with timed(f"lyrics (Whisper {WHISPER_MODEL}) on {len(pending)} tracks"):
        wm = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="int8_float16")
        for t in pending:
            v, sr = sf.read(stem_path(t, "vocals"), dtype="float32", always_2d=True)
            v16 = librosa.resample(v.mean(1), orig_sr=sr, target_sr=16000)
            segments, info = wm.transcribe(
                v16, word_timestamps=True, vad_filter=True, condition_on_previous_text=False
            )
            segs = [
                {
                    "start": round(s.start, 2),
                    "end": round(s.end, 2),
                    "text": s.text.strip(),
                    "words": [[round(w.start, 2), round(w.end, 2), w.word.strip(), round(w.probability, 3)] for w in s.words or []],
                }
                for s in segments
            ]
            save_json(
                cache_path("lyrics", t),
                {"model": WHISPER_MODEL, "language": info.language, "language_prob": round(info.language_probability, 3), "segments": segs},
            )
        del wm
    free_gpu()


# --------------------------------------------------------------------------- CPU stages


def _interval_rms_db(x: np.ndarray, edges_samples: np.ndarray) -> np.ndarray:
    """RMS in dBFS of x over [edges[i], edges[i+1]) for each i."""
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    e = np.clip(edges_samples, 0, len(x))
    n = np.maximum(e[1:] - e[:-1], 1)
    ms = (c[e[1:]] - c[e[:-1]]) / n
    return 10 * np.log10(ms + 1e-10)


def run_features(tracks: list[Path], force: bool) -> None:
    """Per-beat stem energies, vocal activity, beat-synchronous chroma, key, loudness."""
    pending = [t for t in todo("features", tracks, force, ".npz") if has_stems(t) and cache_path("allin1", t).exists()]
    if not pending:
        return
    import essentia.standard as es
    import pyloudnorm as pyln

    with timed(f"features on {len(pending)} tracks"):
        for t in pending:
            a1 = load_json(cache_path("allin1", t))
            stems = load_stems(t)
            mix = sum(stems.values())
            duration = len(mix) / SR
            beats = np.asarray(a1["beats"], dtype=np.float64)
            # The last beat lasts one typical beat, not until the end of the file.
            ibi = float(np.median(np.diff(beats))) if len(beats) > 1 else 0.5
            edges = np.append(beats, min(duration, beats[-1] + ibi) if len(beats) else duration)
            edges_s = np.round(edges * SR).astype(np.int64)

            rms = {s: _interval_rms_db(stems[s], edges_s) for s in STEMS}
            rms["mix"] = _interval_rms_db(mix, edges_s)

            # Vocal activity (energy): loud relative to this track's own vocal level.
            # Catches ad-libs and sung parts Whisper may skip; demucs bleed sits ~20 dB down.
            vdb = rms["vocals"]
            vocal_active = vdb > max(np.percentile(vdb, 95) - 14, -50)

            # Lyric activity (Whisper words overlapping the beat interval).
            lyric_active = np.zeros(len(beats), dtype=bool)
            lyr_p = cache_path("lyrics", t)
            if lyr_p.exists():
                for seg in load_json(lyr_p)["segments"]:
                    for w0, w1, _, _ in seg["words"]:
                        lyric_active[(edges[1:] > w0) & (edges[:-1] < w1)] = True

            # Harmony from bass + other (no drums, no vocals).
            harm = stems["bass"] + stems["other"]
            key, scale, strength = es.KeyExtractor(profileType="bgate", sampleRate=SR)(harm.astype(np.float32))
            h22 = librosa.resample(harm, orig_sr=SR, target_sr=22050)
            hop = 512
            chroma = librosa.feature.chroma_cqt(y=h22, sr=22050, hop_length=hop)
            frames = librosa.time_to_frames(edges, sr=22050, hop_length=hop)
            chroma_beats = np.stack(
                [chroma[:, a : max(b, a + 1)].mean(1) for a, b in zip(frames[:-1], frames[1:])]
            ) if len(beats) else np.zeros((0, 12))

            lufs = pyln.Meter(SR).integrated_loudness(mix.astype(np.float64))

            np.savez_compressed(
                cache_path("features", t, ".npz"),
                beats=beats,
                beat_ends=edges[1:],
                vocal_active=vocal_active,
                lyric_active=lyric_active,
                chroma=chroma_beats.astype(np.float32),
                **{f"rms_{k}": v.astype(np.float32) for k, v in rms.items()},
            )
            save_json(
                cache_path("features", t),
                {
                    "duration": round(duration, 2),
                    "lufs_mono": round(float(lufs), 2),
                    "key": f"{key} {scale}",
                    "key_strength": round(float(strength), 3),
                },
            )


MOOD_URL = "https://essentia.upf.edu/models"
MOOD_HEADS = {  # name → (Essentia model, index of the class we keep)
    "happy": ("mood_happy", 0), "sad": ("mood_sad", 1), "aggressive": ("mood_aggressive", 0),
    "relaxed": ("mood_relaxed", 1), "party": ("mood_party", 1), "dark": ("timbre", 1),
}


def _model(rel: str) -> str:
    p = CACHE / "models" / Path(rel).name
    if not p.exists():
        import urllib.request

        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{MOOD_URL}/{rel}", p)
    return str(p)


def run_mood(tracks: list[Path], force: bool) -> None:
    """Essentia mood classifiers (ONNX, Discogs-EffNet embeddings), one prediction per ~1 s window.

    The planner averages them over the part of the song that plays, to compare songs' vibe."""
    pending = todo("mood", tracks, force, ".npz")
    if not pending:
        return
    import essentia.standard as es
    import onnxruntime as ort

    cpu = {"providers": ["CPUExecutionProvider"]}
    with timed(f"mood (Essentia EffNet heads) on {len(pending)} tracks"):
        emb = ort.InferenceSession(_model("feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.onnx"), **cpu)
        heads = {k: (ort.InferenceSession(_model(f"classification-heads/{m}/{m}-discogs-effnet-1.onnx"), **cpu), i)
                 for k, (m, i) in MOOD_HEADS.items()}
        mel = es.TensorflowInputMusiCNN()
        for t in pending:
            y, _ = librosa.load(t, sr=16000, mono=True)
            frames = np.array([mel(f) for f in es.FrameGenerator(y.astype(np.float32), frameSize=512, hopSize=256,
                                                                 startFromZero=True)])
            starts = np.arange(0, len(frames) - 128, 62)
            patches = np.stack([frames[i : i + 128] for i in starts]).astype(np.float32)
            E = np.concatenate([emb.run(None, {emb.get_inputs()[0].name: patches[i : i + 64]})[1]
                                for i in range(0, len(patches), 64)])
            out = {k: h.run(None, {h.get_inputs()[0].name: E})[0][:, i] for k, (h, i) in heads.items()}
            times = (starts + 64) * 256 / 16000  # patch centres, s
            np.savez_compressed(cache_path("mood", t, ".npz"), times=times.astype(np.float32),
                                **{k: v.astype(np.float32) for k, v in out.items()})


# --------------------------------------------------------------------------- profile


def _beat_f_measure(ref: np.ndarray, est: np.ndarray, tol: float = 0.07) -> float:
    if len(ref) == 0 or len(est) == 0:
        return 0.0
    hit_ref = np.min(np.abs(ref[:, None] - est[None, :]), axis=1) <= tol
    hit_est = np.min(np.abs(est[:, None] - ref[None, :]), axis=1) <= tol
    p, r = hit_est.mean(), hit_ref.mean()
    return float(2 * p * r / (p + r)) if p + r else 0.0


def build_profiles(tracks: list[Path], force: bool) -> None:
    """Merge all stage outputs into one TrackProfile JSON per track."""
    for t in tracks:
        needed = [cache_path("allin1", t), cache_path("features", t), cache_path("features", t, ".npz")]
        if not all(p.exists() for p in needed):
            print(f"    skip profile (missing stages): {t.name}")
            continue
        a1 = load_json(cache_path("allin1", t))
        feat = load_json(cache_path("features", t))
        npz = np.load(cache_path("features", t, ".npz"))
        genre = load_json(cache_path("genre", t)) if cache_path("genre", t).exists() else None
        lyr = load_json(cache_path("lyrics", t)) if cache_path("lyrics", t).exists() else None
        bt = load_json(cache_path("beatthis", t)) if cache_path("beatthis", t).exists() else None

        beats = npz["beats"]
        downbeats = np.asarray(a1["downbeats"])

        words = [w for seg_ in lyr["segments"] for w in seg_["words"]] if lyr else []
        segments, beat_drops = refine(a1["segments"], beats, downbeats, npz, words, feat["duration"])
        segments_raw = [
            {"start": s["start"], "end": s["end"], "label": s["label"],
             "bars": int(((downbeats >= s["start"]) & (downbeats < s["end"])).sum())}
            for s in a1["segments"]
        ]

        ibi = np.diff(beats)
        profile = {
            "track": t.stem,
            "path": str(t),
            "duration": feat["duration"],
            "bpm": a1["bpm"],
            "bpm_median_ibi": round(float(60 / np.median(ibi)), 1) if len(ibi) else None,
            "tempo_stability": round(float(np.std(ibi) / np.mean(ibi)), 3) if len(ibi) else None,
            "key": feat["key"],
            "key_strength": feat["key_strength"],
            "lufs_mono": feat["lufs_mono"],
            "n_beats": int(len(beats)),
            "n_bars": int(len(downbeats)),
            "beat_agreement_f": round(_beat_f_measure(beats, np.asarray(bt["beats"])), 3) if bt else None,
            "downbeat_agreement_f": round(_beat_f_measure(downbeats, np.asarray(bt["downbeats"])), 3) if bt else None,
            "vocal_ratio": round(float(npz["vocal_active"].mean()), 2) if len(beats) else None,
            "lyric_ratio": round(float(npz["lyric_active"].mean()), 2) if len(beats) else None,
            "genre_top": genre["top"][:5] if genre else None,
            "genre_parents": genre["parents"] if genre else None,
            "language": lyr["language"] if lyr else None,
            "segments": segments,
            "beat_drops": beat_drops,
            "segments_raw": segments_raw,
        }
        save_json(CACHE / "profiles" / f"{t.stem}.json", profile)
