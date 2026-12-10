# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#   "faster-whisper==1.2.1",
#   "imageio-ffmpeg==0.6.0",
#   "nltk==3.9.2",
#   "scikit-learn==1.7.2",
# ]
# ///
"""Evaluate three signals and their fusion on manually annotated videos."""
import argparse
import hashlib
import itertools
import json
import platform
import re
import subprocess
from pathlib import Path
from time import perf_counter

import imageio_ffmpeg
import numpy as np
from faster_whisper import WhisperModel
from huggingface_hub import snapshot_download
from nltk.stem.snowball import RussianStemmer
from sklearn.feature_extraction.text import TfidfVectorizer


ROOT = Path(__file__).resolve().parent
VIDEO_DIR = ROOT / "annotation" / "video"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
MODEL = "Systran/faster-whisper-base"
REVISION = "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66"
DURATION = 240
STEP = 5
K = 3
STRATEGIES = ("uniform", "text", "audio", "visual", "fusion", "text_audio", "text_visual", "audio_visual")
STEMMER = RussianStemmer()
STOP = set("и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было вот от меня еще нет о из ему теперь когда даже ну тогда ли тут где есть надо мы они для это этой этот эти этот если более или при очень чем тоже которые который свой такой чтобы уже может их без один было через такой".split())


def decode(path, args):
    command = [FFMPEG, "-hide_banner", "-loglevel", "error", "-threads", "1",
               "-filter_threads", "1", "-i", str(path), *args, "pipe:1"]
    return subprocess.run(command, capture_output=True, check=True).stdout


def wave(path):
    raw = decode(path, ["-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "f32le"])
    return np.frombuffer(raw, dtype="<f4")


def speech_words(data, model):
    segments, info = model.transcribe(data, beam_size=1, word_timestamps=True, vad_filter=True)
    words = []
    for segment in segments:
        for word in segment.words or ():
            words.append({"start": word.start, "end": word.end, "word": word.word})
    return words, (info.language, info.language_probability)


def tokens(value):
    return [STEMMER.stem(word) for word in re.findall("[а-яё]{3,}", value.lower()) if word not in STOP]


def text_scores(words, windows):
    matrix = TfidfVectorizer(tokenizer=tokens, token_pattern=None, sublinear_tf=True)
    recording = " ".join(row["word"] for row in words)
    if not tokens(recording):
        return np.zeros(len(windows))
    docs = [
        " ".join(row["word"] for row in words if start <= (row["start"] + row["end"]) / 2 < end)
        for start, end in windows
    ]
    doc_matrix = matrix.fit_transform(docs + [recording])
    return (doc_matrix[:-1] @ doc_matrix[-1].T).toarray().ravel()


def audio_features(data):
    usable = data[: len(data) // 400 * 400].reshape(-1, 400)
    rms = np.sqrt(np.mean(np.square(usable), axis=1))
    return np.maximum(-75.0, 20 * np.log10(np.maximum(rms, 1e-8)))


def visual_features(path):
    raw = decode(path, ["-map", "0:v:0", "-an", "-vf", "fps=2,scale=112:64",
                        "-pix_fmt", "gray", "-f", "rawvideo", "-c:v", "rawvideo", "-threads", "1"])
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 112 * 64).astype(np.int16)
    return np.mean(np.abs(np.diff(frames, axis=0)), axis=1) / 255.0


def percentile_ranks(values):
    values = np.asarray(values)
    ranks = [((values < val).sum() + 0.5 * (values == val).sum()) / len(values) for val in values]
    return np.asarray(ranks)


def audio_scores(level, windows):
    slices = [level[start * 40:end * 40] for start, end in windows]
    median = percentile_ranks([np.median(part) for part in slices])
    dynamics = percentile_ranks([np.quantile(np.abs(np.diff(part)), 0.9) for part in slices])
    return (median + dynamics) / 2


def visual_scores(changes, windows):
    slices = [changes[start * 2:end * 2 - 1] for start, end in windows]
    typical = percentile_ranks([np.median(part) for part in slices])
    peak = percentile_ranks([np.quantile(part, 0.9) for part in slices])
    return (typical + peak) / 2


def rank_windows(windows, scores):
    order = sorted(range(len(windows)), key=lambda index: (-scores[index], windows[index][0]))
    selected = []
    for idx in order:
        start, end = windows[idx]
        if all(min(end, b) <= max(start, a) for a, b in selected):
            selected.append((start, end))
        if len(selected) == K:
            break
    if len(selected) != K:
        raise ValueError(f"Could not select {K} windows")
    return selected


def make_predictions(duration, words, levels, changes):
    windows = [(start, start + duration) for start in range(0, DURATION - duration + 1, STEP)]
    timings = {}
    scores = {}
    for name, run in (("text", lambda: text_scores(words, windows)),
                      ("audio", lambda: audio_scores(levels, windows)),
                      ("visual", lambda: visual_scores(changes, windows))):
        start = perf_counter()
        scores[name] = percentile_ranks(run())
        timings[name] = perf_counter() - start
    uniform = [(center - duration // 2, center - duration // 2 + duration) for center in (40, 120, 200)]
    predictions = {"uniform": uniform}
    traces = {}
    for name in STRATEGIES[1:]:
        started = perf_counter()
        modalities = ("text", "audio", "visual") if name == "fusion" else name.split("_")
        score = np.mean([scores[m] for m in modalities], axis=0)
        predictions[name] = rank_windows(windows, score)
        timings[name + "_rank"] = perf_counter() - started
        traces[name] = [{"start": a, "end": b, "score": float(s)}
                        for (a, b), s in zip(windows, score)]
    return predictions, timings, traces


def iou(first, second):
    a, b = first
    c, d = second
    intersection = max(0, min(b, d) - max(a, c))
    return intersection / (b - a + d - c - intersection)


def hits(predictions, gold, threshold):
    best = 0
    for truth_order in itertools.permutations(gold):
        for pred_order in itertools.combinations(predictions, min(len(gold), len(predictions))):
            best = max(best, sum(iou(p, g) >= threshold for p, g in zip(pred_order, truth_order)))
    return best


def measure(predictions, gold):
    prediction_seconds = sum(b - a for a, b in predictions)
    gold_seconds = sum(b - a for a, b in gold)
    overlap = sum(max(0, min(b, d) - max(a, c)) for a, b in predictions for c, d in gold)
    at30, at50 = (hits(predictions, gold, t) for t in (0.3, 0.5))
    return {
        "hits30": at30, "hits50": at50,
        "f1_at_30": 2 * at30 / (len(predictions) + len(gold)),
        "f1_at_50": 2 * at50 / (len(predictions) + len(gold)),
        "overlap_seconds": overlap,
        "temporal_f1": 2 * overlap / (prediction_seconds + gold_seconds),
    }


def labels():
    rows = json.loads((ROOT / "data" / "annotations.json").read_text(encoding="utf-8"))
    actual = {p.stem for p in VIDEO_DIR.glob("*.mp4")}
    if actual != {row["video_id"] for row in rows} or len(actual) != len(rows):
        raise ValueError("Annotation IDs must match input videos exactly")
    for row in rows:
        gold = sorted((item["start_s"], item["end_s"]) for item in row["intervals"])
        if not row["reviewed"] or not gold or not all(0 <= a < b <= DURATION for a, b in gold):
            raise ValueError(f"Invalid annotation on {row['video_id']}")
        if any(b > c for (_, b), (c, _) in zip(gold, gold[1:])):
            raise ValueError(f"Overlapping annotation on {row['video_id']}")
        yield row["video_id"], gold


def extract(path, model):
    start = perf_counter()
    wav = wave(path)
    after_wave = perf_counter()
    words, language = speech_words(wav, model)
    after_asr = perf_counter()
    level = audio_features(wav)
    after_audio = perf_counter()
    changes = visual_features(path)
    end = perf_counter()
    media = {"wave_decode": after_wave - start, "asr": after_asr - after_wave,
             "audio_features": after_audio - after_asr, "visual_features": end - after_audio}
    return words, language, level, changes, media


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--model-path")
    parser.add_argument("--output", type=Path, default=ROOT / "run_results.json")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least one")
    dataset = list(labels())
    model_path = args.model_path or snapshot_download(
        MODEL, revision=REVISION, allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.*"]
    )
    start = perf_counter()
    model = WhisperModel(model_path, device="cpu", compute_type="int8",
                         cpu_threads=4, num_workers=1)
    init = perf_counter() - start
    result = {"environment": {"platform": platform.platform(), "machine": platform.machine(),
                              "model": MODEL, "model_path": Path(model_path).name,
                              "init": init, "repeats": args.repeats},
              "videos": {}}
    for id_, gold in dataset:
        path = VIDEO_DIR / f"{id_}.mp4"
        item = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "gold": gold,
                "timings": [], "by_duration": {}}
        result["videos"][id_] = item
        for repetition in range(args.repeats):
            words, lang, levels, changes, media = extract(path, model)
            print(id_, repetition + 1, lang[0], len(words),
                  ", ".join(f"{key}={value:.2f}s" for key, value in media.items()), flush=True)
            for duration in ((20, 30, 40) if repetition == 0 else (30,)):
                predictions, stage, traces = make_predictions(duration, words, levels, changes)
                if repetition == 0:
                    item["by_duration"][duration] = {
                        name: {"predictions": p, **measure(p, gold)} for name, p in predictions.items()
                    }
                if duration == 30:
                    if repetition == 0:
                        item["words"] = words
                        item["language"] = lang
                        item["window_scores"] = traces
                    elif any([list(v) for v in expected] != [list(v) for v in predictions[name]]
                             for name, expected in ((n, data["predictions"]) for n, data in
                                                    item["by_duration"][30].items())):
                        raise ValueError(f"Non-deterministic predictions on {id_}")
                    item["timings"].append(media | stage)
        result["videos"][id_] = item
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
