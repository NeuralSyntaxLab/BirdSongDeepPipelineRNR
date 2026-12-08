"""
Builds the labelled manifest for the CosFace task from the lab annotation JSONs
({day: [{file_name, human_verified, segments: [[onset_s, offset_s, label], ...]}, ...]}).

Labels are namespaced per bird ("RO:13"), since label ids are not shared between birds. Labels with fewer
than min_count training syllables are kept in the segment table with class -1 (ignored by the loss).

Writes, next to save_dir:
  manifest.csv   one row per song: audio_file, audio_duration, native_sr, bird, split (embed.py compatible)
  segments.csv   one row per segment, indexed (file_id, row_id): audio_file, audio_duration, bird, split,
                 onset_s, offset_s, label (class id 1..K, 0 is background, -1 ignored), label_name
  classes.json   class id -> "bird:label"

The dataset section of a run JSON (see configs/runs/cosface_*.json):

    "dataset": {
        "data_root": "/home/labs/yardenc/vak/data",
        "audio_glob": "**/wav/*.wav",          # where the annotated wavs live under <data_root>/<bird>
        "human_verified_only": true,
        "min_count": 20,
        "exclude_labels": [],                   # raw labels dropped everywhere (e.g. noise)
        "val_fraction": 0.1,                    # held-out songs per bird
        "seed": 0,
        "birds": {
            "RO":   {"annotations": [".../RO_annotation_RO_merged_2310.json"], "max_files": null},
            "LR06": {"annotations": [".../LR06_annotation_LR06_Ofek_oct26.json"]}
        }
    }
"""

import concurrent.futures
import json
import random
from pathlib import Path

import pandas as pd

from ssl_manifest import _info

DEFAULT_AUDIO_GLOB = "**/wav/*.wav"


def _load_songs(paths, verified_only):
    songs = {}
    for p in paths:
        for entries in json.load(open(p)).values():
            for e in entries:
                if e['segments'] and (e.get('human_verified') or not verified_only):
                    songs[e['file_name']] = e['segments']
    return songs


def build_labeled_manifest(dataset_cfg: dict, save_dir, log=print) -> dict:
    root = Path(dataset_cfg["data_root"])
    default_glob = dataset_cfg.get("audio_glob", DEFAULT_AUDIO_GLOB)
    verified_only = dataset_cfg.get("human_verified_only", True)
    min_count = int(dataset_cfg.get("min_count", 20))
    excl = {str(l) for l in dataset_cfg.get("exclude_labels", [])}
    val_fraction = float(dataset_cfg.get("val_fraction", 0.1))
    rng = random.Random(dataset_cfg.get("seed", 0))

    rows = []
    for bird, bcfg in dataset_cfg["birds"].items():
        songs = _load_songs(bcfg["annotations"], verified_only)
        bird_dir = root / bcfg.get("dir", bird)
        audio = {}
        for f in bird_dir.glob(bcfg.get("audio_glob", default_glob)):
            if not f.name.startswith("._"):
                audio.setdefault(f.name, f.as_posix())
        names = sorted(n for n in songs if n in audio)
        n_missing = len(songs) - len(names)
        if bcfg.get("max_files") and len(names) > bcfg["max_files"]:
            names = sorted(rng.sample(names, int(bcfg["max_files"])))
        if not names:
            raise ValueError(f"No annotated songs with audio for bird {bird} under {bird_dir}")
        n_val = max(1, int(round(len(names) * val_fraction))) if val_fraction > 0 and len(names) > 1 else 0
        val = set(rng.sample(names, n_val))
        log(f"[DATA] {bird}: {len(songs)} annotated songs, {n_missing} without audio, {len(names)} used "
            f"({len(names) - n_val} train / {n_val} val)")
        for n in names:
            for on, off, label in (s[:3] for s in songs[n]):  # a 4th field (model confidence) may follow
                if str(label) in excl or off <= on:
                    continue
                rows.append(dict(audio_file=audio[n], bird=bird, split="val" if n in val else "train",
                                 onset_s=float(on), offset_s=float(off), label_name=f"{bird}:{label}"))

    df = pd.DataFrame(rows)
    meta = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        for path, dur, sr in ex.map(_info, df.audio_file.unique()):
            if dur is not None:
                meta[path] = (dur, sr)
    df = df[df.audio_file.isin(meta)].copy()
    df["audio_duration"] = df.audio_file.map(lambda p: meta[p][0])
    df["native_sr"] = df.audio_file.map(lambda p: meta[p][1])

    counts = df[df.split == "train"].label_name.value_counts()
    classes = sorted(counts[counts >= min_count].index, key=lambda s: (s.split(":")[0], -counts[s]))
    class_id = {c: i + 1 for i, c in enumerate(classes)}  # 0 = background
    df["label"] = df.label_name.map(class_id).fillna(-1).astype(int)
    rare = sorted(set(df.label_name) - set(classes))
    if rare:
        log(f"[DATA] {len(rare)} labels below min_count={min_count} are ignored: {', '.join(rare)}")
    log(f"[DATA] {len(classes)} syllable classes, {len(df)} segments "
        f"({(df.label > 0).sum()} used) in {df.audio_file.nunique()} songs")

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    df = df.sort_values(["audio_file", "onset_s"]).reset_index(drop=True)
    df["file_id"] = pd.factorize(df.audio_file)[0]
    df["row_id"] = df.index
    df.set_index(["file_id", "row_id"]).to_csv(save_dir / "segments.csv")
    files = df.drop_duplicates("audio_file")[["audio_file", "audio_duration", "native_sr", "bird", "split"]]
    files.to_csv(save_dir / "manifest.csv", index=False)
    json.dump({i: c for c, i in class_id.items()}, open(save_dir / "classes.json", "w"), indent=2)

    summary = files.groupby(["bird", "split"]).audio_duration.agg(["count", "sum"])
    summary["sum"] = (summary["sum"] / 60).round(1)
    log("[DATA] songs per split (count, minutes):\n" + summary.rename(columns={"sum": "minutes"}).to_string())
    return dict(segments=str(save_dir / "segments.csv"), num_classes=len(classes) + 1, classes=class_id)
