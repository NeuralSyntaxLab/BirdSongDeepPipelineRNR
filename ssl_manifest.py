"""
Builds the unlabeled-audio manifest used for SSL pretraining from a lab data tree such as
/home/labs/yardenc/vak/data/<bird>/<day>/chop_data/wav/*.wav

The manifest is a CSV with columns: audio_file, audio_duration, native_sr, bird, split
('train' or 'val'), indexed by (file_id, row_id) like the other curated dataframes.

The dataset section of a run JSON (see configs/runs/*.json) drives it:

    "dataset": {
        "data_root": "/home/labs/yardenc/vak/data",
        "include_glob": "**/chop_data/wav/*.wav",      # default pattern for every bird
        "exclude_patterns": ["/._", "no_song"],        # substrings; matching paths are dropped
        "min_duration_s": 1.0,
        "val_fraction": 0.05,                          # held-out files for reconstruction loss
        "seed": 0,
        "birds": {
            "RO":     {"max_files": 50},
            "LY10RB": {"max_files": 50, "include_glob": "**/chop_data/wav/*.wav"}
        }
    }

Run standalone:  python ssl_manifest.py -c configs/runs/ssl_mae_tiny_2birds.json -o manifest.csv
"""

import argparse
import concurrent.futures
import json
import random
from pathlib import Path

import pandas as pd
import soundfile as sf

DEFAULT_GLOB = "**/chop_data/wav/*.wav"
DEFAULT_EXCLUDE = ("/._", "no_song")


def _find_files(bird_dir: Path, pattern: str, exclude) -> list:
    files = []
    for p in bird_dir.glob(pattern):
        s = p.as_posix()
        if p.is_file() and not any(e in s for e in exclude):
            files.append(s)
    return sorted(files)


def _info(path: str):
    try:
        info = sf.info(path)
        return path, info.frames / info.samplerate, info.samplerate
    except Exception as e:
        print(f"[WARN] unreadable file skipped: {path} ({e})")
        return path, None, None


def build_ssl_manifest(dataset_cfg: dict, save_path, log=print) -> pd.DataFrame:
    root = Path(dataset_cfg["data_root"])
    default_glob = dataset_cfg.get("include_glob", DEFAULT_GLOB)
    exclude = tuple(dataset_cfg.get("exclude_patterns", DEFAULT_EXCLUDE))
    min_dur = float(dataset_cfg.get("min_duration_s", 0.0))
    val_fraction = float(dataset_cfg.get("val_fraction", 0.0))
    rng = random.Random(dataset_cfg.get("seed", 0))

    rows = []
    for bird, bcfg in dataset_cfg["birds"].items():
        bcfg = bcfg or {}
        bird_dir = root / bcfg.get("dir", bird)
        pattern = bcfg.get("include_glob", default_glob)
        files = _find_files(bird_dir, pattern, exclude)
        n_found = len(files)
        max_files = bcfg.get("max_files")
        if max_files is not None and len(files) > max_files:
            files = sorted(rng.sample(files, int(max_files)))
        if not files:
            raise ValueError(f"No wav files for bird {bird} under {bird_dir} with pattern {pattern!r}")
        log(f"[DATA] {bird}: {n_found} files found, {len(files)} selected ({bird_dir}/{pattern})")
        rows += [{"audio_file": f, "bird": bird} for f in files]

    df = pd.DataFrame(rows)
    meta = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        for path, dur, sr in ex.map(_info, df["audio_file"]):
            if dur is not None:
                meta[path] = (dur, sr)
    df = df[df["audio_file"].isin(meta)].copy()
    df["audio_duration"] = df["audio_file"].map(lambda p: meta[p][0])
    df["native_sr"] = df["audio_file"].map(lambda p: meta[p][1])
    n_short = int((df["audio_duration"] < min_dur).sum())
    df = df[df["audio_duration"] >= min_dur]
    if n_short:
        log(f"[DATA] dropped {n_short} files shorter than {min_dur}s")

    # per-bird held-out split, so the validation loss covers every bird
    df["split"] = "train"
    if val_fraction > 0:
        for bird, g in df.groupby("bird"):
            n_val = max(1, int(round(len(g) * val_fraction)))
            if len(g) > n_val:
                val_idx = rng.sample(list(g.index), n_val)
                df.loc[val_idx, "split"] = "val"

    df = df.reset_index(drop=True)
    df["file_id"] = df.index
    df["row_id"] = df.index
    df = df.set_index(["file_id", "row_id"])

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path)

    summary = df.groupby(["bird", "split"])["audio_duration"].agg(["count", "sum"])
    summary["sum"] = (summary["sum"] / 60).round(1)
    log("[DATA] manifest summary (count, minutes):\n" + summary.rename(columns={"sum": "minutes"}).to_string())
    log(f"[DATA] manifest saved: {save_path}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build an SSL manifest CSV from a run JSON's 'dataset' section.")
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("-o", "--output", required=True)
    a = parser.parse_args()
    with open(a.config) as f:
        build_ssl_manifest(json.load(f)["dataset"], a.output)
