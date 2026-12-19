"""Interactive explorer of a trained encoder's segment embedding space.

Hover over a dot of the 2-D projection (UMAP by default) and the spectrogram of that segment pops up, with its parent
wav file name, label, onset/offset and simple acoustic features. Built for a laptop: nothing large is held in memory.

Two steps (build needs torch + the repo; view needs only numpy/pandas/matplotlib/scipy/soundfile):

  build    Embed the annotated segments with a trained run's encoder (same preprocessing and windowing as embed.py:
           only the windows that contain segments are encoded, so silence costs nothing), pool one mean embedding per
           segment, measure acoustic features (duration, peak / centroid frequency, Wiener entropy, level) and project
           to 2-D. Writes to --out-dir:
             segments.csv   one row per segment: file, onset/offset, label, acoustic features, x/y of the projection
             files.csv      the parent wav files (path, bird)
             emb.npy        (segments, D) float16 embeddings, written row by row to a memory-mapped file
             coords.npy     (segments, 2) float32 projection (NaN for segments that could not be embedded)
             info.json      checkpoint, windowing, projection settings
  project  Re-run only the 2-D projection on an existing emb.npy (other --projection / UMAP parameters).
  view     Open the interactive plot. Spectrograms are NOT stored: the hovered segment's slice of audio is read from
           its wav file on demand (a few ms), so memory stays flat whatever the number of segments. Dots can be
           relabelled: draw a lasso around them and type the new label. Segments can be broken into labelled
           sub-parts: draw a lasso and an editor window steps through the selected segments. Every change is saved at
           once to relabels.csv / splits.csv in the explorer dir and is applied again the next time the viewer opens.
  export   Write copies of the annotation JSONs with the labels and splits made in the viewer (to <explorer-dir>/
           relabeled_annotations/ by default; the original JSONs are never modified).

Memory budget (defaults): build holds one song at a time plus the projection's fit subset (<= --fit-max rows); emb.npy
lives on disk. view holds the 2-D coordinates and the segment table (~100 B per segment) and an LRU cache of the
last 128 spectrograms (~40 MB).

Examples:
  python visualization_tools/embedding_explorer.py build \
      --run-dir logs/ssl_mae/mae_patch_8birds_2026_12_08_04_10_42 \
      --annotations "/Volumes/Extreme Pro/LY10RB/LY10RB_annotation_manual_annotation_merged_0712.json" \
      --audio-root "/Volumes/Extreme Pro" --dates 2026-09-01:2026-09-07

  python visualization_tools/embedding_explorer.py view \
      logs/ssl_mae/mae_patch_8birds_2026_12_08_04_10_42/explorer/LY10RB_step12000_win1.5s_2026-09-01_to_2026-09-07

In the viewer: hover = spectrogram, click = print the segment's full path / times to the terminal,
scroll = zoom at the cursor (the toolbar's box zoom / pan work too, r = reset view),
legend click = hide / show a syllable type, right click = show only that type, a = show all,
n = next colouring (label, bird, acoustic features),
l = relabel lasso: draw around dots (every dot inside, hidden ones too), type the new label,
    enter = apply, esc = cancel; u = undo; e = export JSONs.
b = break lasso: draw around dots, a window opens for each selected segment (n = next): click a part, c = cut at the
    cursor, enter = type the part's label, d = delete the part, n / p = next / previous segment. Saved to splits.csv.

  python visualization_tools/embedding_explorer.py export <explorer-dir> [--annotations A.json ...] [--out-dir D]

Everything above can be set in one JSON file instead (see example_config.json and the README):
  python visualization_tools/embedding_explorer.py --config my_config.json
"""

import argparse
import json
import math
import os
import re
import shutil
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]

FEATURES = ['duration_ms', 'peak_freq_khz', 'centroid_khz', 'entropy', 'level_db']
FEATURE_TITLES = {'duration_ms': 'duration (ms, log)', 'peak_freq_khz': 'peak frequency (kHz)',
                  'centroid_khz': 'spectral centroid (kHz)',
                  'entropy': 'Wiener entropy (log; 0 = white noise, lower = tonal)',
                  'level_db': 'level (dB, relative)'}
DATE_RE = re.compile(r'\d{4}-\d{2}-\d{2}')
RELABELS = 'relabels.csv'  # in the explorer dir: one row per segment whose label was changed in the viewer
RELABEL_COLS = ['row', 'file_name', 'onset_s', 'offset_s', 'old_label', 'new_label']
SPLITS = 'splits.csv'  # in the explorer dir: one row per sub-part of every segment that was broken up in the viewer
SPLIT_COLS = ['row', 'file_name', 'parent_onset_s', 'parent_offset_s', 'part_idx', 'onset_s', 'offset_s', 'label',
              'deleted']


# ======================================================================================================================
# shared helpers
# ======================================================================================================================

def is_hidden(p: str) -> bool:
    """macOS resource-fork files ('._name') on exFAT drives are not audio."""
    return os.path.basename(p).startswith('._')


class AudioLocator:
    """Finds a wav file on this machine: the stored path, the path with the run's data_root swapped for --audio-root,
    then (only if those fail, built once) a basename index of every wav under --audio-root."""

    def __init__(self, audio_root=None, data_root=None):
        self.audio_root = Path(audio_root) if audio_root else None
        self.data_root = str(data_root).rstrip('/') if data_root else None
        self._index = None

    def _basename_index(self):
        if self._index is None:
            self._index = {}
            if self.audio_root is not None:
                t0 = time.time()
                print(f'indexing wav files under {self.audio_root} ...', flush=True)
                for f in self.audio_root.rglob('*.wav'):
                    if not is_hidden(f.name):
                        self._index.setdefault(f.name, str(f))
                print(f'  {len(self._index)} wav files ({time.time() - t0:.0f} s)', flush=True)
        return self._index

    def find(self, path=None, name=None):
        name = name or os.path.basename(str(path))
        cands = []
        if path:
            cands.append(str(path))
            if self.audio_root is not None and self.data_root and str(path).startswith(self.data_root):
                cands.append(str(self.audio_root) + str(path)[len(self.data_root):])
        for c in cands:
            if os.path.isfile(c):
                return c
        return self._basename_index().get(name) if self.audio_root is not None else None


def power_spectrogram(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """|STFT|^2 without the DC bin, (n_fft // 2, T): torchaudio.Spectrogram's defaults (periodic Hann, center=True,
    reflect padding), so the viewer needs no torch."""
    pad = n_fft // 2
    x = np.pad(x, pad, mode='reflect' if len(x) > pad else 'constant')
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    return (np.abs(np.fft.rfft(frames * win, axis=1)) ** 2)[:, 1:].T.astype(np.float32)


def to_db_unit(p: np.ndarray, top_db: float = 80.0) -> np.ndarray:
    """Power -> dB (top_db clamp) -> min-max to [0, 1], as every training crop is normalised."""
    s = 10 * np.log10(np.maximum(p, 1e-10))
    s = np.maximum(s, s.max() - top_db)
    return (s - s.min()) / (s.max() - s.min() + 1e-9)


# ======================================================================================================================
# build: segments -> embeddings (+ acoustic features)
# ======================================================================================================================

class WavFiles:
    """Map-style dataset of whole recordings resampled to the run's sr (module level: picklable for workers)."""

    def __init__(self, paths, sr, todo=None):
        self.paths, self.sr = paths, sr
        self.todo = list(range(len(paths))) if todo is None else list(todo)  # file indices still to embed

    def __len__(self):
        return len(self.todo)

    def __getitem__(self, k):
        import librosa
        import torch
        i = self.todo[k]
        x, _ = librosa.load(self.paths[i], sr=self.sr, mono=True, res_type='soxr_vhq')
        return i, torch.from_numpy(x)


def song_date(day_key, file_name):
    """Recording day: the annotation JSON's day key if it is a YYYY-MM-DD date, else the first date in the file name."""
    if day_key and DATE_RE.fullmatch(str(day_key)):
        return str(day_key)
    m = DATE_RE.search(str(file_name))
    return m.group() if m else None


def date_filter(specs):
    """Predicate on 'YYYY-MM-DD' strings from --dates: each spec is one day (2026-09-01) or an inclusive range
    (2026-09-01:2026-09-10; either end may be left open, e.g. :2026-09-10). No specs = every date."""
    if not specs:
        return lambda day: True
    ranges = []
    for spec in specs:
        lo, hi = spec.split(':', 1) if ':' in spec else (spec, spec)
        for d in (lo, hi):
            if d and not DATE_RE.fullmatch(d):
                raise SystemExit(f'bad --dates value {spec!r}: use YYYY-MM-DD or FROM:TO (YYYY-MM-DD:YYYY-MM-DD)')
        ranges.append((lo or '0000-00-00', hi or '9999-99-99'))
    return lambda day: isinstance(day, str) and any(lo <= day <= hi for lo, hi in ranges)


def read_annotations(paths, verified_only, exclude_labels, dates=None):
    """[(file_name, bird_guess, verified, [(on, off, label), ...], date), ...] from the lab's annotation JSONs
    ({day: [entry, ...]}), only the songs recorded on --dates, deduplicated by file name (a later JSON overrides an
    earlier one)."""
    excl = {str(l) for l in exclude_labels}
    keep_day = date_filter(dates)
    songs = {}
    for p in paths:
        bird = Path(p).stem.split('_')[0]
        for day_key, entries in json.load(open(p)).items():
            for e in entries:
                if verified_only and not e.get('human_verified', False):
                    continue
                day = song_date(day_key, e['file_name'])
                if not keep_day(day):
                    continue
                segs = [(float(s[0]), float(s[1]), str(s[2])) for s in e.get('segments', [])
                        if str(s[2]) not in excl and float(s[1]) > float(s[0])]
                if segs:
                    songs[e['file_name']] = (bird, bool(e.get('human_verified', False)), segs, day)
    return [(name, *v) for name, v in sorted(songs.items())]


def build_embeddings(a):
    import torch
    from torch.utils.data import DataLoader
    sys.path.insert(0, str(REPO))
    from embed import load_encoder, out_tag
    from data.birdsong_datasets import minmax_normalize
    from data.windowing import encode_windows, window_frames, window_info

    run_dir = Path(a.run_dir)
    cfg = json.load(open(run_dir / 'config.json'))
    ckpt_path = Path(a.checkpoint) if a.checkpoint else next(run_dir.glob('best_*.pt'))
    if a.threads:
        torch.set_num_threads(a.threads)
    from device_utils import pick_device
    a.device = pick_device(a.device)
    torch.set_grad_enabled(False)  # inference only: no autograd graphs kept
    encoder, ckpt_info = load_encoder(ckpt_path, cfg, a.device, a.features)
    sr, hop, n_fft = cfg['sr'], cfg['hop_length'], cfg['n_fft']
    frame_s = hop / sr
    core, ctx = window_frames(cfg['sample_dur'], sr, hop, a.context_s, a.legacy_window)
    win = window_info(core, ctx, a.legacy_window, frame_s)

    # ---- segments and their audio ----------------------------------------------------------------------------------
    songs = read_annotations(a.annotations, a.verified_only, a.exclude_labels, a.dates)
    if not songs:
        raise SystemExit('no annotated song with segments' + (f' on --dates {" ".join(a.dates)}' if a.dates else ''))
    data_root = cfg.get('dataset', {}).get('data_root')
    manifest = {}
    if (run_dir / 'manifest.csv').exists():
        m = pd.read_csv(run_dir / 'manifest.csv', usecols=['audio_file', 'bird'])
        manifest = {os.path.basename(f): (f, b) for f, b in zip(m.audio_file, m.bird)}
        del m
    loc = AudioLocator(a.audio_root, data_root)
    found, missing = [], []
    for name, bird, verified, segs, day in songs:
        mpath, mbird = manifest.get(name, (None, bird))
        path = loc.find(mpath, name)
        (found if path else missing).append((name, mbird if a.bird is None else a.bird, verified, segs, path, day))
    if not found:
        raise SystemExit(f'none of the {len(songs)} annotated files was found; pass --audio-root '
                         f'(the folder that replaces {data_root} on this machine)')
    if a.holdout_only:
        mm = pd.read_csv(run_dir / 'manifest.csv', usecols=['audio_file', 'split'])
        train = {os.path.basename(f) for f in mm.audio_file[mm.split == 'train']}
        found = [s for s in found if s[0] not in train]
        if not found:
            raise SystemExit('every selected song is in the run\'s train split (--holdout-only)')

    birds = sorted({s[1] for s in found})
    days = sorted({s[5] for s in found if s[5]})
    day_tag = ('_' + days[0] + (f'_to_{days[-1]}' if days[-1] != days[0] else '')) if a.dates and days else '_all'
    step = ckpt_info.get('step', 'NA')
    out = Path(a.out_dir or run_dir / 'explorer' / f"{'_'.join(birds)}_step{step}{out_tag(a, cfg)}{day_tag}")
    out.mkdir(parents=True, exist_ok=True)

    n_seg = sum(len(s[3]) for s in found)
    files = pd.DataFrame(dict(file_name=[s[0] for s in found], bird=[s[1] for s in found],
                              human_verified=[s[2] for s in found], audio_file=[s[4] for s in found],
                              date=[s[5] for s in found]))
    # one column array per field (not a dict per segment) to keep 10^6 segments cheap
    file_idx = np.repeat(np.arange(len(found), dtype=np.int32), [len(s[3]) for s in found])
    seg_idx = np.concatenate([np.arange(len(s[3]), dtype=np.int32) for s in found])
    onset = np.fromiter((g[0] for s in found for g in s[3]), np.float64, n_seg)
    offset = np.fromiter((g[1] for s in found for g in s[3]), np.float64, n_seg)
    label = pd.Categorical([g[2] for s in found for g in s[3]])
    starts = np.concatenate([[0], np.cumsum([len(s[3]) for s in found])])
    del songs

    with torch.no_grad():
        dim = encoder(torch.zeros(1, 8, cfg['input_dim'], device=a.device)).shape[-1]
    # ---- resume: emb.npy is flushed and progress.npz written every --checkpoint-every files ------------------------
    import hashlib
    sig = hashlib.md5(json.dumps([list(files.audio_file), [len(s[3]) for s in found], str(ckpt_path), a.features,
                                  a.legacy_window, a.context_s, int(dim)]).encode()).hexdigest()
    prog_path, emb_path = out / 'progress.npz', out / 'emb.npy'
    feats = np.full((n_seg, len(FEATURES)), np.nan, np.float32)
    valid = np.zeros(n_seg, bool)
    done = np.zeros(len(found), bool)
    resumed = False
    if prog_path.exists() and emb_path.exists() and not a.no_resume:
        try:
            pg = np.load(prog_path, allow_pickle=False)
            if str(pg['sig']) == sig and pg['valid'].shape == valid.shape:
                feats, valid, done = pg['feats'], pg['valid'], pg['done']
                emb = np.lib.format.open_memmap(emb_path, mode='r+')
                resumed = emb.shape == (n_seg, dim)
        except Exception as e:
            print(f'could not resume ({e}); starting over', flush=True)
        if not resumed:
            feats = np.full((n_seg, len(FEATURES)), np.nan, np.float32)
            valid = np.zeros(n_seg, bool)
            done = np.zeros(len(found), bool)
    if not resumed:
        emb = np.lib.format.open_memmap(emb_path, mode='w+', dtype=np.float16, shape=(n_seg, dim))
    todo = np.flatnonzero(~done)
    if resumed:
        print(f'resuming: {int(done.sum())}/{len(found)} files already embedded', flush=True)

    def save_progress():
        emb.flush()
        tmp = out / 'progress.tmp.npz'
        np.savez(tmp, feats=feats, valid=valid, done=done, sig=sig)
        os.replace(tmp, prog_path)  # atomic: a crash mid-write leaves the previous checkpoint intact
    freqs_khz = torch.arange(1, n_fft // 2 + 1, device=a.device, dtype=torch.float32) * sr / n_fft / 1000
    band_lo, band_hi = a.feature_band_khz[0], a.feature_band_khz[1] if len(a.feature_band_khz) > 1 else sr / 2000
    band = (freqs_khz >= band_lo) & (freqs_khz <= band_hi)  # acoustic features ignore low-frequency hum
    freqs_band = freqs_khz[band]

    print(f'checkpoint {ckpt_path} {ckpt_info} features={a.features} device={a.device}\n'
          f'{len(found)} files from {len(days)} days ({days[0] if days else "?"} .. {days[-1] if days else "?"}), '
          f'{n_seg} segments ({len(missing)} annotated files without audio) -> {out}\n'
          f'windows {win}', flush=True)

    from torchaudio.transforms import Spectrogram
    spec_fn = Spectrogram(n_fft=n_fft, hop_length=hop, power=2).to(a.device)
    loader = DataLoader(WavFiles(list(files.audio_file), sr, todo), batch_size=None, num_workers=a.num_workers,
                        prefetch_factor=2 if a.num_workers else None, persistent_workers=False)
    t0, enc_frames, all_frames = time.time(), 0, 0
    n_todo = len(todo)
    for n, (i, x) in enumerate(loader, 1):
        if a.checkpoint_every and n % a.checkpoint_every == 0:
            save_progress()  # covers files 1..n-1: file n is only marked done below, after its rows are written
        p = spec_fn(x.to(a.device))[1:]  # (F, T) power, no DC
        s_db = 10 * torch.log10(p.clamp_min(1e-10))
        s_db = torch.maximum(s_db, s_db.max() - 80).T.contiguous()  # (T, F), as AmplitudeToDB(top_db=80)
        T = s_db.shape[0]
        lo, hi = starts[i], starts[i + 1]
        done[i] = True
        f0 = np.floor(onset[lo:hi] * sr / hop).astype(np.int64)  # same frame rule (and float ops) as embed.py
        f1 = np.minimum(np.ceil(offset[lo:hi] * sr / hop).astype(np.int64) + 1, T)
        ok = f1 > f0
        if not ok.any():
            continue
        if a.legacy_window:
            h = encode_windows(encoder, s_db, core, ctx, a.batch_windows, legacy=True)  # (T, D)
            row_of = torch.arange(T, device=h.device)
            enc_frames += T
        else:  # only the windows that hold a segment frame; identical values to encode_windows for those frames
            ks = np.unique(np.concatenate([np.arange(b // core, (e - 1) // core + 1) for b, e in zip(f0[ok], f1[ok])]))
            padded = torch.nn.functional.pad(s_db, (0, 0, ctx, ctx + core), value=s_db.min().item())
            w = torch.stack([padded[k * core:k * core + core + 2 * ctx] for k in ks])
            w = minmax_normalize(torch.maximum(w, w.amax(dim=(1, 2), keepdim=True) - 80))
            h = torch.cat([encoder(w[j:j + a.batch_windows]).float()[:, ctx:ctx + core]
                           for j in range(0, len(w), a.batch_windows)]).reshape(-1, dim)
            pos = torch.full((math.ceil(T / core) + 1,), -1, dtype=torch.long, device=h.device)
            pos[torch.as_tensor(ks, device=h.device)] = torch.arange(len(ks), device=h.device)
            fr = torch.arange(T, device=h.device)
            row_of = pos[fr // core] * core + fr % core  # frame -> row of h (-1 * core.. for unused frames)
            enc_frames += len(ks) * core
        all_frames += T
        for j in np.flatnonzero(ok):
            r = row_of[f0[j]:f1[j]]
            emb[lo + j] = h[r].mean(0).cpu().numpy().astype(np.float16)
            ps = p[band, f0[j]:f1[j]].clamp_min(1e-12)  # (F_band, n) power
            spec = ps.mean(1)
            went = ps.log().mean(0) - ps.mean(0).log()  # per frame log(geometric / arithmetic mean), <= 0
            feats[lo + j] = [(offset[lo + j] - onset[lo + j]) * 1000,
                             freqs_band[spec.argmax()].item(),
                             ((freqs_band * spec).sum() / spec.sum()).item(),
                             went.mean().item(),
                             10 * math.log10(spec.mean().item())]
            valid[lo + j] = True
        if n % 50 == 0 or n == n_todo:
            el = time.time() - t0
            print(f'{int(done.sum())}/{len(files)} files | {valid.sum()} segments | encoded {enc_frames / max(all_frames, 1):.0%} '
                  f'of frames | {el / 60:.1f} min | eta {el / n * (n_todo - n) / 60:.1f} min', flush=True)
    emb.flush()
    del emb
    prog_path.unlink(missing_ok=True)  # finished: the checkpoint is redundant

    seg = pd.DataFrame(dict(file_idx=file_idx, seg_idx=seg_idx, onset_s=onset, offset_s=offset, label=label,
                            valid=valid))
    for k, f in enumerate(FEATURES):
        seg[f] = np.round(feats[:, k], 4)
    seg.to_csv(out / 'segments.csv', index=False)  # onset / offset at full precision
    files.to_csv(out / 'files.csv', index=False)
    info = dict(run_dir=str(run_dir), checkpoint=str(ckpt_path), **ckpt_info, task=cfg['task'], features=a.features,
                emb_dim=int(dim), window=win, sr=sr, n_fft=n_fft, hop_length=hop, data_root=data_root,
                annotations=a.annotations, verified_only=a.verified_only, dates=a.dates, days=days,
                n_files=len(files), n_segments=int(n_seg),
                n_valid=int(valid.sum()), missing_audio=len(missing), pooling='mean over segment frames',
                feature_band_khz=[band_lo, band_hi])
    json.dump(info, open(out / 'info.json', 'w'), indent=2)
    print(f'embedded {valid.sum()}/{n_seg} segments in {(time.time() - t0) / 60:.1f} min -> {out}', flush=True)
    return out


# ======================================================================================================================
# project: embeddings -> 2-D
# ======================================================================================================================

def project(out, method='umap', n_neighbors=15, min_dist=0.1, metric='cosine', fit_max=100_000, chunk=50_000,
            seed=0, labels=None):
    """Standardise -> PCA(50) -> UMAP/t-SNE/PCA, the recipe of visualize_results.py. Scaler, PCA and UMAP are fitted
    on at most fit_max random segments and every segment is then transformed in chunks, so memory is bounded by
    fit_max x D whatever the number of segments."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    out = Path(out)
    emb = np.load(out / 'emb.npy', mmap_mode='r')
    seg = pd.read_csv(out / 'segments.csv', usecols=['valid', 'label', 'file_idx', 'onset_s'], dtype={'label': str})
    ok = seg.valid.to_numpy()
    if labels:  # only these syllable types (labels as currently relabelled in the viewer) are projected
        lab = seg.label.astype(str).to_numpy().copy()
        files = pd.read_csv(out / 'files.csv', dtype={'file_name': str})
        ed = read_relabels(out / RELABELS, files.file_name.to_numpy()[seg.file_idx.to_numpy()], seg.onset_s.to_numpy())
        if len(ed):
            lab[ed.row.to_numpy()] = ed.new_label.to_numpy()
        ok = ok & np.isin(lab, [str(l) for l in labels])
        if not (out / 'coords_all.npy').exists() and (out / 'coords.npy').exists():
            shutil.copy(out / 'coords.npy', out / 'coords_all.npy')  # keep the all-labels projection
        print(f'projecting only labels {labels}: {ok.sum()} segments', flush=True)
    idx = np.flatnonzero(ok)
    rng = np.random.default_rng(seed)
    fit = np.sort(rng.choice(idx, min(len(idx), fit_max), replace=False))
    t0 = time.time()
    Xf = np.asarray(emb[fit], dtype=np.float32)
    scaler = StandardScaler().fit(Xf)
    Xf = scaler.transform(Xf)
    pca = PCA(min(50, Xf.shape[1], len(Xf)), random_state=seed).fit(Xf)

    def reduce(rows):
        return pca.transform(scaler.transform(np.asarray(emb[rows], dtype=np.float32))).astype(np.float32)

    if method == 'tsne' and len(idx) > fit_max:
        raise SystemExit(f't-SNE cannot place unseen points: {len(idx)} segments > --fit-max {fit_max}. '
                         'Use --projection umap or raise --fit-max.')
    coords = np.full((len(seg), 2), np.nan, np.float32)
    if method == 'umap':
        try:
            import umap
        except ImportError as err:
            raise SystemExit(f'cannot import umap ({err}): pip install umap-learn  (or --projection tsne / pca)')
        Zf = pca.transform(Xf)
        model = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, metric=metric, random_state=seed,
                          low_memory=True, verbose=False).fit(Zf)
        coords[fit] = model.embedding_
        rest = np.setdiff1d(idx, fit)
        for j in range(0, len(rest), chunk):
            coords[rest[j:j + chunk]] = model.transform(reduce(rest[j:j + chunk]))
            print(f'  umap transform {min(j + chunk, len(rest))}/{len(rest)}', flush=True)
    elif method == 'tsne':
        from sklearn.manifold import TSNE
        coords[fit] = TSNE(2, init='pca', metric=metric, random_state=seed).fit_transform(pca.transform(Xf))
    else:  # pca
        for j in range(0, len(idx), chunk):
            coords[idx[j:j + chunk]] = reduce(idx[j:j + chunk])[:, :2]
    del Xf
    np.save(out / 'coords.npy', coords)
    info = json.load(open(out / 'info.json'))
    info['projection'] = dict(method=method, n_neighbors=n_neighbors, min_dist=min_dist, metric=metric,
                              fit_max=fit_max, n_fit=len(fit), seed=seed,
                              pca_explained_variance=float(pca.explained_variance_ratio_.sum()))
    json.dump(info, open(out / 'info.json', 'w'), indent=2)
    print(f'{method} of {len(idx)} segments in {(time.time() - t0) / 60:.1f} min -> {out / "coords.npy"}', flush=True)


# ======================================================================================================================
# relabels: labels changed in the viewer -> relabels.csv -> corrected annotation JSONs
# ======================================================================================================================

def read_relabels(path, fnames=None, onsets=None):
    """relabels.csv as a DataFrame (empty if absent). With fnames / onsets (per segments.csv row), rows that no longer
    point at the same segment (the explorer dir was rebuilt) are dropped with a warning."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=RELABEL_COLS)
    ed = pd.read_csv(path, dtype={'file_name': str, 'old_label': str, 'new_label': str})
    if fnames is not None and len(ed):
        r = ed.row.to_numpy()
        ok = (r >= 0) & (r < len(fnames))
        rr = np.where(ok, r, 0)
        ok &= (fnames[rr] == ed.file_name.to_numpy()) & (np.abs(onsets[rr] - ed.onset_s.to_numpy()) < 1e-6)
        if not ok.all():
            print(f'warning: {(~ok).sum()} of {len(ed)} relabels in {path} do not match segments.csv '
                  '(was the explorer dir rebuilt?); they are ignored', flush=True)
        ed = ed[ok]
    return ed


def _read_splits_df(path):
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=SPLIT_COLS)
    d = pd.read_csv(path, dtype={'file_name': str, 'label': str, 'deleted': str}, keep_default_na=False)
    d['deleted'] = d.deleted.isin(['True', 'true', '1'])
    return d.sort_values(['row', 'part_idx'], kind='stable')


def read_splits(path, fnames=None, onsets=None):
    """{segments.csv row: [(onset_s, offset_s, label, deleted), ...]} from splits.csv. The parts of a segment are
    contiguous and cover it. With fnames / onsets (per segments.csv row), segments that no longer match (the explorer
    dir was rebuilt) are dropped with a warning."""
    d = _read_splits_df(path)
    out, bad = {}, 0
    for row, g in d.groupby('row', sort=True):
        if fnames is not None and not (0 <= row < len(fnames) and fnames[row] == g.file_name.iloc[0]
                                       and abs(onsets[row] - g.parent_onset_s.iloc[0]) < 1e-6):
            bad += 1
            continue
        out[int(row)] = [(float(r.onset_s), float(r.offset_s), str(r.label), bool(r.deleted))
                         for r in g.itertuples(index=False)]
    if bad:
        print(f'warning: {bad} split segments in {path} do not match segments.csv '
              '(was the explorer dir rebuilt?); they are ignored', flush=True)
    return out


def _as_label_type(new, old):
    """Keep the annotation's label type: the lab's JSONs store integer labels."""
    if isinstance(old, int) and not isinstance(old, bool):
        try:
            return int(new)
        except ValueError:
            pass
    return new


def export_relabels(explorer_dir, annotations=None, out_dir=None):
    """Copies of the annotation JSONs with the viewer's edits applied: relabelled segments get their new label,
    split segments are replaced by their sub-parts (deleted parts are dropped). Segments are matched by file name,
    onset and offset. A split segment ignores a relabel of the whole segment. Only JSONs with at least one change are
    written. Returns a one-line summary."""
    d = Path(explorer_dir)
    ed, sd = read_relabels(d / RELABELS), _read_splits_df(d / SPLITS)
    ed = ed[~ed.row.isin(sd.row.unique())]  # the parts' labels win
    if not len(ed) and not len(sd):
        return f'nothing to export: no relabelled or split segment in {d}'
    annotations = annotations or json.load(open(d / 'info.json')).get('annotations', [])
    out = Path(out_dir) if out_dir else d / 'relabeled_annotations'
    todo = {}  # file_name -> [[onset, offset, new_label, matched], ...]
    for r in ed.itertuples(index=False):
        todo.setdefault(r.file_name, []).append([float(r.onset_s), float(r.offset_s), str(r.new_label), False])
    splits = {}  # file_name -> [[onset, offset, [(on, off, label, deleted), ...], matched], ...]
    for _, g in sd.groupby('row', sort=True):
        splits.setdefault(g.file_name.iloc[0], []).append(
            [float(g.parent_onset_s.iloc[0]), float(g.parent_offset_s.iloc[0]),
             [(float(r.onset_s), float(r.offset_s), str(r.label), bool(r.deleted)) for r in g.itertuples()], False])
    written = []
    for p in annotations:
        if not os.path.isfile(p):
            print(f'annotation file not found, skipped (pass --annotations): {p}', flush=True)
            continue
        data, n = json.load(open(p)), 0
        for entries in data.values():
            for e in entries:
                rl, sp = todo.get(e.get('file_name')), splits.get(e.get('file_name'))
                if not rl and not sp:
                    continue
                new = []
                for s in e.get('segments', []):
                    hit = next((t for t in sp or [] if abs(float(s[0]) - t[0]) < 1e-6
                                and abs(float(s[1]) - t[1]) < 1e-6), None)
                    if hit:
                        hit[3] = True
                        n += 1
                        new += [[on, off, _as_label_type(lab, s[2])] + list(s[3:]) for on, off, lab, dele in hit[2]
                                if not dele]
                        continue
                    for t in rl or []:
                        if abs(float(s[0]) - t[0]) < 1e-6 and abs(float(s[1]) - t[1]) < 1e-6:
                            s[2] = _as_label_type(t[2], s[2])
                            t[3] = True
                            n += 1
                            break
                    new.append(s)
                e['segments'] = new
        if n:
            out.mkdir(parents=True, exist_ok=True)
            with open(out / Path(p).name, 'w') as f:
                json.dump(data, f, indent=2)
            written.append(f'{out / Path(p).name} ({n} segments changed)')
            print(f'wrote {written[-1]}', flush=True)
    n_rl, n_sp = len(ed), sum(len(v) for v in splits.values())
    missed = sum(not t[3] for v in todo.values() for t in v) + sum(not t[3] for v in splits.values() for t in v)
    what = ' and '.join(x for x in (f'{n_rl - sum(not t[3] for v in todo.values() for t in v)} relabelled'
                                    if n_rl else '', f'{n_sp - sum(not t[3] for v in splits.values() for t in v)} split'
                                    if n_sp else '') if x)
    return (f'exported {what} segments to {len(written)} JSON(s) in {out}' if written else
            'no annotation JSON was written') + (f'; {missed} not found in the JSONs' if missed else '')


# ======================================================================================================================
# view: the interactive figure
# ======================================================================================================================

class SegmentAudio:
    """The hovered segment's spectrogram, read from its wav on demand (with an LRU cache)."""

    def __init__(self, info, files, locator, pad_s, window_s, cache=128):
        self.sr, self.n_fft, self.hop = info['sr'], info['n_fft'], info['hop_length']
        self.files, self.loc, self.pad_s, self.window_s = files, locator, pad_s, window_s
        self.paths, self.cache, self.size = {}, OrderedDict(), cache

    def path(self, fi):
        if fi not in self.paths:
            self.paths[fi] = self.loc.find(self.files.audio_file[fi], self.files.file_name[fi])
        return self.paths[fi]

    def get(self, key, fi, on, off, half=None):
        """(spec (F, T) in [0, 1], t_start_s, t_end_s) of the slice around [on, off] (half = its half width in s, by
        default from window_s / pad_s), or None if the wav is missing."""
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        import soundfile as sf
        path = self.path(fi)
        if path is None:
            return None
        c = (on + off) / 2
        half = half or max(self.window_s / 2, (off - on) / 2 + self.pad_s)
        with sf.SoundFile(path) as f:
            nsr = f.samplerate
            t0 = max(0.0, c - half)
            f.seek(min(int(t0 * nsr), f.frames))
            x = f.read(int(2 * half * nsr), dtype='float32', always_2d=True).mean(1)
        if nsr != self.sr:
            try:
                import soxr
                x = soxr.resample(x, nsr, self.sr, 'VHQ')
            except ImportError:
                from scipy.signal import resample_poly
                g = math.gcd(int(nsr), int(self.sr))
                x = resample_poly(x, self.sr // g, nsr // g).astype(np.float32)
        spec = to_db_unit(power_spectrogram(x, self.n_fft, self.hop))
        val = (spec, t0, t0 + len(x) / self.sr)
        self.cache[key] = val
        if len(self.cache) > self.size:
            self.cache.popitem(last=False)
        return val


class SplitEditor:
    """One window for breaking segments into sub-parts. It steps through the segments picked with the break lasso
    (n / p = next / previous), showing each one's spectrogram with some context. Cuts divide the segment into parts;
    each part gets its own label or is deleted (a gap, not a syllable). Edits are saved to splits.csv as you go."""

    def __init__(self, ex, rows):
        self.ex, self.rows, self.i = ex, [int(r) for r in rows], 0
        self.audio = SegmentAudio(ex.info, ex.files, ex.audio.loc, 0, 0)
        self.typing, self.buf, self.cx, self.dirty, self.closed = False, '', None, False, False
        plt = ex.plt
        self.fig = fig = plt.figure(figsize=(11, 5.6))
        if fig.canvas.manager is not None:
            fig.canvas.manager.set_window_title('break segments')
        self.ax = fig.add_axes((0.06, 0.30, 0.92, 0.55))
        self.title = fig.text(0.06, 0.97, '', fontsize=10, weight='bold', va='top')
        self.parts_txt = fig.text(0.06, 0.205, '', fontsize=9, family='monospace', va='top')
        self.status = fig.text(0.06, 0.012, '', fontsize=10, color='#b00000', va='bottom')
        fig.text(0.62, 0.205, 'click: select a part    c: cut at the cursor    x / right click: remove nearest cut\n'
                 'left / right: select part    enter: type its label (enter = ok, esc = cancel)\n'
                 'd: delete / keep the part    r: reset this segment    n / p: next / previous segment\n'
                 'esc / q / close window: done (everything is saved)', fontsize=8, color='#555555', va='top')
        c = fig.canvas
        c.mpl_connect('key_press_event', self.on_key)
        c.mpl_connect('button_press_event', self.on_click)
        c.mpl_connect('motion_notify_event', self.on_move)
        c.mpl_connect('close_event', self.on_close)
        ex._suspend_keymaps()
        self.load(0)
        fig.show()

    # ---- state of the segment being edited ---------------------------------------------------------------------------
    def load(self, i):
        ex = self.ex
        self.i, row = i, self.rows[i]
        self.row = row
        self.fi = int(ex.all_file_idx[row])
        self.on, self.off = float(ex.all_onset[row]), float(ex.all_offset[row])
        self.dur = (self.off - self.on) * 1000  # ms
        parts = ex.splits.get(row)
        if parts:
            self.cuts = [(p[0] - self.on) * 1000 for p in parts[1:]]
            self.labels = [p[2] for p in parts]
            self.dele = [p[3] for p in parts]
        else:
            self.cuts, self.labels, self.dele = [], [str(ex.label_now[row])], [False]
        self.k, self.dirty, self.typing, self.buf = 0, False, False, ''
        m = max(15.0, 0.3 * self.dur)  # ms of context on each side
        got = self.audio.get(('edit', row), self.fi, self.on, self.off, half=(self.dur + 2 * m) / 2000)
        self.got, self.margin = got, m
        ex.hl.set_data([ex.all_coords[row, 0]], [ex.all_coords[row, 1]])  # the segment's dot in the map
        ex._blit()
        self.redraw()

    def bounds(self):
        return [0.0] + self.cuts + [self.dur]

    def part_at(self, x):
        return int(np.searchsorted(self.cuts, x))

    def commit(self):
        """Store the edit in the viewer (and splits.csv); a segment back in its original state is removed."""
        if not self.dirty:
            return
        ex, b = self.ex, self.bounds()
        times = [self.on + t / 1000 for t in b]
        times[0], times[-1] = self.on, self.off  # exactly the parent's own onset / offset
        parts = [(times[k], times[k + 1], self.labels[k], self.dele[k]) for k in range(len(self.labels))]
        if len(parts) == 1 and not parts[0][3] and parts[0][2] == str(ex.label_now[self.row]):
            ex.splits.pop(self.row, None)
        else:
            ex.splits[self.row] = parts
        self.dirty = False
        ex.on_splits_changed()

    # ---- drawing -----------------------------------------------------------------------------------------------------
    def color(self, label):
        base = self.ex.plt.get_cmap('tab10').colors
        return base[int(label) % 10] if str(label).lstrip('-').isdigit() else base[sum(map(ord, str(label))) % 10]

    def redraw(self):
        ex, ax, row = self.ex, self.ax, self.row
        ax.clear()
        fmax = ex.fmax
        if self.got is None:
            ax.text(0.5, 0.5, 'audio file not found: pass --audio-root', transform=ax.transAxes, ha='center')
        else:
            spec, t0, t1 = self.got
            nb = max(2, int(round(spec.shape[0] * min(1.0, fmax / (ex.info['sr'] / 2000)))))
            ax.imshow(spec[:nb], origin='lower', aspect='auto', cmap='magma', vmin=0, vmax=1, interpolation='nearest',
                      extent=((t0 - self.on) * 1000, (t1 - self.on) * 1000, 0,
                              nb / spec.shape[0] * ex.info['sr'] / 2000))
        ax.set_xlim(-self.margin, self.dur + self.margin), ax.set_ylim(0, fmax)
        ax.set_xlabel('ms from the segment onset', fontsize=9), ax.set_ylabel('kHz', fontsize=9)
        ax.tick_params(labelsize=8)
        b = self.bounds()
        for k in range(len(self.labels)):
            if self.dele[k]:
                ax.axvspan(b[k], b[k + 1], color='#888888', alpha=0.55, hatch='xx', lw=0)
            else:
                ax.axvspan(b[k], b[k + 1], color=self.color(self.labels[k]), alpha=0.28 if k == self.k else 0.14, lw=0)
            if k == self.k:
                ax.axvspan(b[k], b[k + 1], fill=False, edgecolor='#ffe000', lw=2)
            ax.text((b[k] + b[k + 1]) / 2, fmax * 0.97, 'deleted' if self.dele[k] else self.labels[k], color='w',
                    ha='center', va='top', fontsize=11, weight='bold', clip_on=True)
        for x in (0, self.dur):
            ax.axvline(x, color='#00e5ff', lw=1.2, ls='--')
        for x in self.cuts:
            ax.axvline(x, color='#ffe000', lw=1.6)
        self.guide = ax.axvline(self.cx if self.cx is not None else -1e9, color='w', lw=0.8, alpha=0.6, ls=':')
        f = ex.files
        day = f.date[self.fi]
        self.title.set_text(f'{self.i + 1}/{len(self.rows)}   {f.file_name[self.fi]}   '
                            f'{day if isinstance(day, str) else ""}   {self.on:.3f}-{self.off:.3f} s '
                            f'({self.dur:.0f} ms)   original label {ex.label_orig[row]}')
        lines = []
        for k in range(len(self.labels)):
            lines.append(f'{">" if k == self.k else " "} part {k + 1}: {b[k]:7.1f} - {b[k + 1]:7.1f} ms '
                         f'({b[k + 1] - b[k]:6.1f} ms)   ' + ('deleted' if self.dele[k] else f'label {self.labels[k]}'))
        self.parts_txt.set_text('\n'.join(lines[:6]) + (f'\n  ... {len(lines) - 6} more' if len(lines) > 6 else ''))
        self.set_status()
        self.fig.canvas.draw_idle()

    def set_status(self, msg=None):
        if self.typing:
            msg = f'label for part {self.k + 1}: {self.buf}_    enter = ok, esc = cancel'
        self.status.set_text(msg if msg is not None else '')

    # ---- events ------------------------------------------------------------------------------------------------------
    def on_move(self, e):
        if self.closed or e.inaxes is not self.ax or e.xdata is None:
            return
        self.cx = float(e.xdata)
        self.guide.set_xdata([self.cx] * 2)
        self.fig.canvas.draw_idle()

    def on_click(self, e):
        if self.closed or e.inaxes is not self.ax or e.xdata is None or self.typing:
            return
        tb = getattr(self.fig.canvas, 'toolbar', None)
        if tb is not None and getattr(tb, 'mode', '') != '':
            return
        if e.button == 3:
            self.remove_cut(e.xdata)
        elif e.button == 1:
            self.k = self.part_at(e.xdata)
            self.redraw()

    def cut(self, x):
        if x is None or not 1.0 < x < self.dur - 1.0 or any(abs(x - c) < 1.0 for c in self.cuts):
            self.set_status('cut inside the segment, at least 1 ms from its ends and from other cuts')
            self.fig.canvas.draw_idle()
            return
        j = self.part_at(x)
        self.cuts.insert(j, float(x))
        self.labels.insert(j + 1, self.labels[j])
        self.dele.insert(j + 1, self.dele[j])
        self.k, self.dirty = j + 1, True
        self.redraw()

    def remove_cut(self, x):
        if not self.cuts or x is None:
            return
        j = int(np.argmin([abs(c - x) for c in self.cuts]))  # joins parts j and j + 1; the left one stays
        del self.cuts[j], self.labels[j + 1], self.dele[j + 1]
        self.k, self.dirty = min(j, len(self.labels) - 1), True
        self.redraw()

    def on_key(self, e):
        k = e.key
        if k is None or self.closed:
            return
        if self.typing:
            if k == 'enter':
                if self.buf.strip():
                    self.labels[self.k], self.dele[self.k], self.dirty = self.buf.strip(), False, True
                self.typing = False
                self.redraw()
            elif k == 'escape':
                self.typing = False
                self.set_status()
                self.fig.canvas.draw_idle()
            else:
                if k == 'backspace':
                    self.buf = self.buf[:-1]
                else:
                    k = k[len('shift+'):] if k.startswith('shift+') else k
                    if len(k) == 1 and k.isprintable():
                        self.buf += k
                self.set_status()
                self.fig.canvas.draw_idle()
            return
        if k == 'c':
            self.cut(self.cx if self.cx is not None else self.dur / 2)
        elif k == 'x':
            self.remove_cut(self.cx)
        elif k in ('left', 'right'):
            self.k = min(max(self.k + (1 if k == 'right' else -1), 0), len(self.labels) - 1)
            self.redraw()
        elif k == 'enter':
            self.typing, self.buf = True, ''
            self.set_status()
            self.fig.canvas.draw_idle()
        elif k == 'd':
            self.dele[self.k], self.dirty = not self.dele[self.k], True
            self.redraw()
        elif k == 'r':
            self.cuts, self.labels, self.dele, self.k, self.dirty = [], [str(self.ex.label_now[self.row])], [False], 0, True
            self.redraw()
        elif k in ('n', 'p'):
            j = self.i + (1 if k == 'n' else -1)
            if j < 0:
                self.set_status('this is the first segment')
                self.fig.canvas.draw_idle()
            elif j >= len(self.rows):
                self.close()
            else:
                self.commit()
                self.load(j)
        elif k in ('escape', 'q'):
            self.close()

    def on_close(self, _=None):
        """Save and hand control back to the viewer (also when the window is closed with its own close button)."""
        if self.closed:
            return
        self.closed = True
        self.commit()
        self.ex.editor_closed(self)

    def close(self):
        self.on_close()  # not every backend emits close_event on plt.close
        self.ex.plt.close(self.fig)


class Explorer:
    def __init__(self, a):
        import matplotlib
        if a.backend:
            matplotlib.use(a.backend)
        elif sys.platform == 'darwin' and matplotlib.get_backend().lower() == 'macosx':
            # the macOS backend segfaults when a second window (the break editor) is closed (seen with matplotlib
            # 3.7 on macOS 26); Tk does not. --backend macosx still forces it.
            try:
                import tkinter  # noqa: F401
                matplotlib.use('TkAgg')
            except ImportError:
                print('warning: tkinter is missing, using the macOS backend: closing the break editor may crash '
                      '(pass --backend QtAgg if PyQt is installed)', flush=True)
        import matplotlib.pyplot as plt
        from scipy.spatial import cKDTree
        for k in ('keymap.xscale', 'keymap.yscale', 'keymap.grid', 'keymap.grid_minor'):
            plt.rcParams[k] = []  # a stray key must not log-scale or grid the projection
        self.plt = plt
        self.dir = Path(a.explorer_dir)
        self.info = json.load(open(self.dir / 'info.json'))
        files = pd.read_csv(self.dir / 'files.csv', dtype={'file_name': str, 'bird': 'category', 'audio_file': str,
                                                           'date': str})
        if 'date' not in files:  # explorer dirs built before the date column: the date in the file name
            files['date'] = [song_date(None, f) for f in files.file_name]
        seg = pd.read_csv(self.dir / 'segments.csv', dtype={'label': 'category', 'file_idx': np.int32,
                                                            'seg_idx': np.int32})
        coords = np.load(self.dir / 'coords.npy')
        # labels of every segments.csv row: as built (orig) and as relabelled in this or earlier sessions (now)
        self.all_file_idx = seg.file_idx.to_numpy()
        self.all_onset, self.all_offset = seg.onset_s.to_numpy(), seg.offset_s.to_numpy()
        self.label_orig = seg.label.astype(str).to_numpy()
        self.label_now = self.label_orig.copy()
        self.edits_path = self.dir / RELABELS
        self.all_coords = coords
        self.splits_path = self.dir / SPLITS
        self.splits = read_splits(self.splits_path, files.file_name.to_numpy()[self.all_file_idx], self.all_onset)
        if self.splits:
            print(f'{len(self.splits)} split segments loaded from {self.splits_path}', flush=True)
        ed = read_relabels(self.edits_path, files.file_name.to_numpy()[self.all_file_idx], self.all_onset)
        if len(ed):
            self.label_now[ed.row.to_numpy()] = ed.new_label.to_numpy()
            print(f'{len(ed)} relabelled segments loaded from {self.edits_path}', flush=True)
            seg['label'] = pd.Categorical(self.label_now)
        keep = seg.valid.to_numpy() & np.isfinite(coords).all(1)
        if a.birds:
            keep &= np.isin(files.bird.astype(str).to_numpy()[self.all_file_idx], a.birds)
        if a.dates:
            in_dates = date_filter(a.dates)
            keep &= np.array([in_dates(d) for d in files.date], bool)[self.all_file_idx]
        # the pool: every segment of the chosen birds / dates. A lasso relabels all pool segments inside it, also
        # those hidden in the legend or left out of the drawn --max-points subset
        self.pool_rows = np.flatnonzero(keep)
        if not len(self.pool_rows):
            raise SystemExit('no segment to show' + (f' on --dates {" ".join(a.dates)}' if a.dates else ''))
        self.pool_xy = coords[self.pool_rows]
        idx = self.pool_rows
        if a.max_points and len(idx) > a.max_points:
            idx = np.sort(np.random.default_rng(a.seed).choice(idx, a.max_points, replace=False))
        self.seg_rows = idx  # displayed row -> segments.csv row
        self.seg = seg.iloc[idx].reset_index(drop=True)
        self.seg['bird'] = files.bird.to_numpy()[self.seg.file_idx.to_numpy()]
        self.seg['label'] = self.seg.label.cat.remove_unused_categories()
        self.xy = coords[idx]
        self.files = files
        self.tree = cKDTree(self.xy)
        self._KDTree = cKDTree
        self.audio = SegmentAudio(self.info, files, AudioLocator(a.audio_root, self.info.get('data_root')),
                                  a.pad_s, a.window_s)
        self.fmax = a.fmax_khz or self.info['sr'] / 2000
        self.window_ms = a.window_s * 1000
        self.radius_px, self.point_size = a.pick_radius, a.point_size
        self.modes = ['label'] + (['bird'] if self.seg.bird.nunique() > 1 else []) + \
            [f for f in FEATURES if f in self.seg and self.seg[f].notna().any()]
        self.mode = a.color_by if a.color_by in self.modes else 'label'
        self.cur, self.pending, self.bg, self._view_pushed = None, None, None, False
        self.hidden = {'label': set(), 'bird': set()}  # categories switched off from the legend
        if a.labels:  # start with only these labels shown (the others stay loaded: legend / a bring them back)
            present = set(self.seg.label.astype(str))
            self.hidden['label'] = present - {str(l) for l in a.labels}
            if self.hidden['label'] == present:
                print(f'none of --labels {" ".join(map(str, a.labels))} is present; showing every label', flush=True)
                self.hidden['label'] = set()
        self.rows = np.arange(len(self.seg))  # rows currently drawn / hoverable
        self.export_annotations = getattr(a, 'export_annotations', None)  # from the config's "export" section
        self.export_out_dir = getattr(a, 'export_out_dir', None)
        self.lasso_on, self.lasso_mode, self.typing, self.buf = False, None, False, ''  # lasso / 'relabel' | 'split'
        self.editor = None
        self._km_users = 0
        self.sel = np.empty(0, np.int64)  # segments.csv rows inside the last lasso
        self.history = []  # [(segments.csv rows, their labels before the change), ...] for undo
        self._keymaps = {}
        self._build_figure(a)

    # ---- figure -------------------------------------------------------------------------------------------------------
    def _build_figure(self, a):
        plt = self.plt
        self.fig = fig = plt.figure(figsize=(15, 7.8))
        if fig.canvas.manager is not None:
            fig.canvas.manager.set_window_title(f'embedding explorer: {self.dir.name}')
        self.ax = fig.add_axes((0.03, 0.05, 0.52, 0.86))
        self.cax = fig.add_axes((0.56, 0.2, 0.008, 0.6))
        self.sax = fig.add_axes((0.64, 0.33, 0.34, 0.5))
        proj = self.info.get('projection', {}).get('method', '2-D').upper()
        self.base_title = (f'{self.info["task"]} {self.info["features"]} (step {self.info.get("step", "NA")}): '
                           f'{proj} of {len(self.seg):,} segments')
        self.ax.set_title(self.base_title, fontsize=11, loc='left')
        self.ax.set_aspect('equal', adjustable='datalim')  # 1 data unit = same pixels in x and y: KD-tree metric = screen
        self.ax.set_xticks([]), self.ax.set_yticks([])
        for s in self.ax.spines.values():
            s.set_visible(False)
        self.sc = self.ax.scatter(self.xy[:, 0], self.xy[:, 1], s=self.point_size, linewidths=0, alpha=0.7)
        self.sel_sc = self.ax.scatter(np.empty(0), np.empty(0), s=max(16.0, self.point_size * 6), facecolors='none',
                                      edgecolors='k', linewidths=0.7, zorder=3)  # rings on the lasso selection
        self.split_sc = self.ax.scatter(np.empty(0), np.empty(0), s=max(30.0, self.point_size * 10), facecolors='none',
                                        edgecolors='#d00000', linewidths=1.0, zorder=3)  # broken-up segments
        self.hl, = self.ax.plot([], [], 'o', ms=11, mfc='none', mec='k', mew=1.6, animated=True)

        sax = self.sax
        sax.set_xlim(-self.window_ms / 2, self.window_ms / 2), sax.set_ylim(0, self.fmax)
        sax.set_xlabel('time from segment centre (ms)', fontsize=9), sax.set_ylabel('kHz', fontsize=9)
        sax.tick_params(labelsize=8)
        sax.set_facecolor('#111111')
        self.im = sax.imshow(np.zeros((2, 2)), origin='lower', aspect='auto', cmap='magma', vmin=0, vmax=1,
                             extent=(0, 1, 0, 1), animated=True, interpolation='nearest')
        self.on_line = sax.axvline(0, color='#00e5ff', lw=1.2, ls='--', animated=True)
        self.off_line = sax.axvline(0, color='#00e5ff', lw=1.2, ls='--', animated=True)
        self.title = fig.text(0.64, 0.95, 'hover over a dot', fontsize=10, weight='bold', va='top', animated=True)
        self.sub = fig.text(0.64, 0.89, '', fontsize=9, va='top', family='monospace', animated=True)
        self.feat_txt = fig.text(0.64, 0.25, '', fontsize=9, va='top', family='monospace', animated=True)
        fig.text(0.64, 0.135, 'hover: spectrogram    click: print path + times\n'
                 'scroll: zoom at cursor    toolbar: box zoom / pan    r: reset view\n'
                 'legend: click = hide / show a type, right click = only that type, a = show all\n'
                 f'n: next colouring ({", ".join(self.modes)})\n'
                 'l: relabel lasso: draw around dots (all of them, hidden too), type the new label,\n'
                 '    enter = apply, esc = cancel    u: undo    e: export annotation JSONs\n'
                 'b: break lasso: draw around dots, a window opens to cut each segment into labelled parts\n'
                 '    (red rings = segments already broken up)',
                 fontsize=8, color='#555555', va='top')
        self.status = fig.text(0.03, 0.012, '', fontsize=10, color='#b00000', va='bottom', animated=True)
        self.animated = [self.hl, self.im, self.on_line, self.off_line, self.title, self.sub, self.feat_txt,
                         self.status]
        self._color()
        n_edited = int((self.label_now != self.label_orig).sum())
        if n_edited or self.splits:
            self.status.set_text(f'{n_edited:,} segments relabelled and {len(self.splits):,} broken up in earlier '
                                 f'sessions (from {RELABELS}, {SPLITS})')
        self._refresh_split_markers()

        self.timer = fig.canvas.new_timer(interval=a.hover_delay_ms)
        self.timer.single_shot = True
        self.timer.add_callback(self._render)
        c = fig.canvas
        c.mpl_connect('draw_event', self._on_draw)
        c.mpl_connect('motion_notify_event', self._on_move)
        c.mpl_connect('button_press_event', self._on_click)
        c.mpl_connect('key_press_event', self._on_key)
        c.mpl_connect('scroll_event', self._on_scroll)
        c.mpl_connect('pick_event', self._on_pick)
        # after our draw_event handler, so the lasso's blit background already holds the status line
        from matplotlib.widgets import LassoSelector
        self.lasso = LassoSelector(self.ax, self._on_lasso, useblit=True, props=dict(color='k', lw=1.2))
        self.lasso.set_active(False)

    def _color(self):
        """Colour the dots by self.mode: categorical (legend, rare categories drawn on top) or continuous (colorbar)."""
        from matplotlib import cm, colors
        plt, ax, cax = self.plt, self.ax, self.cax
        if ax.get_legend():
            ax.get_legend().remove()
        cax.cla()
        vis = np.ones(len(self.seg), bool)
        for col, off in self.hidden.items():
            if off:
                vis &= ~self.seg[col].astype(str).isin(off).to_numpy()
        if self.mode in ('label', 'bird'):
            v = self.seg[self.mode].astype(str).to_numpy()
            counts = pd.Series(v).value_counts()
            top = list(counts.index[:20])
            base = list(plt.get_cmap('tab20').colors)
            cmap = {l: base[k % 20] for k, l in enumerate(top)}
            rgba = np.array([cmap.get(l, (0.7, 0.7, 0.7)) for l in v])
            order = np.argsort(-counts.reindex(v).to_numpy(), kind='stable')  # frequent first -> rare on top
            off = self.hidden[self.mode]
            handles = [plt.Line2D([], [], marker='o', ls='', color=cmap[l], label=f'{l} ({counts[l]:,})',
                                  alpha=0.25 if l in off else 1) for l in top]
            if len(counts) > 20:
                handles.append(plt.Line2D([], [], marker='o', ls='', color=(0.7, 0.7, 0.7),
                                          label=f'{len(counts) - 20} others'))
            leg = ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.03, 1.0), fontsize=7, frameon=False,
                            title=self.mode, title_fontsize=8, handletextpad=0.2, borderaxespad=0)
            self._legend_cats = top
            for t, l in zip(leg.get_texts(), top):
                t.set_picker(True)
                t.set_alpha(0.3 if l in off else 1)
            cax.set_visible(False)
        else:
            v = self.seg[self.mode].to_numpy(dtype=float)
            if self.mode == 'duration_ms':
                v = np.log10(np.clip(v, 1e-3, None))
            lo, hi = np.nanpercentile(v[vis] if vis.any() else v, [2, 98])
            norm, cmap = colors.Normalize(lo, hi), plt.get_cmap('viridis')
            rgba = cmap(norm(np.nan_to_num(v, nan=lo)))
            order = np.arange(len(v))
            cax.set_visible(True)
            cb = plt.colorbar(cm.ScalarMappable(norm, cmap), cax=cax)
            cb.set_label(FEATURE_TITLES[self.mode], fontsize=8)
            cb.ax.tick_params(labelsize=7)
            if self.mode == 'duration_ms':
                ticks = [t for t in (5, 10, 20, 50, 100, 200, 500, 1000, 2000) if lo <= math.log10(t) <= hi]
                cb.set_ticks([math.log10(t) for t in ticks], labels=[str(t) for t in ticks])
        order = order[vis[order]]
        self.sc.set_offsets(self.xy[order] if len(order) else np.empty((0, 2)))
        self.sc.set_facecolors(rgba[order] if len(order) else np.empty((0, 4)))
        self.rows = np.flatnonzero(vis)  # hover candidates: only what is drawn
        self.tree = self._KDTree(self.xy[self.rows]) if len(self.rows) else None
        self.pending = None
        self.hl.set_data([], [])
        self.ax.set_title(self.base_title +
                          (f'  |  showing {len(self.rows):,}' if len(self.rows) < len(self.seg) else ''),
                          fontsize=11, loc='left')

    def _on_pick(self, e):
        """Legend click: toggle that category; right click: show only that category."""
        if self.mode not in ('label', 'bird') or e.mouseevent.button not in (1, 3):
            return
        for t, l in zip(self.ax.get_legend().get_texts(), self._legend_cats):
            if t is e.artist:
                off, cats = self.hidden[self.mode], set(map(str, self._legend_cats))
                if e.mouseevent.button == 3:
                    off.clear()
                    off.update(set(self.seg[self.mode].astype(str).unique()) - {l})
                else:
                    off.symmetric_difference_update({l})
                if len(off) >= self.seg[self.mode].nunique():  # never hide everything
                    off.clear()
                break
        else:
            return
        self._color()
        self.fig.canvas.draw_idle()

    # ---- events -------------------------------------------------------------------------------------------------------
    def _busy(self):
        tb = getattr(self.fig.canvas, 'toolbar', None)
        return tb is not None and getattr(tb, 'mode', '') != ''

    def _on_draw(self, _):
        self.bg = self.fig.canvas.copy_from_bbox(self.fig.bbox) if self._can_blit() else None
        self._draw_animated()

    def _can_blit(self):
        return getattr(self.fig.canvas, 'supports_blit', False)

    def _draw_animated(self):
        for art in self.animated:
            self.fig.draw_artist(art)

    def _blit(self):
        c = self.fig.canvas
        if self.bg is None:
            c.draw_idle()
            return
        c.restore_region(self.bg)
        self._draw_animated()
        c.blit(self.fig.bbox)

    def _nearest(self, x, y):
        if self.tree is None:
            return None
        d, i = self.tree.query((x, y))
        px = np.abs(np.diff(self.ax.transData.transform([(0, 0), (1, 0)]), axis=0)[0, 0])  # pixels per data unit
        return int(self.rows[i]) if d * px <= self.radius_px else None

    def _on_move(self, e):
        if e.inaxes is not self.ax or e.xdata is None or self._busy():
            return
        if self.lasso_on and e.button is not None:  # drawing a lasso: no hover blits over it
            return
        i = self._nearest(e.xdata, e.ydata)
        if i is None or i == self.pending:
            return
        self.pending = i
        self.hl.set_data([self.xy[i, 0]], [self.xy[i, 1]])  # the ring follows at once, the spectrogram after a pause
        self._blit()
        self.timer.stop()
        self.timer.start()

    def _render(self):
        i = self.pending
        if i is None or i == self.cur:
            return
        self.cur = i
        r = self.seg.iloc[i]
        fname = self.files.file_name[r.file_idx]
        got = self.audio.get(i, int(r.file_idx), float(r.onset_s), float(r.offset_s))
        c = (r.onset_s + r.offset_s) / 2
        dur_ms = (r.offset_s - r.onset_s) * 1000
        self.title.set_text(fname if len(fname) <= 58 else fname[:58] + '\n' + fname[58:116])
        was = self.label_orig[self.seg_rows[i]]
        lab = str(r.label) + ('' if was == str(r.label) else f' (was {was})')
        day = self.files.date[r.file_idx]
        self.sub.set_text(f'bird {r.bird}   {day if isinstance(day, str) else ""}   label {lab}   '
                          f'segment #{r.seg_idx}\n'
                          f'{r.onset_s:.3f}-{r.offset_s:.3f} s   ({dur_ms:.0f} ms)')
        parts = self.splits.get(int(self.seg_rows[i]))
        if parts:
            self.sub.set_text(self.sub.get_text() + f'\nBROKEN UP into {len(parts)} parts: ' +
                              ' | '.join('x' if d else l for _, _, l, d in parts))
        self.feat_txt.set_text('' if pd.isna(r.get('peak_freq_khz')) else
                               f'peak {r.peak_freq_khz:.2f} kHz   centroid {r.centroid_khz:.2f} kHz\n'
                               f'Wiener entropy {r.entropy:.2f}   level {r.level_db:.1f} dB')
        redraw = False
        if got is None:
            self.im.set_data(np.zeros((2, 2)))
            self.sub.set_text(self.sub.get_text() + '\n[audio file not found: pass --audio-root]')
        else:
            spec, t0, t1 = got
            nb = max(2, int(round(spec.shape[0] * min(1.0, self.fmax / (self.info['sr'] / 2000)))))
            self.im.set_data(spec[:nb])
            self.im.set_extent(((t0 - c) * 1000, (t1 - c) * 1000, 0, nb / spec.shape[0] * self.info['sr'] / 2000))
            half = max(self.window_ms / 2, dur_ms / 2 + self.audio.pad_s * 1000)
            if abs(self.sax.get_xlim()[1] - half) > 1e-6:  # long segment: the axis must grow (full redraw)
                self.sax.set_xlim(-half, half)
                redraw = True
        self.on_line.set_xdata([(r.onset_s - c) * 1000] * 2)
        self.off_line.set_xdata([(r.offset_s - c) * 1000] * 2)
        if redraw or self.bg is None:
            self.fig.canvas.draw_idle()
        else:
            self._blit()

    def _on_click(self, e):
        if e.inaxes is not self.ax or self._busy() or e.button != 1 or self.lasso_on:
            return
        i = self._nearest(e.xdata, e.ydata)
        if i is None:
            return
        r = self.seg.iloc[i]
        path = self.audio.path(int(r.file_idx)) or self.files.audio_file[r.file_idx]
        print(f'{path}\t{r.onset_s:.4f}\t{r.offset_s:.4f}\tlabel={r.label}\tbird={r.bird}\tseg={r.seg_idx}',
              flush=True)

    def _on_key(self, e):
        if self.typing:  # every key goes to the label being typed
            self._type_key(e.key)
            return
        if e.key in ('l', 'b'):
            self._toggle_lasso('relabel' if e.key == 'l' else 'split')
        elif e.key == 'escape' and self.lasso_on:
            self._toggle_lasso(self.lasso_mode)
        elif e.key == 'u':
            self._undo()
        elif e.key == 'e':
            self._set_status(export_relabels(self.dir, self.export_annotations, self.export_out_dir))
        if e.key == 'a' and any(self.hidden.values()):
            for off in self.hidden.values():
                off.clear()
            self._color()
            self.fig.canvas.draw_idle()
        if e.key == 'n' and len(self.modes) > 1:
            self.mode = self.modes[(self.modes.index(self.mode) + 1) % len(self.modes)]
            self._color()
            self.fig.canvas.draw_idle()

    def _on_scroll(self, e):
        """Wheel / trackpad zoom centred on the cursor. The hover radius stays in pixels, so a zoomed-in dense cluster
        can be explored dot by dot."""
        if e.inaxes is not self.ax or e.xdata is None:
            return
        tb = getattr(self.fig.canvas, 'toolbar', None)
        if tb is not None and not self._view_pushed:  # so the toolbar's home / back (and 'r') return to this view
            tb.push_current()
            self._view_pushed = True
        f = 0.8 ** (e.step if e.step else (1 if e.button == 'up' else -1))
        (x0, x1), (y0, y1) = self.ax.get_xlim(), self.ax.get_ylim()
        self.ax.set_xlim(e.xdata - (e.xdata - x0) * f, e.xdata + (x1 - e.xdata) * f)
        self.ax.set_ylim(e.ydata - (e.ydata - y0) * f, e.ydata + (y1 - e.ydata) * f)
        self.fig.canvas.draw_idle()

    # ---- relabelling --------------------------------------------------------------------------------------------------
    def _set_status(self, text):
        self.status.set_text(text)
        self._blit()

    def _lasso_hint(self):
        what = ('RELABEL lasso: draw around dots, then type their new label' if self.lasso_mode == 'relabel' else
                'BREAK lasso: draw around dots, then cut each segment into parts in the window that opens')
        return f'{what}    (scroll zooms; l = relabel, b = break, esc = leave)'

    def _toggle_lasso(self, mode):
        if self._busy():
            self._set_status("turn off the toolbar's pan / zoom first")
            return
        if self.lasso_on and self.lasso_mode == mode:
            self.lasso_on, self.lasso_mode = False, None
        else:
            self.lasso_on, self.lasso_mode = True, mode
        self.lasso.set_active(self.lasso_on)
        self._set_status(self._lasso_hint() if self.lasso_on else '')

    # ---- breaking segments --------------------------------------------------------------------------------------------
    def _suspend_keymaps(self):
        """Typed letters must not trigger matplotlib's save / pan / quit / ... (nested: restored by the last user)."""
        import matplotlib as mpl
        if self._km_users == 0:
            self._keymaps = {k: v for k, v in mpl.rcParams.items() if k.startswith('keymap.')}
            for k in self._keymaps:
                mpl.rcParams[k] = []
        self._km_users += 1

    def _restore_keymaps(self):
        import matplotlib as mpl
        self._km_users = max(0, self._km_users - 1)
        if self._km_users == 0 and self._keymaps:
            mpl.rcParams.update(self._keymaps)

    def _open_editor(self, rows):
        if self.editor is not None:
            self.editor.close()  # saves and closes the previous one
        self.sel_sc.set_offsets(self.all_coords[rows])
        self.editor = SplitEditor(self, rows)
        self._set_status(f'{len(rows):,} segments to break up: use the editor window (n = next)')
        self.fig.canvas.draw_idle()

    def editor_closed(self, ed):
        self._restore_keymaps()
        if self.editor is ed:
            self.editor = None
        self.sel_sc.set_offsets(np.empty((0, 2)))
        self.status.set_text(f'{len(self.splits):,} broken-up segments in total, saved to {SPLITS}    '
                             '(e = export annotation JSONs)')
        self.fig.canvas.draw_idle()

    def on_splits_changed(self):
        self.cur = None
        self._refresh_split_markers()
        tmp = self.splits_path.with_name(SPLITS + '.tmp')
        rec = [dict(row=r, file_name=self.files.file_name[self.all_file_idx[r]], parent_onset_s=self.all_onset[r],
                    parent_offset_s=self.all_offset[r], part_idx=k, onset_s=on, offset_s=off, label=lab, deleted=d)
               for r, parts in sorted(self.splits.items()) for k, (on, off, lab, d) in enumerate(parts)]
        try:
            pd.DataFrame(rec, columns=SPLIT_COLS).to_csv(tmp, index=False)  # full precision, for the JSON export
            os.replace(tmp, self.splits_path)
        except OSError as err:
            print(f'could not save {self.splits_path}: {err}', flush=True)
            self.status.set_text(f'[SPLITS NOT SAVED: {err}]')

    def _refresh_split_markers(self):
        m = np.isin(self.pool_rows, list(self.splits))
        self.split_sc.set_offsets(self.pool_xy[m] if m.any() else np.empty((0, 2)))
        self.fig.canvas.draw_idle()

    def _on_lasso(self, verts):
        """Lasso closed: select the drawn dots inside it and start typing their new label."""
        from matplotlib.path import Path as MplPath
        if len(verts) < 3:
            return
        inside = MplPath(verts).contains_points(self.pool_xy)
        if not inside.any():
            self._set_status('no dot inside the lasso.    ' + self._lasso_hint())
            return
        if self.lasso_mode == 'split':
            self._open_editor(self.pool_rows[inside])
            return
        self.sel = self.pool_rows[inside]
        self.sel_sc.set_offsets(self.pool_xy[inside])
        self.lasso.set_active(False)  # no new lasso while typing
        self.typing, self.buf = True, ''
        self._suspend_keymaps()
        self._show_prompt()
        self.fig.canvas.draw_idle()  # full redraw: the selection rings

    def _show_prompt(self):
        counts = pd.Series(self.label_now[self.sel]).value_counts()
        mix = ', '.join(f'{l}: {n}' for l, n in counts.iloc[:6].items()) + (', ...' if len(counts) > 6 else '')
        n_off = len(self.sel) - np.isin(self.sel, self.seg_rows[self.rows]).sum()  # hidden / not drawn
        n_sp = int(np.isin(self.sel, list(self.splits)).sum())
        self.status.set_text(f'{len(self.sel):,} selected ({mix})' + (f', {n_off:,} of them hidden' if n_off else '')
                             + (f', {n_sp:,} of them broken up (their parts keep their labels)' if n_sp else '')
                             + f'    new label: {self.buf}_    enter = apply, esc = cancel')

    def _type_key(self, key):
        if key is None:
            return
        if key == 'enter':
            self._end_typing(apply=True)
            return
        if key == 'escape':
            self._end_typing(apply=False)
            return
        if key == 'backspace':
            self.buf = self.buf[:-1]
        else:
            key = key[len('shift+'):] if key.startswith('shift+') else key
            if len(key) != 1 or not key.isprintable():
                return  # arrows, modifiers, ctrl+..: ignored
            self.buf += key
        self._show_prompt()
        self._blit()

    def _end_typing(self, apply):
        self._restore_keymaps()
        self.typing = False
        new, rows = self.buf.strip(), self.sel
        self.sel = np.empty(0, np.int64)
        self.sel_sc.set_offsets(np.empty((0, 2)))
        msg = 'cancelled'
        if apply and new:
            self.history.append((rows, self.label_now[rows].copy()))
            self.label_now[rows] = new
            msg = f'{len(rows):,} segments -> label {new}' + self._save_edits() + '    u: undo'
            self._sync_labels()
        if self.lasso_on:
            self.lasso.set_active(True)
            msg += '    |    ' + self._lasso_hint()
        self.status.set_text(msg)
        self.fig.canvas.draw_idle()

    def _undo(self):
        if not self.history:
            self._set_status('nothing to undo in this session')
            return
        rows, old = self.history.pop()
        self.label_now[rows] = old
        msg = f'undone: {len(rows):,} segments back to their previous labels' + self._save_edits()
        self._sync_labels()
        self.status.set_text(msg)
        self.fig.canvas.draw_idle()

    def _sync_labels(self):
        """Push label_now into the displayed table and recolour."""
        self.seg['label'] = pd.Categorical(self.label_now[self.seg_rows])
        self.cur = None  # the hover panel shows the new label next time
        self._color()

    def _save_edits(self):
        """Rewrite relabels.csv: every segments.csv row whose label differs from the built one. Returns a status
        suffix."""
        rows = np.flatnonzero(self.label_now != self.label_orig)
        df = pd.DataFrame(dict(row=rows, file_name=self.files.file_name.to_numpy()[self.all_file_idx[rows]],
                               onset_s=self.all_onset[rows], offset_s=self.all_offset[rows],
                               old_label=self.label_orig[rows], new_label=self.label_now[rows]))
        tmp = self.edits_path.with_name(RELABELS + '.tmp')
        try:
            df.to_csv(tmp, index=False)  # onset / offset at full precision, for the JSON export
            os.replace(tmp, self.edits_path)
        except OSError as err:
            print(f'could not save {self.edits_path}: {err}', flush=True)
            return f'    [NOT SAVED: {err}]'
        return f'    ({len(rows):,} relabelled in total, saved to {RELABELS})'

    def show(self):
        self.plt.show()


# ======================================================================================================================
# CLI
# ======================================================================================================================

def add_projection_args(p):
    p.add_argument('--projection', choices=['umap', 'tsne', 'pca'], default='umap')
    p.add_argument('--n-neighbors', type=int, default=15)
    p.add_argument('--min-dist', type=float, default=0.1)
    p.add_argument('--metric', default='cosine')
    p.add_argument('--fit-max', type=int, default=100_000,
                   help='scaler / PCA / UMAP are fitted on at most this many segments, the rest are transformed')
    p.add_argument('--seed', type=int, default=0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=None, metavar='CONFIG.json',
                   help='one JSON file that sets everything (see visualization_tools/example_config.json); '
                        'replaces the sub-commands below')
    sub = p.add_subparsers(dest='cmd')

    b = sub.add_parser('build', help='embed annotated segments with a trained run and project them to 2-D')
    b.add_argument('--run-dir', required=True, help='training run dir (config.json, manifest.csv, *.pt)')
    b.add_argument('--checkpoint', default=None, help='default: the best_*.pt in --run-dir')
    b.add_argument('--annotations', nargs='+', required=True, help='annotation JSON(s) {day: [{file_name, segments}]}')
    b.add_argument('--audio-root', default=None,
                   help="folder that replaces the run's data_root on this machine; also searched by file name")
    b.add_argument('--bird', default=None, help='bird name for files missing from the manifest '
                                                '(default: the annotation file name prefix)')
    b.add_argument('--dates', nargs='*', default=None,
                   help='only songs recorded on these days: YYYY-MM-DD and / or inclusive ranges FROM:TO '
                        '(e.g. 2026-09-01 2026-09-05:2026-09-10; open end: 2026-09-20:). Default: every day')
    b.add_argument('--verified-only', action='store_true', help='only human_verified songs')
    b.add_argument('--holdout-only', action='store_true', help="skip songs in the run manifest's train split")
    b.add_argument('--exclude-labels', nargs='*', default=[])
    b.add_argument('--feature-band-khz', type=float, nargs='+', default=[0.5],
                   help='band of the acoustic features: LO [HI] in kHz (default 0.5 to sr / 2)')
    b.add_argument('--features', choices=['encoder', 'projector'], default='encoder',
                   help='encoder output (default) or CosFace projector output')
    b.add_argument('--context-s', type=float, default=None, help='context per window side (default 0.25 s)')
    b.add_argument('--legacy-window', action='store_true', help='old windowing (see embed.py)')
    b.add_argument('--out-dir', default=None, help='default: <run-dir>/explorer/<birds>_step<N>[_win..]_n<max>')
    b.add_argument('--batch-windows', type=int, default=32, help='windows per forward pass (memory vs speed)')
    b.add_argument('--num-workers', type=int, default=2, help='audio-loading processes')
    b.add_argument('--checkpoint-every', type=int, default=200,
                   help='flush emb.npy and save progress.npz every N files so a crash can resume (0 = never)')
    b.add_argument('--no-resume', action='store_true', help='ignore any progress.npz and start from scratch')
    b.add_argument('--threads', type=int, default=None, help='torch CPU threads (default: torch default)')
    b.add_argument('--device', default=None, help='cuda / cpu / mps (default: cuda if available, else mps, else cpu)')
    add_projection_args(b)
    b.add_argument('--view', action='store_true', help='open the viewer when done')

    pr = sub.add_parser('project', help='re-run the 2-D projection of an existing explorer dir')
    pr.add_argument('explorer_dir')
    pr.add_argument('--labels', nargs='*', default=None,
                    help='project only these syllable labels (others get no coordinates and are not shown); '
                         'the previous projection is kept as coords_all.npy')
    add_projection_args(pr)

    v = sub.add_parser('view', help='open the interactive plot of an explorer dir')
    v.add_argument('explorer_dir')
    v.add_argument('--audio-root', default=None, help='where the wav files are on this machine, if they moved')
    v.add_argument('--color-by', default='label', help=f'label, bird or one of {", ".join(FEATURES)}')
    v.add_argument('--labels', nargs='*', default=None,
                   help='start with only these syllable labels shown (the others can be shown again from the legend)')
    v.add_argument('--birds', nargs='*', default=None, help='only these birds')
    v.add_argument('--dates', nargs='*', default=None,
                   help='only songs recorded on these days: YYYY-MM-DD and / or inclusive ranges FROM:TO')
    v.add_argument('--max-points', type=int, default=200_000, help='random subset drawn (0 = all)')
    v.add_argument('--point-size', type=float, default=3.0)
    v.add_argument('--pick-radius', type=float, default=12.0, help='pixels around the cursor that count as a hit')
    v.add_argument('--window-s', type=float, default=0.5, help='spectrogram window around the segment centre')
    v.add_argument('--pad-s', type=float, default=0.05, help='minimum context on each side of a long segment')
    v.add_argument('--fmax-khz', type=float, default=None, help='top of the spectrogram (default sr / 2)')
    v.add_argument('--hover-delay-ms', type=int, default=40, help='pause before the spectrogram is read')
    v.add_argument('--backend', default=None, help='matplotlib backend (e.g. macosx, TkAgg, QtAgg)')
    v.add_argument('--seed', type=int, default=0)

    ex = sub.add_parser('export', help="write copies of the annotation JSONs with the viewer's relabels applied")
    ex.add_argument('explorer_dir')
    ex.add_argument('--annotations', nargs='+', default=None,
                    help="annotation JSON(s) to correct (default: the ones in info.json, if they exist here)")
    ex.add_argument('--out-dir', default=None, help='default: <explorer-dir>/relabeled_annotations')
    parsers = dict(build=b, project=pr, view=v, export=ex)
    a = p.parse_args()
    if a.config:
        if a.cmd:
            p.error('give either --config or a sub-command, not both')
        run_config(a.config, parsers)
    elif a.cmd:
        run(a.cmd, a)
    else:
        p.error('give --config CONFIG.json or a sub-command (build, project, view, export)')


def run(cmd, a):
    if cmd == 'build':
        out = build_embeddings(a)
        project(out, a.projection, a.n_neighbors, a.min_dist, a.metric, a.fit_max, seed=a.seed)
        return out
    if cmd == 'project':
        project(a.explorer_dir, a.projection, a.n_neighbors, a.min_dist, a.metric, a.fit_max, seed=a.seed,
                labels=a.labels)
    elif cmd == 'export':
        print(export_relabels(a.explorer_dir, a.annotations, a.out_dir))
    else:
        Explorer(a).show()


# ======================================================================================================================
# --config: one JSON file for everything
# ======================================================================================================================

SECTIONS = ('build', 'projection', 'view', 'export')  # sections of the config; the rest of the keys are shared
SECTION_TARGETS = dict(build=['build'], projection=['build', 'project'], view=['view'], export=['export'])
META_KEYS = {'mode', 'explorer_dir', 'rebuild'}


def argv_for(parser, name, cfg, section_keys, positional=None):
    """Command line for one sub-command: shared top-level keys the sub-command knows, then its section's keys."""
    acts = parser._option_string_actions
    argv = [str(positional)] if positional else []
    items = [(k, v, False) for k, v in cfg.items() if k not in META_KEYS and k not in SECTIONS and not k.startswith('_')]
    items += [(k, v, True) for k, v in section_keys.items() if not k.startswith('_')]
    for key, val, strict in items:
        flag = '--' + key.replace('_', '-')
        act = acts.get(flag)
        if act is None:
            if strict:
                raise SystemExit(f'config: unknown setting "{key}" in section for {name} '
                                 f'(valid: {", ".join(sorted(f[2:].replace("-", "_") for f in acts if f.startswith("--") and f != "--help"))})')
            continue
        if val is None:
            continue
        if isinstance(act, argparse._StoreTrueAction):
            if val:
                argv.append(flag)
        elif isinstance(val, list):
            argv += [flag] + [str(x) for x in val]
        else:
            argv.append(f'{flag}={val}')
    return argv


def run_config(path, parsers):
    """Run what the JSON file says. mode: 'auto' (default: build the explorer dir if it does not exist yet, then
    open the viewer), 'build', 'project', 'view' or 'export'."""
    cfg = json.load(open(path))
    mode = cfg.get('mode', 'auto')
    if mode not in ('auto', 'build', 'project', 'view', 'export'):
        raise SystemExit(f'config: mode must be auto, build, project, view or export, not {mode!r}')
    known = set(META_KEYS) | set(SECTIONS)
    for parser in parsers.values():
        known |= {f[2:].replace('-', '_') for f in parser._option_string_actions if f.startswith('--')}
    bad = [k for k in cfg if k not in known and not k.startswith('_')]
    if bad:
        raise SystemExit(f'config: unknown key(s) {bad}')
    for sec in SECTIONS:
        if not isinstance(cfg.get(sec, {}), dict):
            raise SystemExit(f'config: "{sec}" must be an object')
    explorer_dir = cfg.get('explorer_dir')

    def parse(cmd, positional=None):
        keys = {}
        for sec in SECTIONS:
            if cmd in SECTION_TARGETS[sec]:
                keys.update(cfg.get(sec, {}))
        if cmd == 'build' and explorer_dir:
            keys.setdefault('out_dir', explorer_dir)
        return parsers[cmd].parse_args(argv_for(parsers[cmd], cmd, cfg, keys, positional))

    def need_dir():
        if not explorer_dir:
            raise SystemExit(f'config: mode "{mode}" needs "explorer_dir"')
        return explorer_dir

    def view_args(d):
        a = parse('view', d)
        a.export_annotations = cfg.get('export', {}).get('annotations')  # 'e' in the viewer
        a.export_out_dir = cfg.get('export', {}).get('out_dir')
        return a

    if mode == 'auto':
        built = explorer_dir and (Path(explorer_dir) / 'coords.npy').exists() and not cfg.get('rebuild')
        d = explorer_dir if built else run('build', parse('build'))
        print(f'{"opening" if built else "built"} {d}', flush=True)
        run('view', view_args(d))
    elif mode == 'build':
        run('build', parse('build'))
    elif mode == 'project':
        run('project', parse('project', need_dir()))
    elif mode == 'export':
        run('export', parse('export', need_dir()))
    else:
        run('view', view_args(need_dir()))


if __name__ == '__main__':
    main()
