"""Label a bird's songs with a per-bird classifier head on top of a trained encoder's embeddings.

Two stages, one command:
  train  (when --annotations are given) embed the bird's annotated segments with the frozen encoder of --run-dir
         (mean of the frame embeddings over each segment, same preprocessing and windowing as embed.py), fit a
         logistic-regression head (L2-normalised, standardised embeddings), score it on held-out songs, and save it to
         <run-dir>/heads/<bird>/ (or --head):
           head.npz      W (C, D), b (C,), mu (D,), sd (D,), classes; cent (K, D), cent_classes, nov_idx, nov_sim
                         (open-set rejection: syllable-class centroids and the calibration similarities to them)
           head.json     encoder checkpoint, features, windowing, segmentation, label type, classes, training songs
           metrics.json  held-out accuracy / macro-F1 on the annotated segments, and end-to-end accuracy on the
                         energy-detected segments of the held-out songs (the way labelling sees them)
           per_class.csv held-out precision / recall / F1 per label
           metrics_plots.png, rates.csv, heldout_predictions.npz  per-label F1 / TPR / FPR / FNR bars and the confusion
                         matrix of the held-out segments (counts and row-normalised), with the numbers behind them
         Background class (on unless --no-background): the head also learns a label --bg-label (-1) for what is not a
         syllable. Its examples are cut from the frames of the annotated songs that are in no annotated segment and
         have no energy above --bg-min-hz (2000 Hz: quiet or low-frequency only, so an unannotated syllable is not
         taken for background), at least --bg-margin-ms from both; the pieces get the lengths of the annotated
         syllables, and there are at most --bg-max-frac times as many as segments of the largest label.
         Learned segmenter (default; --segmenter energy for none): a per-frame "inside a syllable" / "gap" classifier
         on the same frame embeddings (frame_segmenter.py), fitted on most training songs, its decoding tuned on the
         rest (--seg-val-frac) and scored with the energy segmenter on the held-out songs (metrics seg_learned_* /
         seg_energy_*); saved as segmenter.npz, used by labelling in place of the energy segmenter.
         Retraining replaces the head (the previous one is kept in head.prev/). Training pools the annotated
         segments over frames [floor(onset), ceil(offset) + 1) like embed.py / zero_shot_label.gold_frames; labelling
         pools the detected segments over their frames [f0, f1) as zero_shot_label.py does.
  label  find the bird's wavs under <data-dir>/<bird>/<day folder>/... for --dates (day folders named 2026-09-15 or
         RO_2026-09-15; no_song/ and ._ files are skipped), segment every song with the head's learned segmenter (or,
         for a head without one or with --segmenter energy, the energy segmenter of zero_shot_label.py), classify
         each segment with the head and write an annotation JSON in the lab's format:
           {"2026-11-18": [{"file_name": "...wav", "human_verified": false,
                            "segments": [[onset_s, offset_s, label, confidence], ...]}, ...]}
         Without --annotations the head is found by bird name in <run-dir>/heads/<bird>/ (only --head when it is
         given); a head trained for another bird is refused unless --allow-other-bird. Labelling always
         uses the head's own encoder checkpoint, features, windowing and segmentation settings.
         Open-set rejection (new syllable types, --novelty-quantile, 0 = off): a segment the head does not call
         background is compared (cosine, in the head's standardised L2-normalised space) with the centroid of every
         syllable class; if its similarity to the nearest one is below the --novelty-quantile quantile of that
         class's calibration similarities (the energy-detected segments of the annotated songs mostly covered by
         that label, so the thresholds match the segments labelling sees), it is a type the head never saw and is labelled --novelty-prefix (0) + the
         nearest label: near 2 -> "02", near 5 -> "05" (written as strings, so the lab's integer readers would take
         "02" for 2: relabel them before training on the file). Held-out scores: novel_frac_known (known syllables
         called new) and novel_frac_unseen_label (segments of labels the head never learnt, called new), both on the
         held-out songs' detected segments.
         Otherwise, segments whose confidence is below --min-confidence get --unknown-label (999) or are dropped.
         Segments the head calls background are dropped (--background-segments keep: written with the background
         label).

Examples:
  python head_label.py --run-dir logs/ssl_mae/mae_patch_8birds_2026_12_08_04_10_42 --bird RO \\
      --data-dir "/Volumes/Extreme Pro" --annotations "/Volumes/Extreme Pro/RO/RO_annotation_merged.json" \\
      --dates 2026-11-28:2026-12-07
  python head_label.py --run-dir logs/ssl_mae/mae_patch_8birds_2026_12_08_04_10_42 --bird RO \\
      --data-dir "/Volumes/Extreme Pro" --dates 2026-11-18          # reuses <run-dir>/heads/RO
  python head_label.py --config visualization_tools/head_label_config.json
GUI: python visualization_tools/head_label_gui.py
"""

import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from frame_segmenter import FrameSegmenter, frame_targets, seg_scores
from visualization_tools.embedding_explorer import (DATE_RE, _as_label_type, argv_for, date_filter, is_hidden,
                                                     read_annotations, song_date)

# energy segmentation of a new head: loudness = mean of the 6 loudest bins of 1-10 kHz per frame (a tonal syllable is
# not diluted by the empty bins around its harmonics), hysteresis 0.5 / 0.35. On 60 annotated RO songs this cut 93 % of
# the syllables into exactly one segment, against 26 % for the old band mean at alpha 0.3 (LEGACY_SEG, still used by
# heads trained before, whose head.json has no 'envelope').
SEG_DEFAULTS = dict(band_hz=[1000.0, 10000.0], alpha=0.5, alpha_low=0.35, envelope='topk', topk=6, min_dur_ms=8.0,
                    min_gap_ms=4.0)
LEGACY_SEG = dict(envelope='mean', alpha_low=None)
IGNORE_LABEL_ABOVE = 996  # data/birdsong_datasets.py: integer labels above it (997-999) are ignored in training
EXCLUDED_DIRS = ('no_song',)  # folders (below the day folder) whose wavs are not songs


# ======================================================================================================================
# data layout (no torch: used by the GUI)
# ======================================================================================================================

def bird_dir(data_dir, bird) -> Path:
    """<data_dir>/<bird>, or data_dir itself when it is the bird's folder."""
    d = Path(data_dir)
    if (d / bird).is_dir():
        return d / bird
    if d.name == bird and d.is_dir():
        return d
    raise SystemExit(f'no folder for bird {bird!r} in {d} (expected {d / bird})')


def list_days(bdir) -> dict:
    """{'YYYY-MM-DD': [day folder, ...]} from the immediate subfolders whose name contains a date (2026-09-15 and
    RO_2026-09-15 both count; two folders of the same day are merged)."""
    days = {}
    try:
        subs = sorted(Path(bdir).iterdir())
    except OSError:
        return days
    for p in subs:
        if p.name.startswith(('.', '$')) or not p.is_dir():
            continue
        m = DATE_RE.search(p.name)
        if m:
            days.setdefault(m.group(), []).append(p)
    return dict(sorted(days.items()))


def list_birds(data_dir) -> list:
    """Subfolders of data_dir that hold day folders."""
    try:
        subs = sorted(Path(data_dir).iterdir())
    except OSError:
        return []
    return [p.name for p in subs if p.is_dir() and not p.name.startswith(('.', '$')) and list_days(p)]


def _keep(path, root) -> bool:
    """Not a ._ file and not under a ._ or no_song folder, judged on the path below root (the day / bird folder)."""
    parts = Path(path).relative_to(root).parts
    return not any(p.startswith('._') for p in parts) and not any(x in p for p in parts[:-1] for x in EXCLUDED_DIRS)


def find_wavs(bdir, dates=None, days=None) -> list:
    """[(day, wav path)] of the bird's recordings on the days kept by --dates specs and/or in the set `days`, sorted
    by file name and deduplicated by it. Searches only inside the selected day folders; a bird without day folders
    is searched recursively and the day taken from the file name."""
    keep = date_filter(dates) if dates else (lambda d: True)
    want = (lambda d: keep(d) and (days is None or d in days))
    folders = list_days(bdir)
    out = {}
    if folders:
        for day, dirs in folders.items():
            if not want(day):
                continue
            for d in dirs:
                for f in d.rglob('*.wav'):
                    if _keep(f, d):
                        out.setdefault(f.name, (day, f))
    else:
        for f in Path(bdir).rglob('*.wav'):
            day = song_date(None, f.name)
            if _keep(f, bdir) and day and want(day):
                out.setdefault(f.name, (day, f))
    return [out[k] for k in sorted(out)]


# ======================================================================================================================
# head location (no torch: used by the GUI)
# ======================================================================================================================

def default_head_dir(run_dir, bird) -> Path:
    return Path(run_dir) / 'heads' / bird


def head_location(run_dir, bird, head=None) -> Path:
    """Where the bird's head is saved / looked up: --head if given, else <run_dir>/heads/<bird>."""
    return Path(head) if head else default_head_dir(run_dir, bird)


def find_head(run_dir, bird, head=None):
    """The head dir if it holds head.json, else None. An explicit --head is the only place looked at."""
    if head:
        return Path(head) if (Path(head) / 'head.json').is_file() else None
    if run_dir and (default_head_dir(run_dir, bird) / 'head.json').is_file():
        return default_head_dir(run_dir, bird)
    return None


def head_summary(head_dir) -> str:
    """One line about a saved head, from head.json."""
    m = json.load(open(Path(head_dir) / 'head.json'))
    met = m.get('metrics', {})
    acc = f"held-out acc {met['acc']:.2f}" if met.get('acc') is not None else 'no held-out score'
    if met.get('e2e_acc') is not None:
        acc += f", end-to-end {met['e2e_acc']:.2f}"
    bg = f" (+ background {m['background']['label']})" if m.get('background') else ''
    sg = (m.get('segmenter') or {}).get('type', 'energy')
    return (f"trained {m.get('created', '?')[:16].replace('T', ' ')} | {len(m.get('classes', []))} labels{bg} | "
            f"{sg} segmenter | {acc} | "
            f"{m.get('n_songs', '?')} songs | step {m.get('step', '?')} {m.get('features', '')}")


def annotation_label_type(paths) -> str:
    """'int' if every segment label in the JSONs is an integer (the lab's format), else 'str'."""
    for p in paths:
        for entries in json.load(open(p)).values():
            for e in entries:
                for s in e.get('segments', []):
                    if len(s) < 3 or isinstance(s[2], bool) or not isinstance(s[2], int):
                        return 'str'
    return 'int'


# ======================================================================================================================
# the head
# ======================================================================================================================

def l2n(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


class SegmentHead:
    """Multinomial logistic regression on L2-normalised, standardised segment embeddings, stored as numpy arrays so
    labelling needs no sklearn."""

    def __init__(self, classes, label_type, mu, sd, W, b):
        self.classes, self.label_type = [str(c) for c in classes], label_type
        self.mu, self.sd, self.W, self.b = (np.asarray(v, np.float32) for v in (mu, sd, W, b))
        self.cent, self.cent_classes, self.nov_idx, self.nov_sim = None, [], None, None  # open-set (fit_novelty)

    def _prep(self, X):
        return (l2n(np.asarray(X, np.float32)) - self.mu) / self.sd

    # open-set rejection: a segment far from every class centroid is a new type, labelled as its nearest class with
    # a prefix (see label_songs). Space: the head's standardised features, L2-normalised; similarity = cosine.
    def unit(self, X):
        return l2n(self._prep(X))

    def fit_novelty(self, X, y, Xd=None, yd=None, exclude=()):
        """Centroids of the syllable classes (background excluded) from the annotated segments X, y, and the cosine
        similarity of every calibration segment to its own class centroid; the rejection thresholds are quantiles of
        these, chosen when labelling. Calibration segments Xd, yd: the energy-detected segments of the annotated
        songs with the annotated label covering most of them, i.e. what labelling sees (detected boundaries split
        and merge syllables, so they sit further from the centroids than the annotated ones); default X, y."""
        y = np.asarray(y).astype(str)
        if Xd is None or not len(Xd):
            Xd, yd = X, y
        yd = np.asarray(yd).astype(str)
        ex = set(map(str, exclude))
        self.cent_classes = [c for c in self.classes if c not in ex and (y == c).any() and (yd == c).any()]
        if not self.cent_classes:
            self.cent = None
            return
        Z = self.unit(X)
        self.cent = l2n(np.stack([Z[y == c].mean(0) for c in self.cent_classes])).astype(np.float32)
        idx = {c: i for i, c in enumerate(self.cent_classes)}
        m = np.isin(yd, self.cent_classes)
        self.nov_idx = np.array([idx[c] for c in yd[m]], dtype=np.int64)
        self.nov_sim = (self.unit(Xd[m]) * self.cent[self.nov_idx]).sum(1).astype(np.float32)

    @property
    def has_novelty(self):
        return self.cent is not None

    def novelty_thresholds(self, q):
        """(K,) per class: the q quantile of its training segments' similarity to its centroid."""
        return np.array([np.quantile(self.nov_sim[self.nov_idx == k], q) for k in range(len(self.cent_classes))])

    def nearest(self, X):
        """(index into cent_classes, cosine similarity) of each segment's nearest class centroid."""
        S = self.unit(X) @ self.cent.T
        k = S.argmax(1)
        return k, S[np.arange(len(k)), k]

    def predict_proba(self, X):
        z = self._prep(X) @ self.W.T + self.b
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    def predict(self, X):
        return np.asarray(self.classes, dtype=object)[self.predict_proba(X).argmax(1)]

    @classmethod
    def fit(cls, X, y, label_type, C=1.0, balanced=False):
        from sklearn.linear_model import LogisticRegression
        Xn = l2n(np.asarray(X, np.float32))
        mu, sd = Xn.mean(0), Xn.std(0) + 1e-6
        clf = LogisticRegression(C=C, max_iter=2000, class_weight='balanced' if balanced else None)
        clf.fit((Xn - mu) / sd, np.asarray(y, dtype=str))
        W, b = clf.coef_, clf.intercept_
        if len(clf.classes_) == 2:  # binary: one row; softmax([0, z]) = sigmoid(z)
            W, b = np.vstack([np.zeros_like(W), W]), np.r_[0.0, b]
        return cls(list(clf.classes_), label_type, mu, sd, W, b)

    def cast(self, label):
        return _as_label_type(str(label), 0 if self.label_type == 'int' else '')

    def save(self, d, meta):
        """Writes head.npz and head.json into d (a fresh folder: see install_head)."""
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        nov = (dict(cent=self.cent, cent_classes=np.array(self.cent_classes, dtype=str), nov_idx=self.nov_idx,
                    nov_sim=self.nov_sim) if self.has_novelty else {})
        np.savez(d / 'head.npz', W=self.W, b=self.b, mu=self.mu, sd=self.sd, classes=np.array(self.classes, dtype=str),
                 **nov)
        json.dump(meta, open(d / 'head.json', 'w'), indent=2, default=str)

    @classmethod
    def load(cls, d):
        d = Path(d)
        meta = json.load(open(d / 'head.json'))
        z = np.load(d / 'head.npz')
        head = cls([str(c) for c in z['classes']], meta.get('label_type', 'str'), z['mu'], z['sd'], z['W'], z['b'])
        if 'cent' in z.files:  # heads trained before open-set rejection have no centroids
            head.cent, head.cent_classes = z['cent'], [str(c) for c in z['cent_classes']]
            head.nov_idx, head.nov_sim = z['nov_idx'], z['nov_sim']
        return head, meta


# ======================================================================================================================
# encoder and song embedding (torch, imported lazily)
# ======================================================================================================================

_ENCODERS = {}


def load_run_encoder(run_dir, checkpoint, features, context_s, legacy, device, threads=None):
    """The run's encoder and everything needed to embed a song like embed.py does (cached per checkpoint)."""
    from types import SimpleNamespace
    import torch
    from torchaudio.transforms import Spectrogram, AmplitudeToDB
    from embed import encoder_precision, load_encoder
    from data.windowing import window_frames, window_info

    run_dir = Path(run_dir)
    cfg = json.load(open(run_dir / 'config.json'))
    if checkpoint:
        ckpt_path = Path(checkpoint)
    else:
        best = sorted(run_dir.glob('best_*.pt'))
        if not best:
            raise SystemExit(f'no best_*.pt in {run_dir}: pass --checkpoint')
        ckpt_path = best[0]
    key = (str(ckpt_path.resolve()), features, context_s, legacy, device, encoder_precision(device))
    if key in _ENCODERS:
        return _ENCODERS[key]
    torch.set_num_threads(threads or min(16, os.cpu_count()))
    torch.set_grad_enabled(False)
    encoder, ckpt_info = load_encoder(ckpt_path, cfg, device, features)
    sr, hop, n_fft = cfg['sr'], cfg['hop_length'], cfg['n_fft']
    frame_s = hop / sr
    core, ctx = window_frames(cfg['sample_dur'], sr, hop, context_s, legacy)
    emb_dim = (int(encoder.emb_dim) if getattr(encoder, 'wave_input', False)  # DAE / SongMAE (dae/, songmae/)
               else int(encoder(torch.zeros(1, 8, cfg['input_dim'], device=device)).shape[-1]))
    E = SimpleNamespace(encoder=encoder, cfg=cfg, run_dir=run_dir, ckpt_path=ckpt_path, ckpt_info=ckpt_info, sr=sr,
                        hop=hop, n_fft=n_fft, frame_s=frame_s, core=core, ctx=ctx, legacy=legacy, features=features,
                        context_s=context_s, device=device, emb_dim=emb_dim,
                        win=window_info(core, ctx, legacy, frame_s),
                        spec_fn=Spectrogram(n_fft=n_fft, hop_length=hop, power=2).to(device),
                        db_fn=AmplitudeToDB('power', top_db=80).to(device))
    print(f'encoder {ckpt_path} {ckpt_info} features={features} dim={emb_dim} device={device}\n'
          f'windows {E.win}', flush=True)
    _ENCODERS[key] = E
    return E


def iter_songs(E, paths, num_workers=2, batch_windows=64):
    """Yields (i, h (T, D) numpy frame embeddings, s (T, F) per-song min-max dB spectrogram) per readable song."""
    from torch.utils.data import DataLoader
    from zero_shot_label import embed_song

    loader = DataLoader(_SafeWavs([str(p) for p in paths], E.sr), batch_size=None, num_workers=num_workers,
                        prefetch_factor=4 if num_workers else None)
    for i, x in loader:
        if isinstance(x, str) or len(x) < E.n_fft:
            print(f'[WARN] skipped unreadable or too short song {paths[i]}: {x if isinstance(x, str) else len(x)}',
                  flush=True)
            continue
        try:
            h, s = embed_song(x.to(E.device), E.encoder, E.spec_fn, E.db_fn, E.core, E.ctx, batch_windows, E.legacy)
        except RuntimeError as e:  # a very long song can exhaust GPU memory: retry with small batches
            if 'out of memory' not in str(e):
                raise
            import torch
            if hasattr(torch, 'mps') and str(E.device).startswith('mps'):
                torch.mps.empty_cache()
            print(f'[WARN] out of memory on {paths[i]} ({len(x) / E.sr:.0f} s): retrying with batch_windows=2',
                  flush=True)
            try:
                h, s = embed_song(x.to(E.device), E.encoder, E.spec_fn, E.db_fn, E.core, E.ctx, 2, E.legacy)
            except RuntimeError as e2:
                if 'out of memory' not in str(e2):
                    raise
                if str(E.device).startswith('mps'):
                    import torch
                    torch.mps.empty_cache()
                print(f'[WARN] skipped {paths[i]}: too long for GPU memory', flush=True)
                continue
        yield i, h.cpu().numpy(), s


class _SafeWavs:
    """embed.WavDataset that returns (i, error string) for a song it cannot read (module level: picklable)."""

    def __init__(self, files, sr):
        from embed import WavDataset
        self.ds = WavDataset(files, sr)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        try:
            return self.ds[i]
        except Exception as err:  # noqa: BLE001 (corrupt / truncated wav)
            return i, repr(err)


POOL_DIM = {'mean': lambda D: D, 'stats': lambda D: 5 * D + 1, 'stats_ctx': lambda D: 7 * D + 1}
CTX_FRAMES = 25  # stats_ctx: the mean of up to this many frames on each side of the segment (50 ms at 2 ms frames)


def _stats(x):
    """[mean, std, mean of each third, log n frames] of x (n, D): the syllable's shape and length, not just its
    average (most useful for a low-dimensional encoder such as the 16-D DAE)."""
    n = len(x)
    cuts = np.linspace(0, n, 4).round().astype(int)
    thirds = [x[cuts[k]:max(cuts[k + 1], cuts[k] + 1)].mean(0) for k in range(3)]
    return np.concatenate([x.mean(0), x.std(0), *thirds, [np.log(n)]])


def _side(x, D):
    return x.mean(0) if len(x) else np.zeros(D, np.float32)


def pool(h, ranges, how='mean'):
    """(n, D') embedding of each (f0, f1) frame range of h (T, D): mean (D' = D), stats (D' = 5 D + 1, _stats) or
    stats_ctx (stats + the mean of the CTX_FRAMES frames before and after the segment, D' = 7 D + 1)."""
    D = h.shape[1]
    if not len(ranges):
        return np.zeros((0, POOL_DIM[how](D)), np.float32)
    if how == 'mean':
        return np.stack([h[f0:f1].mean(0) for f0, f1 in ranges]).astype(np.float32)
    if how == 'stats':
        return np.stack([_stats(h[f0:f1]) for f0, f1 in ranges]).astype(np.float32)
    return np.stack([np.concatenate([_stats(h[f0:f1]), _side(h[max(0, f0 - CTX_FRAMES):f0], D),
                                     _side(h[f1:f1 + CTX_FRAMES], D)]) for f0, f1 in ranges]).astype(np.float32)


def seg_params(a, meta=None):
    """Segmentation settings: the command line's, else the head's (labelling), else SEG_DEFAULTS (a head saved before
    the top-k envelope keeps the band mean and no hysteresis)."""
    saved = (meta or {}).get('segmentation') or {}
    base = {**SEG_DEFAULTS, **(LEGACY_SEG if saved and 'envelope' not in saved else {}), **saved}
    sp = {k: (list(getattr(a, k)) if k == 'band_hz' else getattr(a, k)) if getattr(a, k, None) is not None
          else base[k] for k in SEG_DEFAULTS}
    if getattr(a, 'no_hysteresis', False):
        sp['alpha_low'] = None
    return sp


def detect(E, s, sp):
    from zero_shot_label import energy_segments
    return energy_segments(s, E.sr, E.n_fft, E.frame_s, tuple(sp['band_hz']), sp['alpha'], min_dur_ms=sp['min_dur_ms'],
                           min_gap_ms=sp['min_gap_ms'], envelope=sp['envelope'], topk=sp['topk'],
                           alpha_low=sp['alpha_low'])


def background_mask(E, s, gold, T, a):
    """(T,) frames that may serve as background: in no annotated segment and quiet above --bg-min-hz, at least
    --bg-margin-ms away from both (data/silence.py, shared with the CosFace trainer)."""
    from data.silence import background_mask as bg_mask
    ann = np.zeros(T, bool)
    for f0, f1, *_ in gold:
        ann[f0:f1] = True
    return bg_mask(s, ann, E.sr, E.n_fft, E.frame_s, a.bg_min_hz, a.bg_alpha, a.bg_margin_ms, a.bg_envelope, a.topk_bg)


def cut_chunks(mask, lengths, rng):
    """[(f0, f1)] consecutive pieces of the runs of mask, each as long as a random one of lengths (frames)."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    out = []
    for r0, r1 in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        p = int(r0)
        while True:
            n = int(rng.choice(lengths))
            if p + n > r1:
                break
            out.append((p, p + n))
            p += n
    return out


# ======================================================================================================================
# train
# ======================================================================================================================

def _scores(y_true, y_pred):
    import warnings
    from sklearn import metrics as skm
    warnings.filterwarnings('ignore', message='y_pred contains classes not in y_true')
    return dict(acc=float(skm.accuracy_score(y_true, y_pred)),
                macro_f1=float(skm.f1_score(y_true, y_pred, average='macro', zero_division=0)),
                balanced_acc=float(skm.balanced_accuracy_score(y_true, y_pred)))


def class_rates(y_true, y_pred):
    """Confusion matrix and per-class one-vs-rest rates (tpr = recall, fnr, fpr, precision, f1, support) of the held-out
    segments. Rows of the matrix are the true labels, columns the predicted ones."""
    from sklearn import metrics as skm
    labels = sorted({*map(str, y_true), *map(str, y_pred)}, key=lambda l: (not l.lstrip('-').isdigit(),
                    int(l) if l.lstrip('-').isdigit() else 0, l))
    cm = skm.confusion_matrix(np.asarray(y_true).astype(str), np.asarray(y_pred).astype(str), labels=labels)
    tp = np.diag(cm).astype(float)
    fn, fp = cm.sum(1) - tp, cm.sum(0) - tp
    tn = cm.sum() - tp - fn - fp
    d = lambda n, m: np.divide(n, m, out=np.zeros_like(n, dtype=float), where=m > 0)
    rates = pd.DataFrame(dict(label=labels, support=cm.sum(1), tpr=d(tp, tp + fn), fnr=d(fn, tp + fn),
                              fpr=d(fp, fp + tn), precision=d(tp, tp + fp)))
    rates['f1'] = d(2 * rates.precision * rates.tpr, rates.precision + rates.tpr)
    return labels, cm, rates


def plot_head_metrics(y_true, y_pred, out_png, title=''):
    """metrics_plots.png: per-class F1 / TPR / FPR / FNR bars and the confusion matrix (counts and row-normalised)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels, cm, r = class_rates(y_true, y_pred)
    n = len(labels)
    fig = plt.figure(figsize=(max(18, 0.45 * n + 10), 22))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 3])
    x = np.arange(n)
    for i, (k, name, col) in enumerate((('f1', 'F1', 'tab:blue'), ('tpr', 'TPR (recall)', 'tab:green'),
                                        ('fpr', 'FPR', 'tab:red'), ('fnr', 'FNR (miss rate)', 'tab:orange'))):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        ax.bar(x, r[k], color=col)
        ax.set_xticks(x, labels, rotation=90, fontsize=7)
        ax.set_ylim(0, 1)
        ax.set_title(f'{name} per label (macro {r[k].mean():.3f})')
        ax.grid(axis='y', alpha=.3)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    for j, (M, name, fmt) in enumerate(((cm, 'confusion matrix (counts)', 'd'), (cmn, 'confusion matrix (row-normalised)', '.2f'))):
        ax = fig.add_subplot(gs[2, j])
        im = ax.imshow(M, cmap='viridis', norm=matplotlib.colors.LogNorm(vmin=1, vmax=max(M.max(), 2)) if j == 0 else None)
        ax.set_xticks(x, labels, rotation=90, fontsize=7), ax.set_yticks(x, labels, fontsize=7)
        ax.set_xlabel('predicted'), ax.set_ylabel('true'), ax.set_title(name)
        fig.colorbar(im, ax=ax, fraction=.046)
        if n <= 40:
            for a_ in range(n):
                for b_ in range(n):
                    if M[a_, b_]:
                        ax.text(b_, a_, format(M[a_, b_], fmt), ha='center', va='center', fontsize=5, color='w')
    fig.suptitle(f'{title}  held-out acc {np.mean(np.asarray(y_true).astype(str) == np.asarray(y_pred).astype(str)):.3f}, '
                 f'{len(y_true)} segments', fontsize=14)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return r


def train_head(a) -> Path:
    from sklearn import metrics as skm
    from zero_shot_label import gold_frames
    if not a.run_dir:
        raise SystemExit('training a head needs --run-dir (the encoder)')
    t0 = time.time()
    label_type = annotation_label_type(a.annotations)
    songs = read_annotations(a.annotations, a.verified_only, a.exclude_labels or [], a.train_dates)
    if a.merge_labels:
        mp = {}
        for spec in a.merge_labels:
            src, _, dst = spec.partition(':')
            if not dst:
                raise SystemExit(f'--merge-labels wants SRC:DST, got {spec!r}')
            mp[src.strip()] = dst.strip()
        songs = [(n, b, v, [(on, off, mp.get(l, l)) for on, off, l in sg], d) for n, b, v, sg, d in songs]
        print(f'merged labels (annotations, before training): {mp}', flush=True)
    if not songs:
        raise SystemExit('no annotated song with segments in --annotations' +
                         (f' on --train-dates {" ".join(a.train_dates)}' if a.train_dates else ''))
    ignored = (lambda l: label_type == 'int' and int(l) > IGNORE_LABEL_ABOVE)
    bg, bg_lab = not a.no_background, str(a.bg_label).strip()
    if bg:
        if label_type == 'int':
            try:
                bg_lab = str(int(bg_lab))
            except ValueError:
                raise SystemExit(f'--bg-label {a.bg_label!r} must be an integer: the labels are integers')
        if bg_lab in {str(sg[2]) for s in songs for sg in s[3]}:
            raise SystemExit(f'--bg-label {bg_lab} is a label of the annotations: choose another one')
    bdir = bird_dir(a.data_dir, a.bird)
    wavs = {p.name: p for _, p in find_wavs(bdir, days={s[4] for s in songs if s[4]})}
    found = [s for s in songs if s[0] in wavs]
    print(f'{len(songs)} annotated songs, {len(found)} found under {bdir} ({len(songs) - len(found)} without audio)',
          flush=True)
    if not found:
        raise SystemExit(f'none of the annotated songs was found under {bdir}: is --data-dir / --bird right?')
    rng = np.random.default_rng(a.seed)
    if a.max_train_songs and len(found) > a.max_train_songs:
        found = [found[i] for i in sorted(rng.choice(len(found), a.max_train_songs, replace=False))]
    n_test = max(1, int(round(a.test_frac * len(found)))) if len(found) >= 5 and a.test_frac > 0 else 0
    is_test = np.zeros(len(found), bool)
    is_test[rng.choice(len(found), n_test, replace=False)] = True
    if not n_test:
        print('[WARN] fewer than 5 songs (or --test-frac 0): no held-out evaluation', flush=True)
    # learned segmenter (frame_segmenter.py): fitted on the "fit" songs, its decoding tuned on the "val" songs (both are
    # training songs of the head), scored on the held-out songs. The songs are embedded in that order (fit, val,
    # test), so the segmenter is fitted as soon as the fit songs are done and no embedding has to be kept.
    learned = a.segmenter != 'energy'
    is_val = np.zeros(len(found), bool)
    if learned:
        tr_idx = np.flatnonzero(~is_test)
        n_val = int(round(a.seg_val_frac * len(tr_idx))) if len(tr_idx) >= 4 else 0
        is_val[rng.choice(tr_idx, n_val, replace=False)] = True
        order = np.r_[np.flatnonzero(~is_test & ~is_val), np.flatnonzero(is_val), np.flatnonzero(is_test)]
        found, is_test, is_val = [found[k] for k in order], is_test[order], is_val[order]
        print(f'learned segmenter: fitted on {int((~is_test & ~is_val).sum())} songs, decoding tuned on '
              f'{int(is_val.sum())}, scored on the {n_test} held-out songs', flush=True)

    E = load_run_encoder(a.run_dir, a.checkpoint, a.features, a.context_s, a.legacy_window, a.device, a.threads)
    sp = seg_params(a)
    X, y, song_of, ev = [], [], [], []  # ev: per test song (gold frame labels, detected ranges, their embeddings)
    syl_len = []  # frame lengths of the annotated segments: the background pieces get the same lengths
    Xd, yd, dsong_of = [], [], []  # detected segments with their majority annotated label (open-set calibration)
    SX, SY, seg_val, seg_test, seg, seg_info = [], [], [], [], None, None  # learned segmenter

    def fit_segmenter():
        nonlocal seg, seg_info
        if not SX:
            return
        Xf, Yf = np.concatenate(SX).astype(np.float32), np.concatenate(SY)
        SX.clear(), SY.clear()
        if Yf.min() == Yf.max():
            print('[WARN] segmenter frames are all one class: using the energy segmenter', flush=True)
            return
        t1 = time.time()
        seg = FrameSegmenter.fit(Xf, Yf, hidden=a.seg_hidden, seed=a.seed)
        seg_info = dict(n_fit_frames=int(len(Yf)), inside_frac=float(Yf.mean()))
        print(f'segmenter fitted on {len(Yf)} frames ({Yf.mean():.2f} inside) in {time.time() - t1:.0f} s', flush=True)

    def tune_segmenter():
        nonlocal seg_val
        if seg is not None and seg_val and 'chosen' not in seg_info:
            seg_info.update(seg.tune(seg_val))
            print(f"segmenter decoding {seg_info['chosen']}: {seg_info['val_clean_1to1']:.3f} of the val syllables cut "
                  f"cleanly (default decoding {seg_info['val_clean_1to1_default_decoding']:.3f})", flush=True)
            seg_val = []

    for n, (i, h, s) in enumerate(iter_songs(E, [wavs[f[0]] for f in found], a.num_workers, a.batch_windows), 1):
        T = h.shape[0]
        gold = gold_frames(found[i][3], E.frame_s, T)
        phase = 'test' if is_test[i] else 'val' if is_val[i] else 'fit'
        if learned and phase == 'fit':
            k = rng.choice(T, min(T, a.seg_frames_per_song), replace=False)
            SX.append(h[k].astype(np.float16))
            SY.append(frame_targets([sg[:2] for sg in found[i][3]], E.frame_s, T, a.seg_shrink)[k])
        elif learned and seg is None and SX:
            fit_segmenter()
        if learned and phase == 'test':
            tune_segmenter()
        keep = [(f0, f1, lab) for f0, f1, lab, *_ in gold if not ignored(lab)]
        if keep:
            X.append(pool(h, [(f0, f1) for f0, f1, _ in keep], a.pool))
            y += [lab for *_, lab in keep]
            song_of += [i] * len(keep)
            syl_len += [f1 - f0 for f0, f1, _ in keep]
        if bg and syl_len:
            ch = cut_chunks(background_mask(E, s, gold, T, a), syl_len, rng)
            if ch:
                X.append(pool(h, ch, a.pool))
                y += [bg_lab] * len(ch)
                song_of += [i] * len(ch)
        gl = np.full(T, '', dtype=object)
        for f0, f1, lab, *_ in gold:
            gl[f0:f1] = lab
        gold_ff = [(f0, f1) for f0, f1, *_ in gold]
        if seg is not None and phase == 'val':
            seg_val.append((seg.proba(h), gold_ff))
        segs = seg.segments(h) if seg is not None else detect(E, s, sp)
        if phase == 'test':
            seg_test.append(((segs if seg is not None else None), detect(E, s, sp), gold_ff, T))
        if learned and phase == 'fit':
            segs = []  # the calibration set comes from the songs the learned segmenter cut (val and test)
        Hd = pool(h, segs or [], a.pool)
        # detected segments mostly covered by one annotated label: the open-set calibration set
        for (f0, f1), hd in zip(segs, Hd):
            v = [l for l in gl[f0:f1] if l]
            if len(v) * 2 >= f1 - f0:
                Xd.append(hd), yd.append(Counter(v).most_common(1)[0][0]), dsong_of.append(i)
        if is_test[i]:
            ev.append(dict(gl=gl, segs=segs, X=Hd))
        if n % 25 == 0 or n == len(found):
            el = time.time() - t0
            print(f'{n}/{len(found)} songs embedded, {len(y)} segments | {el / 60:.1f} min', flush=True)
    if not X:
        raise SystemExit('no usable annotated segment (all labels ignored or excluded?)')
    if learned and seg is None:  # every song was a fit song (no val / test songs)
        fit_segmenter()
    tune_segmenter()
    if seg is not None and seg_test:
        seg_info['test'] = {'learned': seg_scores([(d, g, T) for d, _, g, T in seg_test if d is not None]),
                            'energy': seg_scores([(e, g, T) for _, e, g, T in seg_test])}
        print('segmentation of the held-out songs: ' + '; '.join(
            f"{k} clean {v['clean_1to1']:.3f} merged {v['merged']:.3f} split {v['split']:.3f} missed {v['missed']:.3f}"
            for k, v in seg_info['test'].items()), flush=True)
    X, y, song_of = np.concatenate(X), np.asarray(y, dtype=object), np.asarray(song_of)
    Xd = np.stack(Xd) if Xd else np.zeros((0, X.shape[1]), np.float32)
    yd, dtest = np.asarray(yd, dtype=object).astype(str), is_test[np.asarray(dsong_of, dtype=np.int64)]
    n_bg_found = int((y == bg_lab).sum()) if bg else 0
    if bg:
        is_bg = y == bg_lab
        if not n_bg_found:
            print('[WARN] no background frames found (no quiet stretch below --bg-min-hz?): head without background',
                  flush=True)
        elif (~is_bg).any():
            cap = max(1, int(round(a.bg_max_frac * max(Counter(y[~is_bg]).values()))))
            if n_bg_found > cap:
                keep_m = np.ones(len(y), bool)
                keep_m[rng.choice(np.flatnonzero(is_bg), n_bg_found - cap, replace=False)] = False
                X, y, song_of = X[keep_m], y[keep_m], song_of[keep_m]
        print(f'background {bg_lab}: {int((y == bg_lab).sum())} pieces kept of {n_bg_found} found', flush=True)
    test_mask = is_test[song_of]

    def kept_classes(mask):
        cnt = Counter(y[mask])
        keep = {c for c, k in cnt.items() if k >= a.min_count}
        dropped = {c: k for c, k in cnt.items() if k < a.min_count}
        if dropped:
            print(f'labels with fewer than {a.min_count} segments left out: {dict(sorted(dropped.items()))}', flush=True)
        if len(keep) < 2:
            raise SystemExit(f'only {len(keep)} label(s) with at least {a.min_count} segments: cannot train a head')
        return keep

    metrics, per_class, held = {}, None, None
    if n_test:
        tr = ~test_mask & np.isin(y, list(kept_classes(~test_mask)))
        head = SegmentHead.fit(X[tr], y[tr], label_type, a.C, a.balanced)
        te = test_mask & np.isin(y, head.classes)
        yp = head.predict(X[te])
        if bg and bg_lab in head.classes:
            sy = (y[te] != bg_lab)
            metrics.update(acc_syllables=float(np.mean(y[te][sy].astype(str) == yp[sy].astype(str))) if sy.any()
                           else None)
        metrics.update(_scores(y[te].astype(str), yp.astype(str)), n_train_segments=int(tr.sum()),
                       n_test_segments=int(te.sum()), n_test_unseen_label=int((test_mask & ~te).sum()),
                       n_train_songs=int((~is_test).sum()), n_test_songs=int(n_test))
        # open-set rejection on the held-out songs' detected segments (as labelling sees them): known syllables
        # wrongly called new, and segments of labels the head never learnt (left out by --min-count) rightly called new
        nov_ex = {bg_lab} if bg else set()
        head.fit_novelty(X[tr], y[tr], Xd[~dtest], yd[~dtest], exclude=nov_ex)
        if head.has_novelty and a.novelty_quantile:
            thr = head.novelty_thresholds(a.novelty_quantile)
            known = dtest & np.isin(yd, head.cent_classes)
            unseen = dtest & ~np.isin(yd, head.classes) & ~np.array([ignored(l) for l in yd], bool)
            for name, m in (('novel_frac_known', known), ('novel_frac_unseen_label', unseen)):
                if m.any():
                    k, s = head.nearest(Xd[m])
                    metrics[name] = float(np.mean(s < thr[k]))
                else:
                    metrics[name] = None
            metrics['n_novel_unseen_label_segments'] = int(unseen.sum())
        rep = skm.classification_report(y[te].astype(str), yp.astype(str), output_dict=True, zero_division=0)
        per_class = pd.DataFrame([dict(label=k, **v) for k, v in rep.items() if isinstance(v, dict)])
        held = (y[te].astype(str), yp.astype(str))
        # end to end on the held-out songs: energy-detected segments, true label = majority of the frames covered
        tp = fp = fn = 0
        e_true, e_pred, n_sil, n_other, n_sil_bg = [], [], 0, 0, 0
        for e in ev:
            gm = e['gl'] != ''
            pm = np.zeros(len(gm), bool)
            for f0, f1 in e['segs']:
                pm[f0:f1] = True
            tp, fp, fn = tp + (gm & pm).sum(), fp + (~gm & pm).sum(), fn + (gm & ~pm).sum()
            pred = head.predict(e['X']) if len(e['segs']) else []
            for (f0, f1), p in zip(e['segs'], pred):
                v = [l for l in e['gl'][f0:f1] if l]
                if not v:
                    n_sil += 1
                    n_sil_bg += bool(bg and p == bg_lab)
                    continue
                t = Counter(v).most_common(1)[0][0]
                if t not in head.classes:
                    n_other += 1
                    continue
                e_true.append(t), e_pred.append(p)
        n_det = sum(len(e['segs']) for e in ev)
        prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        metrics.update(e2e_acc=float(np.mean(np.asarray(e_true) == np.asarray(e_pred))) if e_true else None,
                       e2e_n_segments=n_det, e2e_silence_frac=n_sil / max(n_det, 1),
                       e2e_unknown_label_frac=n_other / max(n_det, 1),
                       **(dict(e2e_silence_as_background=n_sil_bg / n_sil if n_sil else None,
                               e2e_syllable_as_background=float(np.mean(np.asarray(e_pred) == bg_lab))
                               if e_true else None) if bg and bg_lab in head.classes else {}),
                       seg_frame_precision=float(prec), seg_frame_recall=float(rec),
                       seg_frame_f1=float(2 * prec * rec / max(prec + rec, 1e-9)))
        if seg_test:  # syllable-level segmentation scores (frame_segmenter.seg_scores) of each segmenter
            for name, sc in ((seg_info or {}).get('test') or
                             {'energy': seg_scores([(e, g, T) for _, e, g, T in seg_test])}).items():
                metrics.update({f'seg_{name}_{k}': v for k, v in sc.items() if not k.startswith('n_')})
        print('held-out ' + ', '.join(f'{k} {v:.3f}' if isinstance(v, float) else f'{k} {v}'
                                      for k, v in metrics.items()), flush=True)
    if not n_test or not a.no_refit:
        allm = np.isin(y, list(kept_classes(np.ones(len(y), bool))))
        head = SegmentHead.fit(X[allm], y[allm], label_type, a.C, a.balanced)
        head.fit_novelty(X[allm], y[allm], Xd, yd, exclude={bg_lab} if bg else set())
        n_fit = int(allm.sum())
    else:
        n_fit = int(tr.sum())  # head (and its centroids) fitted on the training songs above

    out = head_location(a.run_dir, a.bird, a.head)
    counts = Counter(y[np.isin(y, head.classes)])
    meta = dict(bird=a.bird, created=datetime.now().isoformat(timespec='seconds'),
                head_type='logreg_l2norm_standardized', run_dir=str(E.run_dir.resolve()),
                checkpoint=str(E.ckpt_path.resolve()), checkpoint_name=E.ckpt_path.name, **E.ckpt_info,
                task=E.cfg.get('task'), features=E.features, emb_dim=E.emb_dim, context_s=E.context_s,
                legacy_window=E.legacy, window=E.win, sr=E.sr, n_fft=E.n_fft, hop_length=E.hop,
                sample_dur=E.cfg.get('sample_dur'), pooling={'mean': 'mean over segment frames',
                         'stats': 'stats over segment frames: [mean, std, mean of each third, log n frames]',
                         'stats_ctx': f'stats + mean of the {CTX_FRAMES} frames before and after'}[a.pool], pool=a.pool, segmentation=sp,
                segmenter=(dict(type='learned', decode=seg.dp, hidden=int(seg.W1.shape[1]), shrink=a.seg_shrink,
                                frames_per_song=a.seg_frames_per_song, **seg_info) if seg is not None
                           else dict(type='energy')),
                label_type=label_type, classes=head.classes,
                background=(dict(label=bg_lab, min_hz=a.bg_min_hz, alpha=a.bg_alpha, margin_ms=a.bg_margin_ms,
                                 envelope=a.bg_envelope, topk=a.topk_bg,
                                 max_frac=a.bg_max_frac, n_found=n_bg_found) if bg and bg_lab in head.classes else None),
                class_counts={c: int(counts[c]) for c in head.classes},
                novelty=(dict(space='standardised features, L2-normalised; cosine to class centroids',
                              calibration=f"{'learned' if seg is not None else 'energy'}-detected segments mostly "
                                          'covered by one annotated label',
                              n_calibration=int(len(head.nov_sim)),
                              classes=head.cent_classes, eval_quantile=a.novelty_quantile)
                         if head.has_novelty else None),
                annotations=[str(Path(p).resolve()) for p in a.annotations], train_dates=a.train_dates,
                verified_only=a.verified_only, exclude_labels=a.exclude_labels or [], merge_labels=a.merge_labels or [],
                ignored_labels=f'> {IGNORE_LABEL_ABOVE}' if label_type == 'int' else None,
                n_songs=len(found), n_segments=n_fit, train_files=[f[0] for f in found], C=a.C, balanced=a.balanced,
                refit_all=bool(not n_test or not a.no_refit), seed=a.seed, metrics=metrics)
    tmp = out.parent / f'.{out.name}.new-{os.getpid()}'  # everything is written here first, then swapped in
    shutil.rmtree(tmp, ignore_errors=True)
    head.save(tmp, meta)
    if seg is not None:
        seg.save(tmp)
    json.dump(metrics, open(tmp / 'metrics.json', 'w'), indent=2)
    if per_class is not None:
        per_class.to_csv(tmp / 'per_class.csv', index=False)
    if held is not None:
        np.savez_compressed(tmp / 'heldout_predictions.npz', y_true=held[0], y_pred=held[1])
        try:
            plot_head_metrics(*held, tmp / 'metrics_plots.png', title=f'{a.bird} head')[
                ['label', 'support', 'tpr', 'fnr', 'fpr', 'precision', 'f1']].to_csv(tmp / 'rates.csv', index=False)
        except Exception as e:  # the plots never block saving the head
            print(f'[WARN] metric plots failed: {e!r}', flush=True)
    install_head(tmp, out)
    print(f'head for {a.bird}: {len(head.classes)} labels from {n_fit} segments of {len(found)} songs -> {out} '
          f'({(time.time() - t0) / 60:.1f} min)', flush=True)
    return out


HEAD_FILES = ('head.json', 'head.npz', 'segmenter.npz', 'metrics.json', 'per_class.csv',
              'heldout_predictions.npz', 'metrics_plots.png', 'rates.csv')  # head.json first out, last in


def install_head(tmp, out):
    """Moves the head files written in tmp into out. The previous head's files go to out/head.prev/ (replacing an
    older backup). head.json leaves first and arrives last, so an interrupted swap leaves no head.json (a clear "no
    head" error, the files are in head.prev/ and tmp) rather than a head.json that does not match head.npz."""
    out.mkdir(parents=True, exist_ok=True)
    old = [f for f in HEAD_FILES if (out / f).exists()]
    if old:
        prev = out / 'head.prev'
        shutil.rmtree(prev, ignore_errors=True)
        prev.mkdir()
        for f in old:
            os.replace(out / f, prev / f)
        print(f'[WARN] replaced the head in {out} (previous one kept in {prev})', flush=True)
    for f in reversed(HEAD_FILES):
        if (tmp / f).exists():
            os.replace(tmp / f, out / f)
    shutil.rmtree(tmp, ignore_errors=True)


# ======================================================================================================================
# label
# ======================================================================================================================

def plan_labeling(a, head_dir):
    """(wavs, output path), checked before any slow work: the days exist and the output may be written."""
    bdir = bird_dir(a.data_dir, a.bird)
    wavs = find_wavs(bdir, a.dates)
    if not wavs:
        avail = list(list_days(bdir))
        shown = avail if len(avail) <= 30 else avail[:10] + ['...'] + avail[-10:]
        raise SystemExit(f'no wav for {a.bird} on --dates {" ".join(a.dates)} under {bdir}; days available: ' +
                         (f'{len(avail)} from {avail[0]} to {avail[-1]}: {" ".join(shown)}' if avail else 'none'))
    keep = date_filter(a.dates)
    asked = [d for d in list_days(bdir) if keep(d)]
    got = {d for d, _ in wavs}
    if [d for d in asked if d not in got]:
        print(f'[WARN] no wav on {[d for d in asked if d not in got]}', flush=True)
    if a.max_songs:
        wavs = wavs[:a.max_songs]
    days = sorted({d for d, _ in wavs})
    out = Path(a.output) if a.output else (Path(head_dir) / 'labels' /
                                          f"{a.bird}_head_{days[0]}{f'_to_{days[-1]}' if days[-1] != days[0] else ''}.json")
    if out.exists() and not a.overwrite:
        raise SystemExit(f'{out} exists: pass --overwrite (or another --output)')
    return wavs, out


def write_annotation_json(songs, path):
    """songs: [(day, file_name, segments)] -> {day: [{file_name, human_verified: false, segments}]}, atomically."""
    out = {}
    for day, name, segs in sorted(songs, key=lambda s: (s[0] or 'unknown', s[1])):
        out.setdefault(day or 'unknown', []).append(dict(file_name=name, human_verified=False, segments=segs))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w') as f:
        json.dump(out, f)
    os.replace(tmp, path)


def check_head(a, warn=True) -> Path:
    """The head to label with: it exists (only --head is looked at when given) and was trained for --bird."""
    h_dir = find_head(a.run_dir, a.bird, a.head)
    if h_dir is None:
        raise SystemExit(f'no head in --head {a.head}' if a.head else
                         f'no head for bird {a.bird} in {default_head_dir(a.run_dir, a.bird)}: pass --annotations to '
                         'train one')
    hb = json.load(open(h_dir / 'head.json')).get('bird')
    if hb != a.bird and not a.allow_other_bird:
        raise SystemExit(f'the head in {h_dir} was trained for {hb}, not {a.bird}: pass --allow-other-bird to use it')
    if hb != a.bird and warn:
        print(f'[WARN] labelling {a.bird} with the head of {hb} (--allow-other-bird)', flush=True)
    return h_dir


def debounce_segments(segs, max_dur_s, max_gap_s=0.1, max_run=6, min_support=2):
    """Anti-bouncing: a short run (<= max_run segments, each <= max_dur_s long) of a label that differs from the
    label on both sides, inside one continuous phrase, is relabelled to the surrounding label: "aaabaa" -> "aaaaaa"
    unless b is longer than max_dur_s. Continuous = every gap (outlier run included) <= max_gap_s; both flanking
    runs of the same label need >= min_support segments (also contiguous). segs: [[onset, offset, label, conf], ...]
    sorted by onset; changed in place. Returns the changed [index, old label]s."""
    n, changed, i = len(segs), [], 1
    while i < n - 1:
        fixed = False
        for r in range(1, min(max_run, n - 1 - i) + 1):
            j = i + r
            lab, run = segs[i - 1][2], segs[i:j]
            if segs[j][2] != lab or any(x[2] == lab or x[2] != run[0][2] or x[1] - x[0] > max_dur_s for x in run):
                continue
            if any(segs[k][0] - segs[k - 1][1] > max_gap_s for k in range(i, j + 1)):
                continue
            ls, k = 1, i - 2
            while k >= 0 and segs[k][2] == lab and segs[k + 1][0] - segs[k][1] <= max_gap_s:
                ls, k = ls + 1, k - 1
            rs, k = 1, j + 1
            while k < n and segs[k][2] == lab and segs[k][0] - segs[k - 1][1] <= max_gap_s:
                rs, k = rs + 1, k + 1
            if min(ls, rs) < min_support:
                continue
            for k in range(i, j):
                changed.append([k, segs[k][2]])
                segs[k][2] = lab
            i, fixed = j, True
            break
        if not fixed:
            i += 1
    return changed


def label_songs(a, wavs=None, out=None) -> Path:
    t0 = time.time()
    h_dir = check_head(a)
    head, meta = SegmentHead.load(h_dir)
    print(f'head {h_dir}: {head_summary(h_dir)}', flush=True)
    if wavs is None:
        wavs, out = plan_labeling(a, h_dir)

    # the head's own encoder
    ck = Path(meta['checkpoint'])
    if a.checkpoint and Path(a.checkpoint).name != meta['checkpoint_name']:
        raise SystemExit(f"head trained on {meta['checkpoint_name']}, not {Path(a.checkpoint).name}: retrain with "
                         '--annotations or drop --checkpoint')
    if a.run_dir and Path(a.run_dir).resolve() != Path(meta['run_dir']).resolve():
        print(f"[WARN] the head was trained on {meta['run_dir']}; using its checkpoint", flush=True)
    if not ck.is_file():
        cands = [Path(d) / meta['checkpoint_name'] for d in (a.run_dir, meta['run_dir']) if d]
        ck = next((c for c in cands if c.is_file()), None)
        if ck is None:
            raise SystemExit(f"the head's checkpoint {meta['checkpoint']} was not found")
    run_dir = ck.parent if (ck.parent / 'config.json').is_file() else Path(a.run_dir or meta['run_dir'])
    E = load_run_encoder(run_dir, ck, meta['features'], meta.get('context_s'), meta.get('legacy_window', False),
                         a.device, a.threads)
    how = meta.get('pool', 'mean')
    if POOL_DIM[how](E.emb_dim) != head.W.shape[1]:
        raise SystemExit(f'encoder dim {E.emb_dim} ({how} pooling: {POOL_DIM[how](E.emb_dim)}) != head dim '
                         f'{head.W.shape[1]}')
    sp = seg_params(a, meta)
    seg = None
    if a.segmenter != 'energy' and (meta.get('segmenter') or {}).get('type') == 'learned':
        seg = FrameSegmenter.load(h_dir, meta['segmenter'].get('decode'))
    if a.segmenter == 'learned' and seg is None:
        raise SystemExit(f'the head in {h_dir} has no learned segmenter: retrain it with --annotations, or use '
                         '--segmenter energy')
    unknown = a.unknown_label
    if head.label_type == 'int':
        try:
            unknown = int(unknown)
        except ValueError:
            raise SystemExit(f'--unknown-label {unknown!r} must be an integer: the labels are integers')
    trained = set(meta.get('train_files', [])) & {p.name for _, p in wavs}
    if trained:
        print(f'[WARN] {len(trained)} of the {len(wavs)} songs were used to train the head (in-sample labels)',
              flush=True)
    print(f'labelling {len(wavs)} songs of {a.bird} from {len({d for d, _ in wavs})} days, segmentation '
          f"{('learned ' + str(seg.dp)) if seg is not None else ('energy ' + str(sp))} -> {out}", flush=True)

    bg_lab = (meta.get('background') or {}).get('label')
    if bg_lab is not None and bg_lab not in head.classes:
        bg_lab = None
    if bg_lab is not None:
        print(f'background class {bg_lab}: those segments are {"dropped" if a.background_segments == "drop" else "kept"}',
              flush=True)
    nov = bool(a.novelty_quantile) and head.has_novelty
    if a.novelty_quantile and not head.has_novelty:
        print('[WARN] this head has no class centroids (trained before open-set rejection): retrain it with '
              '--annotations to label new syllable types; continuing without', flush=True)
    if nov:
        thr = head.novelty_thresholds(a.novelty_quantile)
        print(f'open-set rejection: a segment less similar to its nearest class centroid than the '
              f'{a.novelty_quantile:g} quantile of that class\'s calibration segments is labelled '
              f'"{a.novelty_prefix}<nearest label>"', flush=True)
    songs, counts, n_low, n_seg, n_bg, n_new, n_deb = [], Counter(), 0, 0, 0, 0, 0
    done = set()
    for n, (i, h, s) in enumerate(iter_songs(E, [p for _, p in wavs], a.num_workers, a.batch_windows), 1):
        day, path = wavs[i]
        done.add(i)
        segs = seg.segments(h) if seg is not None else detect(E, s, sp)
        out_segs = []
        if segs:
            H = pool(h, segs, how)
            P = head.predict_proba(H)
            conf, k = P.max(1), P.argmax(1)
            kn, sn = head.nearest(H) if nov else (k, conf)
            for (f0, f1), c, j, jn, s_n in zip(segs, conf, k, kn, sn):
                lab = head.cast(head.classes[j])
                if head.classes[j] == bg_lab:
                    n_bg += 1
                    if a.background_segments == 'drop':
                        continue
                elif nov and s_n < thr[jn]:  # a new type: its nearest class's label with the prefix (2 -> "02")
                    n_new += 1
                    lab = f'{a.novelty_prefix}{head.cent_classes[jn]}'
                elif c < a.min_confidence:
                    n_low += 1
                    if a.low_confidence == 'drop':
                        continue
                    lab = unknown
                out_segs.append([round(f0 * E.frame_s, 5), round(f1 * E.frame_s, 5), lab, round(float(c), 4)])
                counts[lab] += 1
        if a.debounce_ms and len(out_segs) > 2:
            for k, old in debounce_segments(out_segs, a.debounce_ms / 1000, a.debounce_gap_ms / 1000,
                                            a.debounce_max_run, a.debounce_min_support):
                counts[old] -= 1
                counts[out_segs[k][2]] += 1
                n_deb += 1
        n_seg += len(out_segs)
        if out_segs or not a.skip_empty:
            songs.append((song_date(day, path.name), path.name, out_segs))
        if n % 25 == 0 or n == len(wavs):
            el = time.time() - t0
            print(f'{n}/{len(wavs)} songs, {n_seg} segments | {el / 60:.1f} min | eta {el / n * (len(wavs) - n) / 60:.1f} '
                  'min', flush=True)
    write_annotation_json(songs, out)
    per_day = Counter(d for d, _, sg in songs for _ in sg)
    print(f'{len(songs)} songs ({len(wavs) - len(done)} unreadable), {n_seg} segments '
          f'({n_new} new types (open-set), {n_low} below --min-confidence {a.min_confidence}, {a.low_confidence}; '
          f'{n_bg} called background, {a.background_segments}; {n_deb} relabelled by anti-bouncing)\n'
          f'segments per day: {dict(sorted(per_day.items()))}\n'
          f'top labels: {counts.most_common(10)}', flush=True)
    print(f'wrote {out}', flush=True)
    return out


# ======================================================================================================================
# command line
# ======================================================================================================================

def build_parser():
    from embed import add_window_args
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=None, help='JSON with any of the options below (_ instead of -)')
    g = p.add_argument_group('run')
    g.add_argument('--run-dir', default=None, help='training run with config.json and the encoder checkpoint')
    g.add_argument('--checkpoint', default=None, help='default: the best_*.pt in --run-dir')
    g.add_argument('--bird', default=None, help='bird name: its data folder and its head')
    g.add_argument('--data-dir', default=None, help='folder of the bird folders (or the bird folder itself)')
    g.add_argument('--dates', nargs='*', default=[], help='days to label: YYYY-MM-DD or FROM:TO (several allowed)')
    g.add_argument('--output', default=None,
                   help='annotation JSON to write (default <head>/labels/<bird>_head_<first>[_to_<last>].json)')
    g.add_argument('--overwrite', action='store_true', help='replace an existing --output')
    g.add_argument('--head', default=None,
                   help='head folder to save to / load from (default <run-dir>/heads/<bird>); when given, the only '
                        'place a head is looked for')
    g = p.add_argument_group('train (with --annotations)')
    g.add_argument('--annotations', nargs='*', default=[], help='annotation JSON(s): train (or retrain) the head')
    g.add_argument('--train-dates', nargs='*', default=None, help='only the annotated songs of these days')
    g.add_argument('--verified-only', action='store_true', help='only human-verified songs')
    g.add_argument('--exclude-labels', nargs='*', default=[], help='labels left out of the head')
    g.add_argument('--merge-labels', nargs='*', default=[], metavar='SRC:DST',
                   help='relabel annotated segments before training, e.g. 231:19 3:11 (SRC becomes DST)')
    g.add_argument('--max-train-songs', type=int, default=400, help='random sample of annotated songs; 0 = all')
    g.add_argument('--test-frac', type=float, default=0.2, help='held-out songs for the scores')
    g.add_argument('--min-count', type=int, default=10, help='labels with fewer segments are left out')
    g.add_argument('--pool', choices=('mean', 'stats', 'stats_ctx'), default='mean',
                   help='segment embedding: mean of its frames; stats = [mean, std, mean of each third, log n frames] '
                        '(5 D + 1 dims); stats_ctx = stats + the mean of the 25 frames before and after the segment '
                        '(7 D + 1). Stored in the head; labelling uses the same')
    g.add_argument('--C', type=float, default=1.0, help='inverse L2 regularisation of the logistic regression')
    g.add_argument('--balanced', action='store_true', help='class_weight=balanced')
    g.add_argument('--no-refit', action='store_true', help='keep the head fitted without the held-out songs')
    g.add_argument('--no-background', action='store_true', help='no background class in the head')
    g.add_argument('--bg-label', default='-1', help='label of the background class')
    g.add_argument('--bg-min-hz', type=float, default=2000.0,
                   help='background frames have no energy above this frequency (and no annotation)')
    g.add_argument('--bg-alpha', type=float, default=0.15,
                   help='"no energy" above --bg-min-hz: below floor + alpha (peak - floor) of that band in the song; '
                        'lower = stricter')
    g.add_argument('--bg-envelope', choices=['mean', 'topk'], default='mean',
                   help='"energy above --bg-min-hz": mean of the band\'s bins, or mean of its --bg-topk loudest bins '
                        '(topk also counts unannotated tonal sounds as loud, so fewer stretches become background; on '
                        'RO it made the head call only 1 %% of detected non-syllable segments background, against 21 %% '
                        'with mean, at the same syllable accuracy)')
    g.add_argument('--bg-topk', dest='topk_bg', type=int, default=6)
    g.add_argument('--bg-margin-ms', type=float, default=10.0,
                   help='background frames are at least this far from annotated or loud frames')
    g.add_argument('--bg-max-frac', type=float, default=1.0,
                   help='at most this many background pieces per segment of the largest label')
    g.add_argument('--seg-val-frac', type=float, default=0.15,
                   help='learned segmenter: share of the training songs its decoding is tuned on')
    g.add_argument('--seg-frames-per-song', type=int, default=1000,
                   help='learned segmenter: random frames per song it is fitted on')
    g.add_argument('--seg-hidden', type=int, default=256, help='learned segmenter: hidden units')
    g.add_argument('--seg-shrink', type=int, default=1,
                   help='learned segmenter: annotated segments are shrunk by this many frames per side for its '
                        'targets, so touching syllables are separated by gap frames')
    g.add_argument('--train-only', action='store_true', help='train the head and stop')
    add_window_args(p)
    g = p.add_argument_group('label')
    g.add_argument('--min-confidence', type=float, default=0.0, help='segments below it get --low-confidence')
    g.add_argument('--low-confidence', choices=['unknown', 'drop'], default='unknown')
    g.add_argument('--unknown-label', default='999', help='label of low-confidence segments')
    g.add_argument('--novelty-quantile', type=float, default=0.02,
                   help='open-set rejection: a syllable segment whose cosine similarity to its nearest class centroid '
                        'is below this quantile of that class\'s calibration similarities (detected segments of the annotated songs) is a new type, labelled '
                        '--novelty-prefix + the nearest label (2 -> "02"). Higher = more segments called new; 0 = off. '
                        'Read at labelling time (no retraining needed); at training only for the held-out scores')
    g.add_argument('--novelty-prefix', default='0', help='prefix of the new-type labels')
    g.add_argument('--debounce-ms', type=float, default=0.0,
                   help='anti-bouncing (0 = off): a run of segments each at most this long, labelled differently from '
                        'the same label on both sides in a continuous phrase, takes that label (aaabaa -> aaaaaa)')
    g.add_argument('--debounce-gap-ms', type=float, default=100.0, help='largest gap inside a continuous phrase')
    g.add_argument('--debounce-max-run', type=int, default=6, help='longest outlier run corrected')
    g.add_argument('--debounce-min-support', type=int, default=2,
                   help='segments of the surrounding label needed on each side')
    g.add_argument('--skip-empty', action='store_true', help='leave out songs without any detected segment')
    g.add_argument('--background-segments', choices=['drop', 'keep'], default='drop',
                   help='segments the head calls background: left out, or written with the background label')
    g.add_argument('--max-songs', type=int, default=None, help='only the first N songs (debugging)')
    g.add_argument('--allow-other-bird', action='store_true', help="label --bird with another bird's --head")
    g = p.add_argument_group('segmentation')
    g.add_argument('--segmenter', choices=['learned', 'energy'], default=None,
                   help='training: learned (default) also fits a per-frame syllable/gap classifier on the encoder '
                        "(frame_segmenter.py), energy does not; labelling: default the head's (learned if it has one), "
                        'energy forces the energy segmenter')
    g = p.add_argument_group('energy segmentation (default: the head\'s; zero_shot_label.py\'s for a new head)')
    g.add_argument('--band-hz', type=float, nargs=2, default=None)
    g.add_argument('--alpha', type=float, default=None, help='threshold between noise floor (0) and peak (1)')
    g.add_argument('--alpha-low', type=float, default=None,
                   help='hysteresis: a segment continues while the envelope stays above this threshold')
    g.add_argument('--no-hysteresis', action='store_true', help='no hysteresis (alpha_low off)')
    g.add_argument('--envelope', choices=['mean', 'topk'], default=None,
                   help="loudness per frame: mean of all the band's bins (old heads), or mean of its --topk loudest")
    g.add_argument('--topk', type=int, default=None)
    g.add_argument('--min-dur-ms', type=float, default=None)
    g.add_argument('--min-gap-ms', type=float, default=None)
    g = p.add_argument_group('misc')
    g.add_argument('--device', default=None, help='cuda if available, else mps, else cpu')
    g.add_argument('--threads', type=int, default=None)
    g.add_argument('--num-workers', type=int, default=2)
    g.add_argument('--batch-windows', type=int, default=64)
    g.add_argument('--seed', type=int, default=0)
    return p


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    p = build_parser()
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--config', default=None)
    a0, rest = pre.parse_known_args(argv)
    if a0.config:
        cfg = json.load(open(a0.config))
        if not isinstance(cfg, dict):
            raise SystemExit(f'config {a0.config}: must be a JSON object')
        cfg.pop('config', None)
        argv = argv_for(p, 'head_label', {}, cfg) + rest
    return p.parse_args(argv)


def check_dates(specs, flag):
    """Every day of YYYY-MM-DD / FROM:TO specs is a real calendar date."""
    for spec in specs or []:
        for d in str(spec).split(':'):
            try:
                if d:
                    datetime.strptime(d, '%Y-%m-%d')
            except ValueError:
                raise SystemExit(f'bad date {d!r} in {flag} {spec!r}: use YYYY-MM-DD or FROM:TO')


def main(argv=None):
    a = parse_args(argv)
    for k in ('bird', 'data_dir'):
        if not getattr(a, k):
            raise SystemExit(f'--{k.replace("_", "-")} is required')
    if not a.run_dir and not a.head:
        raise SystemExit('--run-dir (or --head with a trained head) is required')
    from device_utils import pick_device
    a.device = pick_device(a.device)
    labelling = bool(a.dates) and not a.train_only
    if not a.annotations and not labelling:
        raise SystemExit('nothing to do: give --dates to label and/or --annotations to train a head')
    check_dates(a.dates, '--dates'), check_dates(a.train_dates, '--train-dates')
    if labelling and not a.annotations:
        check_head(a, warn=False)
    plan = None
    if labelling:  # check the days and the output before training
        plan = plan_labeling(a, head_location(a.run_dir, a.bird, a.head))
    if a.annotations:
        a.head = str(train_head(a))
    if labelling:
        label_songs(a, *plan)


if __name__ == '__main__':
    main()
