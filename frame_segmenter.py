"""Learned syllable segmenter: a per-frame "inside a syllable" vs "gap" classifier on the frozen encoder's frame
embeddings, trained per bird from its annotations by head_label.py (alternative to zero_shot_label.energy_segments).

Why: the energy segmenter thresholds loudness, so it cannot cut syllables that touch (LY10RB's click + tone: the dip
between them is no deeper than the wobble inside the tone) and it follows loudness, not the annotators' convention.
The head (head_label.SegmentHead) cannot fix that: it only labels the mean embedding of a segment it is given.

Model (stored as numpy arrays in segmenter.npz, no sklearn needed to apply it):
  frame embedding h (D,) -> standardise (mu, sd) -> Linear D x H -> ReLU -> Linear H x 1 -> sigmoid = p(inside)
Training targets: a frame is "inside" if it lies in an annotated segment shrunk by `shrink` frames at both ends, so
two touching annotated syllables are separated by gap frames; every other frame is "gap".
Decoding (one song): p smoothed by a moving average of `smooth` frames; a segment is a run with p > lo that reaches
p > hi somewhere (hysteresis); runs shorter than min_dur frames are dropped. hi / lo / smooth are tuned per bird on
annotated songs the classifier was not fitted on (score: share of annotated syllables cut into exactly one segment,
see seg_scores).
"""

from pathlib import Path

import numpy as np

DECODE_DEFAULTS = dict(hi=0.5, lo=0.1, smooth=5, min_dur=4)
DECODE_GRID = dict(hi=(0.4, 0.5, 0.6), lo=(0.05, 0.1, 0.2, 0.3), smooth=(1, 3, 5, 7, 9))


def frame_targets(segs_s, frame_s, T, shrink=1) -> np.ndarray:
    """(T,) int8, 1 = inside an annotated segment [(onset_s, offset_s), ...] shrunk by `shrink` frames per side."""
    y = np.zeros(T, np.int8)
    for on, off in segs_s:
        a, b = int(round(on / frame_s)) + shrink, min(int(round(off / frame_s)) - shrink, T)
        if b > a:
            y[a:b] = 1
    return y


def runs(on: np.ndarray) -> list:
    d = np.diff(np.r_[0, on.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def decode(p: np.ndarray, hi: float, lo: float, smooth: int, min_dur: int) -> list:
    """[(f0, f1)] segments (f1 exclusive) from per-frame p(inside)."""
    if smooth > 1:
        p = np.convolve(p, np.ones(smooth) / smooth, mode='same')
    lo = min(lo, hi)
    return [(int(a), int(b)) for a, b in runs(p > lo) if b - a >= min_dur and (p[a:b] > hi).any()]


def seg_scores(songs) -> dict:
    """songs: [(detected [(f0, f1)], gold [(f0, f1)], T)]. Per annotated syllable: 'clean' = one detected segment
    covers >= 80 % of it and overlaps no other annotated syllable by more than 20 % of that one; 'merged' = its main
    segment also covers another syllable; 'split' = no single segment covers 80 % of it; 'missed' = nothing detected
    on it. short_segments: share of detected segments shorter than 10 frames (20 ms at 2 ms frames)."""
    c = m = sp = miss = tot = short = nseg = 0
    for det, gold, T in songs:
        nseg += len(det)
        short += sum(b - a < 10 for a, b in det)
        sid = np.full(T, -1)
        for j, (a, b) in enumerate(det):
            sid[a:b] = j
        for f0, f1 in gold:
            tot += 1
            ids = sid[f0:f1]
            ids = ids[ids >= 0]
            if not len(ids):
                miss += 1
                continue
            u = np.bincount(ids).argmax()
            a, b = det[u]
            whole = (ids == u).sum() >= 0.8 * (f1 - f0)
            merged = any((g0, g1) != (f0, f1) and min(b, g1) - max(a, g0) > 0.2 * (g1 - g0) for g0, g1 in gold)
            sp += not whole
            m += merged
            c += whole and not merged
    t = max(tot, 1)
    return dict(clean_1to1=c / t, merged=m / t, split=sp / t, missed=miss / t, n_syllables=tot,
                short_segments=short / max(nseg, 1), n_segments=nseg)


class FrameSegmenter:
    FILE = 'segmenter.npz'

    def __init__(self, mu, sd, W1, b1, W2, b2, decode_params=None):
        self.mu, self.sd, self.W1, self.b1, self.W2, self.b2 = (np.asarray(v, np.float32) for v in
                                                                 (mu, sd, W1, b1, W2, b2))
        self.dp = dict(DECODE_DEFAULTS, **(decode_params or {}))

    @classmethod
    def fit(cls, X, y, hidden=256, seed=0, max_iter=20):
        """X (N, D) frame embeddings, y (N,) 0/1."""
        from sklearn.neural_network import MLPClassifier
        X = np.asarray(X, np.float32)
        mu, sd = X.mean(0), X.std(0) + 1e-6
        import warnings
        from sklearn.exceptions import ConvergenceWarning
        with warnings.catch_warnings():  # max_iter is a time budget here; early stopping guards against overfitting
            warnings.simplefilter('ignore', ConvergenceWarning)
            mlp = MLPClassifier((hidden,), alpha=1e-3, batch_size=1024, max_iter=max_iter, early_stopping=True,
                                random_state=seed).fit((X - mu) / sd, np.asarray(y))
        if list(mlp.classes_) != [0, 1]:
            raise ValueError(f'frame targets must contain both 0 and 1, got {mlp.classes_}')
        return cls(mu, sd, mlp.coefs_[0], mlp.intercepts_[0], mlp.coefs_[1][:, 0], mlp.intercepts_[1][0])

    def proba(self, h) -> np.ndarray:
        """(T,) p(inside) per frame of h (T, D)."""
        z = (np.asarray(h, np.float32) - self.mu) / self.sd
        z = np.maximum(z @ self.W1 + self.b1, 0) @ self.W2 + self.b2
        return 1 / (1 + np.exp(-np.clip(z, -30, 30)))

    def segments(self, h, **override) -> list:
        return decode(self.proba(h), **dict(self.dp, **override))

    def tune(self, val, grid=DECODE_GRID) -> dict:
        """val: [(p (T,), gold [(f0, f1)])]. Picks hi / lo / smooth with the highest clean_1to1; returns the scores of
        the chosen and of the default decoding."""
        best, best_s = None, -1
        for hi in grid['hi']:
            for lo in grid['lo']:
                if lo >= hi:
                    continue
                for sm in grid['smooth']:
                    dp = dict(self.dp, hi=hi, lo=lo, smooth=sm)
                    s = seg_scores([(decode(p, **dp), g, len(p)) for p, g in val])
                    if s['clean_1to1'] > best_s:
                        best, best_s = dp, s['clean_1to1']
        default = seg_scores([(decode(p, **dict(self.dp, **DECODE_DEFAULTS)), g, len(p)) for p, g in val])
        self.dp = best
        return dict(chosen=self.dp, val_clean_1to1=best_s, val_clean_1to1_default_decoding=default['clean_1to1'],
                    n_val_songs=len(val))

    def save(self, d):
        np.savez(Path(d) / self.FILE, mu=self.mu, sd=self.sd, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    @classmethod
    def load(cls, d, decode_params=None):
        f = Path(d) / cls.FILE
        if not f.is_file():
            return None
        z = np.load(f)
        return cls(z['mu'], z['sd'], z['W1'], z['b1'], z['W2'], z['b2'], decode_params)
