"""Silence-aware background: which unannotated frames may be taught as background (non-syllable).

A frame is background only if it is in no annotated segment AND has no energy above min_hz (default 2 kHz), at least
margin_ms away from both. Unannotated frames that are loud above min_hz may be syllables nobody labelled, so they are
not used as background (CosFace ignores them; head_label.py does not sample them).

"No energy above min_hz": the band [min_hz, Nyquist) of the per-song min-max dB spectrogram is reduced to one value per
frame by band_envelope (envelope='mean': the mean of all its bins; 'topk': the mean of its topk loudest bins), smoothed
over smooth_ms, and compared with floor + alpha * (peak - floor), floor / peak = the 20 % / 99.5 % quantiles
of that envelope over the song (the thresholding of zero_shot_label.energy_segments, on another band).
Shared by engine/cosface_trainer.py (through data/birdsong_datasets.py) and head_label.py.
"""

import numpy as np

BG_DEFAULTS = dict(min_hz=2000.0, alpha=0.15, margin_ms=10.0, envelope='mean', topk=6)
ENVELOPES = ('mean', 'topk')


def band_envelope(band: np.ndarray, envelope: str = 'mean', topk: int = 6) -> np.ndarray:
    """band: (T, F') bins of a spectrogram band. (T,) loudness per frame. 'mean' averages all F' bins, so a tonal
    syllable (a few narrow harmonics) is diluted by the empty bins around it and can fall below a threshold that
    broadband sounds pass; 'topk' averages the topk loudest bins of each frame, which a tonal syllable fills as well
    as a broadband one (shared by zero_shot_label.energy_segments and loud_above)."""
    if envelope == 'mean':
        return band.mean(1)
    if envelope == 'topk':
        k = int(min(max(topk, 1), band.shape[1]))
        return np.partition(band, band.shape[1] - k, axis=1)[:, -k:].mean(1)
    raise ValueError(f'envelope must be one of {ENVELOPES}, not {envelope!r}')


def loud_above(spec: np.ndarray, sr: int, n_fft: int, frame_s: float, min_hz: float, alpha: float,
               smooth_ms: float = 4.0, envelope: str = 'mean', topk: int = 6) -> np.ndarray:
    """spec: (T, F) per-song min-max normalised dB spectrogram without DC. (T,) bool: energy above min_hz."""
    if not len(spec):
        return np.zeros(0, bool)
    lo = min(max(int(min_hz / (sr / n_fft)) - 1, 0), spec.shape[1] - 1)
    env = band_envelope(spec[:, lo:], envelope, topk)
    k = max(1, int(round(smooth_ms / 1000 / frame_s)))
    env = np.convolve(env, np.ones(k) / k, mode='same')
    floor, peak = np.quantile(env, 0.2), np.quantile(env, 0.995)
    return env > floor + alpha * (peak - floor)


def dilate(mask: np.ndarray, n: int) -> np.ndarray:
    """mask grown by n frames on each side."""
    if n <= 0 or not mask.any():
        return mask
    return np.convolve(mask.astype(np.float32), np.ones(2 * n + 1), mode='same') > 0


def background_mask(spec: np.ndarray, annotated: np.ndarray, sr: int, n_fft: int, frame_s: float,
                    min_hz: float = BG_DEFAULTS['min_hz'], alpha: float = BG_DEFAULTS['alpha'],
                    margin_ms: float = BG_DEFAULTS['margin_ms'], envelope: str = BG_DEFAULTS['envelope'],
                    topk: int = BG_DEFAULTS['topk']) -> np.ndarray:
    """(T,) bool, True = may be taught as background. annotated: (T,) bool, frames inside any annotated segment
    (whatever its label, ignored ones included). spec may be a frame or so longer or shorter than annotated."""
    T = len(annotated)
    loud = np.zeros(T, bool)
    lo = loud_above(spec[:T], sr, n_fft, frame_s, min_hz, alpha, envelope=envelope, topk=topk)
    loud[:len(lo)] = lo
    loud[len(lo):] = True  # frames without spectrogram: not background
    return ~dilate(annotated | loud, int(round(margin_ms / 1000 / frame_s)))
