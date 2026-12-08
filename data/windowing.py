"""Windowed inference over whole songs, shared by cosface_validate, embed.py, zero_shot_label.py and
visualize_results.py, so the evaluation context equals the training context.

A song's dB spectrogram is cut into windows of the run's training crop length (sample_dur). Each window is a core
of sample_dur - 2 * context_s seconds with context_s of context on both sides; the cores tile the song and only
they are kept, so every frame is encoded with at least context_s of context and the BiLSTM sees the sequence
length it was trained on. Each window is min-max normalised on its own (after a per-window top_db clamp), exactly as
every training crop is. Consequence: windows of pure background are stretched to [0, 1] (the noise is amplified),
the same as silent training crops. The song is padded with its own dB floor (its minimum, not 0).

legacy=True reproduces the earlier scripts (--legacy-window): core = sample_dur, context 0.5 s, the whole song
min-max normalised once and its windows not renormalised.
"""

import math
from typing import Callable, Optional, Sequence

import torch
import torch.nn.functional as F

from .birdsong_datasets import minmax_normalize

DEFAULT_CONTEXT_S = 0.25
LEGACY_CONTEXT_S = 0.5


def window_frames(sample_dur: float, sr: int, hop: int, context_s: Optional[float] = None,
                  legacy: bool = False) -> tuple:
    """(core, ctx) in frames. Default: window = sample_dur, ctx = context_s (0.25 s), core = window - 2 * ctx;
    legacy: core = sample_dur, ctx = context_s (0.5 s)."""
    ctx_s = (LEGACY_CONTEXT_S if legacy else DEFAULT_CONTEXT_S) if context_s is None else context_s
    total, ctx = int(sample_dur * sr / hop), int(ctx_s * sr / hop)
    if legacy:
        return total, ctx
    core = total - 2 * ctx
    assert core > 0, f'window of {sample_dur}s leaves no core with {ctx_s}s of context on each side'
    return core, ctx


def window_info(core: int, ctx: int, legacy: bool, frame_s: float) -> dict:
    """What to record in the scripts' info / metrics JSON."""
    return dict(legacy_window=legacy, core_frames=core, context_frames=ctx, total_window_frames=core + 2 * ctx,
                core_s=core * frame_s, context_s=ctx * frame_s,
                normalization='per_song' if legacy else 'per_window')


@torch.no_grad()
def encode_windows(fn: Callable, spec: torch.Tensor, core: int, ctx: int, batch_windows: int = 64,
                   lengths: Optional[Sequence[int]] = None, legacy: bool = False,
                   top_db: Optional[float] = 80.0) -> torch.Tensor:
    """
    fn: (W, L, F) -> (W, L, D), e.g. an encoder or CosFaceNet.features.
    spec: UN-normalised dB spectrogram (T, F) or (B, T, F). lengths: valid frames of each example of a zero-padded
    batch (default: all T); frames past it never enter that example's windows (they are replaced by its floor).
    Returns (T, D) or (B, T, D) float features; frames past an example's length are 0.
    """
    single = spec.ndim == 2
    if single:
        spec = spec[None]
    b, t, _ = spec.shape
    lengths = [t] * b if lengths is None else [int(l) for l in lengths]
    wins, counts = [], []
    for i in range(b):
        s = spec[i, :lengths[i]]
        n = math.ceil(len(s) / core)
        counts.append(n)
        if n == 0:
            continue
        if legacy:
            s = minmax_normalize(s[None])[0]  # whole song once; its floor is 0
        padded = F.pad(s, (0, 0, ctx, ctx + core), value=s.min().item())  # room for context and the last window
        w = torch.stack([padded[k * core:k * core + core + 2 * ctx] for k in range(n)])  # (n, core+2ctx, F)
        if not legacy:
            if top_db is not None:  # as AmplitudeToDB does per training crop
                w = torch.maximum(w, w.amax(dim=(1, 2), keepdim=True) - top_db)
            w = minmax_normalize(w)
        wins.append(w)
    out = torch.zeros(b, t, 0, device=spec.device)
    if wins:
        wins = torch.cat(wins)
        h = torch.cat([fn(wins[j:j + batch_windows]).float() for j in range(0, len(wins), batch_windows)])
        h = h[:, ctx:ctx + core]
        out = torch.zeros(b, t, h.shape[-1], device=h.device)
        k = 0
        for i, n in enumerate(counts):
            out[i, :lengths[i]] = h[k:k + n].reshape(-1, h.shape[-1])[:lengths[i]]
            k += n
    return out[0] if single else out
