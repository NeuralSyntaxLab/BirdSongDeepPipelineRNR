__author__ = "Houtan Ghaffari"
__email__ = "houtan.ghaffari@gmail.com"
__version__ = "1.0.0"

import math
import random
import librosa
import soundfile as sf
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from torchaudio.transforms import Spectrogram, AmplitudeToDB, FrequencyMasking, TimeMasking

from typing import Tuple, List, Union, Optional
from .augmentations import apply_random_gain, apply_bernoulli_noise, ChannelAugment
from .silence import background_mask


def minmax_normalize(x: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    x = x.flatten(1)
    min_, max_ = x.aminmax(dim=1, keepdim=True)
    x = (x - min_) / (max_ - min_ + 1e-9)
    return x.reshape(shape)


IGNORE_LABEL_ABOVE = 996


class BirdSongDataset(Dataset):
    def __init__(self,
                 df: pd.DataFrame,
                 sample_dur: Union[int, float] = 10,
                 sr: int = 32000,
                 hop_length: int = 64,
                 test: bool = False,
                 crop: bool = False,
                 return_segments: bool = False,
                 background: Optional[dict] = None,
                 n_fft: int = 512) -> None:
        """return_segments: also return a per-frame segment index (row order of the song's segments, -1 = none),
        painted like the labels; collate_fn then returns (x, y, seg, n_samples) instead of (x, y), n_samples = each
        song's sample count before padding.
        background: silence-aware background (data/silence.py), a dict of min_hz, alpha, margin_ms. Unannotated
        frames (label 0) stay 0 (background) only where the song is quiet above min_hz, away from annotated and loud
        frames; the other unannotated frames become -1 (ignored). Judged on the whole clean song, before cropping
        and augmentation. None: every unannotated frame stays 0 (old behaviour)."""

        super().__init__()
        self.df = df
        self.sr = sr
        self.hop_length = hop_length
        self.num_samples = int(sample_dur * sr)
        self.sample_dur = sample_dur
        self.test = test
        self.crop = crop
        self.return_segments = return_segments
        self.background = background
        self.n_fft = n_fft
        self._spec = None
        self.size = self.df.audio_file.unique().shape[0]

    def _silence_aware(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """y with the unannotated frames that are not safely background set to -1 (see __init__)."""
        if x.shape[0] <= self.n_fft:
            return torch.where(y == 0, torch.full_like(y, -1.), y)
        if self._spec is None:  # built in the worker
            self._spec = nn.Sequential(Spectrogram(n_fft=self.n_fft, hop_length=self.hop_length, power=2),
                                       AmplitudeToDB('power', top_db=80))
        with torch.no_grad():
            s = self._spec(x)[1:]  # F, T dB without DC
        s = ((s - s.min()) / (s.max() - s.min() + 1e-9)).T.numpy()  # T, F per-song min-max, as embed / head_label
        bg = background_mask(s, (y != 0).numpy(), self.sr, self.n_fft, self.hop_length / self.sr,
                             **self.background)
        return torch.where((y == 0) & ~torch.from_numpy(bg), torch.full_like(y, -1.), y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        entry = self.df.loc[idx]  # multi-index to get multiple rows for the recording
        f = entry.iloc[0].audio_file
        x, _ = librosa.load(path=f, sr=self.sr, mono=True, res_type='soxr_vhq')
        x = torch.from_numpy(x)

        # labels must align with the spectrogram time frames
        num_time_frames = math.ceil(x.shape[0] / self.hop_length)
        y = torch.zeros(num_time_frames, dtype=torch.float32)
        seg = torch.full((num_time_frames,), -1, dtype=torch.long) if self.return_segments else None
        if not pd.isna(entry['label']).any():
            on_off_label = list(zip(entry['onset_s'], entry['offset_s'], entry['label']))
            for k, (on, off, l) in enumerate(on_off_label):
                on = math.floor(on * self.sr / self.hop_length)
                off = math.ceil(off * self.sr / self.hop_length)
                # labels > IGNORE_LABEL_ABOVE (997, 998, 999) are painted -1 so loss/metrics ignore them
                y[on:off + 1] = -1 if l > IGNORE_LABEL_ABOVE else l
                if seg is not None:
                    seg[on:off + 1] = k
        if self.background is not None:
            y = self._silence_aware(x, y)

        if self.test:
            return (x, y, seg) if self.return_segments else (x, y)

        if x.shape[0] > self.num_samples and self.crop:
            offset = int(random.random() * (x.shape[0] - self.num_samples))
            x = x[offset:offset + self.num_samples]
            offset = int(offset / self.hop_length)  # offset in frames
            num_time_frames = math.ceil(x.shape[0] / self.hop_length)
            y = y[offset:offset + num_time_frames]
            if seg is not None:
                seg = seg[offset:offset + num_time_frames]

        return (x, y, seg) if self.return_segments else (x, y)

    def __len__(self) -> int:
        return self.size

    def collate_fn(self, batch: List[Tuple[torch.Tensor, ...]]) -> Tuple[torch.Tensor, ...]:
        x, y, *seg = zip(*batch)
        n_samples = torch.tensor([len(v) for v in x])
        x = pad_sequence(x, batch_first=True, padding_value=0.).float()
        y = pad_sequence(y, batch_first=True, padding_value=-1.).long()  # we ignore -1 in loss functions
        if self.return_segments:
            return x, y, pad_sequence(seg[0], batch_first=True, padding_value=-1).long(), n_samples
        return x, y


class _SpecFrontEnd(torch.nn.Module):
    """Power STFT -> drop DC -> optional EQ gain (B, F, 1) on the power -> dB with a per-example top_db clamp."""

    def __init__(self, sr: int, n_fft: int, hop_length: int, top_db: Union[int, float],
                 channel_aug: Optional[ChannelAugment]) -> None:
        super().__init__()
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.spec = Spectrogram(n_fft=n_fft, hop_length=hop_length, power=2)
        self.db = AmplitudeToDB('power', top_db=top_db)
        self.aug = channel_aug

    def to_db(self, x: torch.Tensor, eq: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (B, N) waveforms -> (B, F, T) dB spectrogram, not normalised."""
        s = self.spec(x)[:, 1:]  # B, F, T; drop DC
        if eq is not None:
            s = s * eq
        return self.db(s.unsqueeze(1)).squeeze(1)  # add a channel so DB conversion is point-wise, not batch-wise

    def draw_eq(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        return self.aug.eq(x.shape[0], self.n_fft // 2, x.device)


class DataTransforms(_SpecFrontEnd):
    """Labelled-data transform (supervised, semi-supervised, CosFace). channel_aug (data/augmentations.py) replaces
    use_color_noise / color_noise_chance; by default it is built from them (old behaviour)."""

    def __init__(self,
                 sr: int = 32000,
                 n_fft: int = 512,
                 hop_length: int = 64,
                 top_db: Union[int, float] = 80,
                 use_bernoulli_noise: bool = False,
                 use_random_gain: bool = False,
                 use_color_noise: bool = False,
                 color_noise_chance: float = 0.2,
                 bernoulli_noise_chance: float = 0.2,
                 use_tf_mask: bool = False,
                 freq_mask_param: int = 8,
                 time_mask_param: int = 16,
                 tf_mask_repeats: int = 1,
                 channel_aug: Optional[ChannelAugment] = None) -> None:

        super().__init__(sr, n_fft, hop_length, top_db, channel_aug or ChannelAugment(
            sr=sr, use_color_noise=use_color_noise, color_noise_chance=color_noise_chance))
        self.use_bernoulli_noise = use_bernoulli_noise
        self.use_random_gain = use_random_gain
        self.bernoulli_noise_chance = bernoulli_noise_chance
        self.use_tf_mask = use_tf_mask
        self.tf_mask_repeats = tf_mask_repeats
        self.freq_masking = FrequencyMasking(freq_mask_param=freq_mask_param, iid_masks=True)
        self.time_masking = TimeMasking(time_mask_param=time_mask_param, iid_masks=True)

    def forward(self, x: torch.Tensor, augment: bool = False, normalize: bool = True) -> torch.Tensor:
        """
        x: batch of waveforms (batch_size, time) -> (B, T, F).
        normalize=False returns the dB spectrogram before min-max (and without the spectrogram-domain
        augmentations), for windowed inference (data/windowing.py).
        """
        eq = None
        if augment:
            x = self.aug.noise(self.aug.reverb(x))
            eq = self.draw_eq(x)

        x = self.to_db(x, eq)  # -> B, F, T
        if not normalize:
            return x.transpose(1, 2)
        x = minmax_normalize(x)  # -> B, F, T  float for all the rest

        if augment and self.use_random_gain:
            x = apply_random_gain(x)

        if augment and self.use_bernoulli_noise:
            x = apply_bernoulli_noise(x, p_apply=self.bernoulli_noise_chance)

        if augment and self.use_tf_mask:
            for _ in range(self.tf_mask_repeats):
                x = self.time_masking(x)
                x = self.freq_masking(x)

        return x.transpose(1, 2)  # B, T, F


# Upstream SSL Data Modules
class SSLDataset(Dataset):
    def __init__(self, df: pd.DataFrame, sample_dur: Union[int, float] = 3, sr: int = 32000,
                 random_offset: bool = True) -> None:
        super().__init__()
        self.df = df
        self.random_offset = random_offset
        self.sr = sr
        self.sample_dur = sample_dur
        self.num_samples = int(sample_dur * sr)
        self.size = self.df.audio_file.unique().shape[0]

    MAX_TRIES = 20

    def __getitem__(self, idx: int) -> torch.Tensor:
        # A manifest may list files that were unreadable when it was built (audio_duration NaN: still uploading,
        # see ssl_manifest keep_unreadable). They are probed at every read and used once valid; a file that cannot
        # be read is replaced by another (a random one for training, the next one for validation).
        for _ in range(self.MAX_TRIES):
            entry = self.df.iloc[idx]
            f, dur = entry[['audio_file', 'audio_duration']]
            try:
                if not dur == dur:  # NaN: length unknown when the manifest was built
                    dur = sf.info(f.decode() if isinstance(f, bytes) else f).duration
                if self.random_offset:
                    offset = max(0, random.uniform(0, dur - self.sample_dur))
                else:  # deterministic center crop (validation)
                    offset = max(0, (dur - self.sample_dur) / 2)
                x, _ = librosa.load(path=f, sr=self.sr, offset=offset, duration=self.sample_dur, mono=True,
                                    res_type='soxr_vhq')
                if x.size:
                    x = torch.from_numpy(x)
                    return nn.functional.pad(x, (0, self.num_samples - x.shape[0]))
            except Exception:  # noqa: BLE001 (empty / partly written / corrupt wav)
                pass
            idx = random.randrange(self.size) if self.random_offset else (idx + 1) % self.size
        raise RuntimeError(f'SSLDataset: {self.MAX_TRIES} unreadable files in a row (last: {f!r})')

    def __len__(self) -> int:
        return self.size

    def collate_fn(self, x: List[torch.Tensor]) -> torch.Tensor:
        return torch.stack(x).float()


def patch_mask(b: int, t: int, f: int, patch_frames: int, patch_bins: int, ratio: float, device) -> torch.Tensor:
    """Bird-MAE random patch masking -> (B, T, F) bool, True = masked. The spectrogram is tiled by
    patch_frames x patch_bins patches (the last row/column may be ragged); exactly round(ratio * N) of the N patches
    are masked in every example, a fresh pattern per example (rank of uniform noise, as Bird-MAE's argsort)."""
    nt, nf = math.ceil(t / patch_frames), math.ceil(f / patch_bins)
    n_mask = int(round(ratio * nt * nf))
    rank = torch.rand(b, nt * nf, device=device).argsort(1).argsort(1)
    m = (rank < n_mask).view(b, nt, nf)
    return m.repeat_interleave(patch_frames, 1).repeat_interleave(patch_bins, 2)[:, :t, :f]


def span_mask(b: int, t: int, f: int, min_len: int, max_len: int, device) -> torch.Tensor:
    """Time-span masking over all bins -> (B, T, F) bool. Period P = max_len, n = T // P spans (a trailing partial
    period gets none); each starts U[0, P/2] frames into its period and lasts U[min_len, max_len] frames (it may run
    into the next period). With 50/200 this is the old masker, drawn per example instead of per batch. Position bias
    (as in the old masker): frames before the first start (< P/2) are never masked and the trailing partial period
    only by spill-over from the last span."""
    n = t // max_len
    m = torch.zeros(b, t, dtype=torch.bool, device=device)
    if n:
        start = torch.arange(n, device=device) * max_len + torch.randint(0, max_len // 2 + 1, (b, n), device=device)
        end = start + torch.randint(min_len, max_len + 1, (b, n), device=device)
        tt = torch.arange(t, device=device).view(1, 1, -1)
        m = ((tt >= start[..., None]) & (tt < end[..., None])).any(1)
    return m[:, :, None].expand(b, t, f)


class MAEDataTransforms(_SpecFrontEnd):
    """
    Returns (x, y, mask): noisy input, clean target, (B, T, F) bool mask (True = masked; the model fills the masked
    cells, see MAENet). Reverb and EQ are data augmentations: drawn once and applied to input AND target (else the
    masked cells would carry an irreducible channel error). Noise (with the gain-widened SNR), the legacy random
    gain and Bernoulli noise are input-only corruptions. Order: reverb (waveform) -> target: STFT -> EQ -> dB ->
    min-max; input: noise -> STFT -> EQ (same curve) -> dB -> min-max [-> gain -> Bernoulli].
    """

    def __init__(self,
                 sr: int = 32000,
                 n_fft: int = 512,
                 hop_length: int = 64,
                 top_db: Union[int, float] = 80,
                 use_random_gain: bool = True,
                 use_color_noise: bool = True,
                 color_noise_chance: float = .9,
                 use_bernoulli_noise: bool = False,
                 bernoulli_noise_chance: float = 0.9,
                 mask_mode: str = 'time_span',
                 mask_ratio: float = 0.75,
                 patch_frames: int = 80,
                 patch_bins: int = 32,
                 span_min_frames: int = 50,
                 span_max_frames: int = 200,
                 channel_aug: Optional[ChannelAugment] = None) -> None:

        super().__init__(sr, n_fft, hop_length, top_db, channel_aug or ChannelAugment(
            sr=sr, use_color_noise=use_color_noise, color_noise_chance=color_noise_chance))
        assert mask_mode in ('patch', 'time_span'), mask_mode
        self.use_random_gain = use_random_gain
        self.use_bernoulli_noise = use_bernoulli_noise
        self.bernoulli_noise_chance = bernoulli_noise_chance
        self.mask_mode = mask_mode
        self.mask_ratio = mask_ratio
        self.patch_frames, self.patch_bins = patch_frames, patch_bins
        self.span_min_frames, self.span_max_frames = span_min_frames, span_max_frames

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: batch of waveforms (batch_size, time) -> (x, y, mask), each (B, T, F)
        """
        x = self.aug.reverb(x)
        eq = self.draw_eq(x)

        # target
        y = minmax_normalize(self.to_db(x, eq)).transpose(1, 2)  # B, T, F

        # input
        x = minmax_normalize(self.to_db(self.aug.noise(x), eq))  # B, F, T
        if self.use_random_gain:
            x = apply_random_gain(x)
        if self.use_bernoulli_noise:
            x = apply_bernoulli_noise(x, p_apply=self.bernoulli_noise_chance)
        x = x.transpose(1, 2)  # B, T, F

        return x, y, self.mask(*x.shape, device=x.device)

    def mask(self, b: int, t: int, f: int, device) -> torch.Tensor:
        if self.mask_mode == 'patch':
            return patch_mask(b, t, f, self.patch_frames, self.patch_bins, self.mask_ratio, device)
        return span_mask(b, t, f, self.span_min_frames, self.span_max_frames, device)


class OSCDataTransforms(_SpecFrontEnd):
    """One augmented view; call it twice for the two views (all augmentations drawn independently per view)."""

    def __init__(self,
                 sr: int = 32000,
                 n_fft: int = 512,
                 hop_length: int = 64,
                 top_db: Union[int, float] = 80,
                 use_random_gain: bool = True,
                 use_color_noise: bool = True,
                 color_noise_chance: float = 1.0,
                 use_bernoulli_noise: bool = True,
                 bernoulli_noise_chance: float = 1.0,
                 channel_aug: Optional[ChannelAugment] = None) -> None:

        super().__init__(sr, n_fft, hop_length, top_db, channel_aug or ChannelAugment(
            sr=sr, use_color_noise=use_color_noise, color_noise_chance=color_noise_chance))
        self.use_random_gain = use_random_gain
        self.use_bernoulli_noise = use_bernoulli_noise
        self.bernoulli_noise_chance = bernoulli_noise_chance

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: batch of waveforms (batch_size, time)
        """

        x = self.aug.noise(self.aug.reverb(x))
        eq = self.draw_eq(x)
        x = minmax_normalize(self.to_db(x, eq))  # -> B, F, T  float for all the rest

        if self.use_random_gain:
            x = apply_random_gain(x)

        if self.use_bernoulli_noise:
            x = apply_bernoulli_noise(x, p_apply=self.bernoulli_noise_chance, min_keep_prob=0.7)

        return x.transpose(1, 2)  # B, T, F
