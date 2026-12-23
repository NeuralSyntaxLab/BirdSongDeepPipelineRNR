"""The SongMAE paper's spectrogram (Section 3.3), identical to birdsong_mae's `mel_spectrogram_raw`:

    audio resampled to 32 kHz -> 128-bin log-mel, 1024-sample FFT, 32 ms (1024-sample) Hann window,
    160-sample (5 ms) hop -> log(power + 1e-6) -> dataset-wide z-score (mean / std of the training files).

torchaudio's MelSpectrogram defaults apply exactly as in birdsong_mae (f_min 0, f_max = sr / 2 = 16 kHz, HTK mel
scale, no filter norm, center=True with reflect padding), so mel frame j is centred at j * 5 ms.

Sample rate: all of this repo's recordings are 44.1 kHz. head_label.py / zero_shot_label.py load songs at the run's
`sr` (32 kHz) with librosa soxr_vhq, and the training cache (songmae/build_cache.py) loads its files the same way,
so SongMAE sees the same 32 kHz waveform in training and in evaluation, and 32 kHz is the paper's rate.
"""

import torch

SPEC_DEFAULT = dict(spec_type='mel', sr=32000, n_mels=128, n_fft=1024, win_length=1024, hop_length=160,
                    f_min=0.0, f_max=None, log_eps=1e-6)


class LogMel(torch.nn.Module):
    """1-D waveform at spec['sr'] (tensor) -> (n_mels, T) float32 log-mel (not yet z-scored)."""

    def __init__(self, spec=None):
        super().__init__()
        from torchaudio.transforms import MelSpectrogram
        self.spec = dict(SPEC_DEFAULT, **(spec or {}))
        s = self.spec
        self.mel = MelSpectrogram(sample_rate=s['sr'], n_fft=s['n_fft'], win_length=s['win_length'],
                                  hop_length=s['hop_length'], window_fn=torch.hann_window, n_mels=s['n_mels'],
                                  power=2.0, f_min=s['f_min'], f_max=s['f_max'])

    @property
    def frame_s(self):
        return self.spec['hop_length'] / self.spec['sr']

    def forward(self, x):
        return torch.log(self.mel(x.float()) + self.spec['log_eps'])
