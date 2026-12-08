__author__ = "Houtan Ghaffari"
__email__ = "houtan.ghaffari@gmail.com"
__version__ = "1.0.0"

import math
import random
import torch


def apply_bernoulli_noise(x: torch.Tensor, p_apply: float = 1, min_keep_prob: float = 0.7) -> torch.Tensor:
    """
    Applies Bernoulli noise to a batched tensor as a data augmentation.

    Args:
        x: Input tensor of shape (B, ...).
        p_apply: The probability (0.0 to 1.0) that a given sample is augmented.
        min_keep_prob: The lower bound for the noise intensity (keeps between min_keep_prob and 1.0).
    """
    if p_apply <= 0.0:
        return x

    shape = [x.size(0)] + [1] * (x.ndim - 1)

    # decide the items in the batch get augmented (1 = augment, 0 = skip)
    apply_mask = torch.empty(shape, device=x.device, dtype=x.dtype).bernoulli_(p_apply).bool()

    # random noise probabilities for the whole batch
    p = torch.empty(shape, device=x.device, dtype=x.dtype).uniform_(min_keep_prob, 1.0)

    # if a sample is not selected for augmentation, force its keep-probability to 1.0 (no noise)
    p = torch.where(apply_mask, p, 1.0)

    return x * torch.bernoulli(p.expand_as(x))


def apply_random_gain(x: torch.Tensor) -> torch.Tensor:
    """ x: a batch of audio waveforms of shape (B, T) """
    return x * random.uniform(0.5, 1)


def apply_color_noise(x: torch.Tensor, p_apply: float, snr_min: float = 5.0, snr_max: float = 25.0,
                      gain_db_max: float = 0.0) -> torch.Tensor:
    """
    Applies power-law noise to a 1D audio waveform or a batch of waveforms.
    Expects x of shape (batch, num_samples) or (num_samples,).
    SNR ~ U(snr_min, snr_max) dB; gain_db_max > 0 shifts it by U(-gain_db_max, gain_db_max) (a signal gain over a
    fixed noise floor). With gain_db_max = 0 the random draws are the same as before the gain existed.
    """
    squeeze_output = False
    if x.ndim == 1:
        x = x.unsqueeze(0)
        squeeze_output = True

    batch_size, num_samples = x.shape
    device = x.device
    dtype = x.dtype

    # f_decay: 1.0 is pink, 2.0 is brown, -1.0 is blue, -2.0 is violet
    f_decay = torch.empty((batch_size, 1), dtype=dtype, device=device).uniform_(-2.0, 2.0)
    snr_db = torch.empty((batch_size, 1), dtype=dtype, device=device).uniform_(snr_min, snr_max)
    noise = torch.randn(batch_size, num_samples, dtype=dtype, device=device)

    spec = torch.fft.rfft(noise, dim=1)
    freqs = torch.arange(1, spec.shape[1] + 1, dtype=dtype, device=device).unsqueeze(0)
    mask = 1.0 / (freqs ** (f_decay / 2.0))  # divide f_decay by 2 because we are working in power not amplitude
    spec *= mask

    noise = torch.fft.irfft(spec, n=num_samples, dim=1)
    noise = noise / (1e-8 + noise.square().mean(dim=-1, keepdim=True).sqrt())

    prob_mask = torch.empty((batch_size, 1), dtype=dtype, device=device).bernoulli_(p_apply)
    if gain_db_max > 0:
        snr_db = snr_db + torch.empty_like(snr_db).uniform_(-gain_db_max, gain_db_max)

    clean_rms = x.square().mean(dim=-1, keepdim=True).sqrt()
    noise_amp = clean_rms / (10 ** (snr_db / 20.0))
    noise_amp = noise_amp * prob_mask

    out = x + (noise_amp * noise)
    return out.squeeze(0) if squeeze_output else out


def apply_reverb(x: torch.Tensor, p_apply: float, sr: int, rt60_min: float = 0.05, rt60_max: float = 0.3,
                 wet_range=(0.1, 0.5), eps: float = 1e-8) -> torch.Tensor:
    """
    Synthetic room reverb on a batch of waveforms (B, N), applied to each example with probability p_apply.
    Causal RIR = Gaussian noise under an exponential envelope that decays 60 dB at RT60 ~ U(rt60_min, rt60_max),
    unit energy; linear convolution by FFT (length >= N + L - 1, no circular wrap), random wet/dry mix
    U(wet_range), trimmed to N samples and RMS-matched to the input (eps guards near-silent crops).
    """
    b, n = x.shape
    length = max(1, int(math.ceil(rt60_max * sr)))
    rt60 = torch.empty((b, 1), device=x.device).uniform_(rt60_min, rt60_max)
    t = torch.arange(length, device=x.device) / sr
    rir = torch.randn(b, length, device=x.device) * torch.exp(-math.log(1000.0) * t / rt60)
    rir = rir / rir.norm(dim=1, keepdim=True).clamp_min(eps)
    wet = torch.empty((b, 1), device=x.device).uniform_(*wet_range)
    apply = torch.empty((b, 1), device=x.device).bernoulli_(p_apply).bool()

    n_fft = 1 << (n + length - 2).bit_length()  # next power of 2 >= n + length - 1
    xf = x.float()
    y = torch.fft.irfft(torch.fft.rfft(xf, n=n_fft) * torch.fft.rfft(rir, n=n_fft), n=n_fft)[:, :n]
    y = (1 - wet) * xf + wet * y
    rms = lambda v: v.square().mean(dim=1, keepdim=True).sqrt()
    y = y * rms(xf) / rms(y).clamp_min(eps)
    return torch.where(apply, y, xf).to(x.dtype)


def random_eq_db(batch: int, n_bins: int, max_db: float, p_apply: float, device, max_bumps: int = 3) -> torch.Tensor:
    """
    Smooth random EQ curves (B, n_bins) in dB: a sum of 1..max_bumps Gaussian bumps over the frequency axis
    (random centre, width and sign), scaled to a peak |gain| ~ U(0, max_db); all-zero for examples not selected
    (probability 1 - p_apply).
    """
    f = torch.linspace(0, 1, n_bins, device=device)
    centre = torch.rand(batch, max_bumps, 1, device=device)
    width = torch.empty(batch, max_bumps, 1, device=device).uniform_(0.03, 0.3)
    amp = torch.empty(batch, max_bumps, 1, device=device).uniform_(-1, 1)
    n_bumps = torch.randint(1, max_bumps + 1, (batch, 1, 1), device=device)
    active = torch.arange(max_bumps, device=device).view(1, -1, 1) < n_bumps
    curve = (amp * active * torch.exp(-0.5 * ((f - centre) / width) ** 2)).sum(1)  # (B, n_bins)
    peak = torch.empty(batch, 1, device=device).uniform_(0, max_db)
    apply = torch.empty(batch, 1, device=device).bernoulli_(p_apply)
    return curve / curve.abs().amax(1, keepdim=True).clamp_min(1e-6) * peak * apply


class ChannelAugment(torch.nn.Module):
    """
    Recording-channel augmentations shared by DataTransforms (CosFace, augment=True), MAEDataTransforms and
    OSCDataTransforms (drawn independently per view). The transforms run:

        reverb (waveform) -> coloured noise at a gain-widened SNR (waveform) -> STFT power -> EQ (x 10^(dB/10) on
        the power) -> dB (top_db clamp) -> min-max

    Gain: every input is a per-recording min-max-normalised dB spectrogram, so a waveform gain on its own is a
    no-op. The +-gain_db_max gain therefore acts only through the noise: whenever coloured noise is applied, its SNR
    U(snr_min, snr_max) is shifted by U(-gain_db_max, gain_db_max) (signal gain over a fixed noise floor; 5..25 dB
    +-12 dB gives -7..37 dB). Examples without noise get no gain (there is no separate gain probability).
    EQ comes after the noise on purpose: it simulates the recording channel (microphone, box), which shapes the
    noise too; it acts on the power before the dB/top_db clamp, so the clamp and min-max see the EQ'd spectrum.
    Reverb tails smear into the gaps between syllables (frames CosFace ignores unless cosface_background).
    All draws use the torch RNG, so validation with a fixed torch seed is deterministic.
    """

    def __init__(self, sr: int = 32000, use_color_noise: bool = False, color_noise_chance: float = 0.2,
                 snr_min: float = 5.0, snr_max: float = 25.0, use_gain_db: bool = False, gain_db_max: float = 12.0,
                 use_random_eq: bool = False, eq_chance: float = 0.5, eq_max_db: float = 6.0,
                 use_reverb: bool = False, reverb_chance: float = 0.3, rt60_min: float = 0.05, rt60_max: float = 0.3):
        super().__init__()
        self.sr = sr
        self.use_color_noise, self.color_noise_chance = use_color_noise, color_noise_chance
        self.snr_min, self.snr_max = snr_min, snr_max
        self.gain_db_max = gain_db_max if use_gain_db else 0.0
        self.use_random_eq, self.eq_chance, self.eq_max_db = use_random_eq, eq_chance, eq_max_db
        self.use_reverb, self.reverb_chance, self.rt60 = use_reverb, reverb_chance, (rt60_min, rt60_max)

    def reverb(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_reverb or self.reverb_chance <= 0:
            return x
        return apply_reverb(x, self.reverb_chance, self.sr, *self.rt60)

    def noise(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_color_noise:
            return x
        return apply_color_noise(x, self.color_noise_chance, self.snr_min, self.snr_max, self.gain_db_max)

    def eq(self, batch: int, n_bins: int, device):
        """(B, n_bins, 1) multiplicative power gain, or None when EQ is off."""
        if not self.use_random_eq or self.eq_chance <= 0:
            return None
        return (10 ** (random_eq_db(batch, n_bins, self.eq_max_db, self.eq_chance, device) / 10)).unsqueeze(-1)


def channel_augment_from_args(args) -> ChannelAugment:
    return ChannelAugment(
        sr=args.sr, use_color_noise=args.use_color_noise, color_noise_chance=args.color_noise_chance,
        snr_min=args.color_noise_snr_min, snr_max=args.color_noise_snr_max, use_gain_db=args.use_gain_db,
        gain_db_max=args.gain_db_max, use_random_eq=args.use_random_eq, eq_chance=args.eq_chance,
        eq_max_db=args.eq_max_db, use_reverb=args.use_reverb, reverb_chance=args.reverb_chance,
        rt60_min=args.reverb_rt60_min, rt60_max=args.reverb_rt60_max)
