"""A trained DAE as an encoder for head_label.py / zero_shot_label.py.

The DAE reads its own spectrogram (44.1 kHz, 256/64 STFT, 56 bins of 689-10164 Hz, dB re the file's in-band p99.5,
clipped, standardized with the training cache's mean/std), so it cannot take this repo's min-max windows. It takes the
song's waveform instead: zero_shot_label.embed_song calls `embed_wave(x, T)` for any encoder with `wave_input = True`
and keeps this repo's spectrogram for everything else (energy segmentation, background), so a head trained on DAE
features sees exactly the same segments, gold frames and background examples as a head trained on MAE features.

Frame grid: this repo's frame i is centred at i * hop / sr (torchaudio, center=True; 2 ms at 32 kHz / hop 64);
DAE frame j is centred at (j + 2) * 64 / 44100 s (1.451 ms, unpadded). The DAE codes are linearly interpolated
onto this repo's frame centres (clamped at the ends), so h has this repo's T and every DAE frame contributes.

The waveform arrives at this repo's sr (32 kHz, librosa soxr_vhq) and is resampled to 44.1 kHz with ae_pretrain's own
resample_to_expected. The DAE band ends at 10.2 kHz, far below the 16 kHz Nyquist, so nothing it hears is lost;
dae/run_pipeline.py --check-chain measures the difference to the native 44.1 kHz chain.
"""

import numpy as np
import torch

from dae.ae_root import setup

CHUNK = 8192  # DAE frames per encoder pass; seams are exact (context of one receptive field on each side)


class DAEWaveEncoder(torch.nn.Module):
    wave_input = True

    def __init__(self, model, mean_db, std_db, spec_cfg, in_sr, in_hop):
        super().__init__()
        self.model = model.eval()
        self.mean_db, self.std_db = float(mean_db), float(std_db)
        self.spec_cfg = spec_cfg
        self.in_sr, self.in_hop = int(in_sr), int(in_hop)
        nperseg, hop = spec_cfg.resolve_frame(spec_cfg.fs_expected)
        self.dae_hop_s = hop / spec_cfg.fs_expected
        self.dae_origin = nperseg / 2 / hop  # frame j is centred at (j + origin) * hop_s
        self.margin = model.time_receptive_field()
        self.emb_dim = int(model.d_latent)

    def forward(self, x):
        raise TypeError('the DAE encoder embeds waveforms: use embed_wave(x, n_frames) (zero_shot_label.embed_song '
                        'does), not this repo\'s min-max spectrogram windows')

    def dae_spectrogram(self, x):
        """1-D waveform at in_sr -> ((56, Td) clipped dB, meta), ae_pretrain's chain after its resample step."""
        from spec.pipeline import resample_to_expected, spectrogram_from_array
        y = x.detach().float().cpu().numpy().astype(np.float64) if torch.is_tensor(x) else np.asarray(x, np.float64)
        y, fs, _ = resample_to_expected(y, self.in_sr, self.spec_cfg.fs_expected)
        return spectrogram_from_array(y, fs, self.spec_cfg)

    @torch.no_grad()
    def encode_db(self, s_db):
        """(56, Td) clipped dB -> (Td, D) float32 tensor on the model's device."""
        dev = next(self.model.parameters()).device
        s = torch.from_numpy(((s_db - self.mean_db) / self.std_db).astype(np.float32))[None, None].to(dev)
        T = s.shape[-1]
        parts = []
        for a0 in range(0, T, CHUNK):
            a, b = max(0, a0 - self.margin), min(T, a0 + CHUNK + self.margin)
            z = self.model.encode(s[..., a:b])
            parts.append(z[0, :, a0 - a:a0 - a + min(CHUNK, T - a0)])
        return torch.cat(parts, dim=1).T.float().contiguous()

    def to_repo_grid(self, z, n_frames):
        """(Td, D) DAE codes -> (n_frames, D) at this repo's frame centres, by linear interpolation."""
        t = torch.arange(n_frames, device=z.device, dtype=torch.float64) * (self.in_hop / self.in_sr)
        pos = (t / self.dae_hop_s - self.dae_origin).clamp(0, z.shape[0] - 1)
        j0 = pos.floor().long()
        j1 = (j0 + 1).clamp(max=z.shape[0] - 1)
        w = (pos - j0).float()[:, None]
        return z[j0] * (1 - w) + z[j1] * w

    @torch.no_grad()
    def embed_wave(self, x, n_frames):
        """1-D waveform at in_sr -> (n_frames, D) float32 frame embeddings on this repo's grid (model's device)."""
        s_db, _ = self.dae_spectrogram(x)
        return self.to_repo_grid(self.encode_db(s_db), n_frames)


def load_dae_encoder(ckpt_path, cfg, device):
    """(DAEWaveEncoder on device, info) from an exported best_DAE_state_*.pt (dae/run_pipeline.py export)."""
    setup()
    from model.ae import ConvDenoisingAE  # ae_pretrain
    from spec import SpecConfig  # ae_pretrain
    from dae.ae_root import AE_ROOT

    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    spec_cfg = SpecConfig.from_yaml(AE_ROOT / 'configs' / 'a_stft256.yaml')
    if spec_cfg.hash() != ck['spec_config_hash']:
        raise SystemExit(f"{ckpt_path}: trained on spectrogram config {ck['spec_config_hash']}, but ae_pretrain's "
                         f"configs/a_stft256.yaml now hashes to {spec_cfg.hash()}")
    model = ConvDenoisingAE.from_state_dict(ck['state_dict'], int(ck['f_bins']))
    enc = DAEWaveEncoder(model, ck['standardizer_mean_db'], ck['standardizer_std_db'], spec_cfg,
                         cfg['sr'], cfg['hop_length']).to(device).eval()
    info = {k: ck[k] for k in ('step', 'val_loss') if k in ck}
    info['precision'] = 'fp32'
    return enc, info
