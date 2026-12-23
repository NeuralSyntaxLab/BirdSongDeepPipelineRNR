"""A trained SongMAE as an encoder for head_label.py / zero_shot_label.py (via their `wave_input` hook).

SongMAE reads its own spectrogram (songmae/frontend.py: 32 kHz log-mel, 128 bins, 5 ms hop, z-scored with the
training cache's statistics), so it takes the song's waveform: zero_shot_label.embed_song calls `embed_wave(x, T)`
for an encoder with `wave_input = True` and keeps this repo's spectrogram for everything else (energy segmentation,
background), so a head trained on SongMAE features sees the same segments, gold frames and background examples as a
head trained on MAE features.

Embedding a song (no masking, decoder unused, as in the paper's inference):
  * the log-mel is cut into windows of the training length W (positional embeddings exist only for W), hop W / 2;
    a song shorter than W is padded with its own per-bin minimum (quiet background);
  * each window -> encoder output (grid_h x grid_w tokens) -> one vector per time patch = the grid_h frequency
    tokens of that time patch concatenated (the paper's per-time-bin embedding, Section 7.1), dim grid_h * embed_dim;
  * each time patch is taken from the window in which it sits most centrally (>= W / 4 of context on both sides,
    except at the song's ends);
  * time patch g covers mel frames [g p, (g + 1) p) and is centred at (g p + (p - 1) / 2) * 5 ms; its vectors are
    linearly interpolated onto this repo's frame centres i * hop / sr (2 ms), clamped at the ends.
"""

import numpy as np
import torch

from songmae.frontend import LogMel
from songmae.root import songmae_module


class SongMAEWaveEncoder(torch.nn.Module):
    wave_input = True

    def __init__(self, model, spec_cfg, in_sr, in_hop, batch_windows=32):
        super().__init__()
        self.model = model.eval()
        self.spec_cfg = dict(spec_cfg)
        self.mel = LogMel({k: spec_cfg[k] for k in ('sr', 'n_mels', 'n_fft', 'win_length', 'hop_length', 'f_min',
                                                     'f_max', 'log_eps') if k in spec_cfg})
        self.mean, self.std = float(spec_cfg['mel_mean']), float(spec_cfg['mel_std'])
        self.W = int(spec_cfg['window_frames'])
        self.p = int(model.patch_time)
        self.in_sr, self.in_hop = int(in_sr), int(in_hop)
        self.mel_s = self.mel.frame_s
        self.emb_dim = int(model.grid_h * model.embed_dim)
        self.batch_windows = batch_windows

    def forward(self, x):
        raise TypeError("the SongMAE encoder embeds waveforms: use embed_wave(x, n_frames) (zero_shot_label.embed_song "
                        "does), not this repo's min-max spectrogram windows")

    @torch.no_grad()
    def logmel(self, x):
        """1-D waveform at in_sr -> (F, Tm) z-scored log-mel on the model's device."""
        dev = next(self.model.parameters()).device
        x = (x if torch.is_tensor(x) else torch.from_numpy(np.asarray(x))).float().to(dev)
        if self.in_sr != self.mel.spec['sr']:
            import torchaudio
            x = torchaudio.functional.resample(x, self.in_sr, self.mel.spec['sr'])
        self.mel.to(dev)
        return (self.mel(x) - self.mean) / self.std

    @torch.no_grad()
    def encode_mel(self, s):
        """(F, Tm) z-scored log-mel -> (G, D) one vector per time patch, G = ceil(Tm / p)."""
        F_, Tm = s.shape
        W, p = self.W, self.p
        G = -(-Tm // p)
        Tp = max(G * p, W)
        if Tp > Tm:  # pad to whole patches / one window with the song's quiet floor
            s = torch.cat([s, s.min(dim=1, keepdim=True).values.expand(F_, Tp - Tm)], dim=1)
        hop = max(p, (W // 2) // p * p)
        starts = list(range(0, Tp - W + 1, hop))
        if starts[-1] != Tp - W:
            starts.append((Tp - W) // p * p)  # last window flush with the (patch-aligned) end
        starts = sorted(set(starts))
        gw = W // p
        centres = np.array([st // p + (gw - 1) / 2 for st in starts])
        g = np.arange(G)
        k_of = np.abs(g[:, None] - centres[None, :]).argmin(1)  # most central window for each time patch
        out = torch.empty(G, self.emb_dim, device=s.device, dtype=torch.float32)
        for b0 in range(0, len(starts), self.batch_windows):
            ks = list(range(b0, min(b0 + self.batch_windows, len(starts))))
            xb = torch.stack([s[:, starts[k]:starts[k] + W] for k in ks])  # (B, F, W)
            fr, _ = self.model.encode_frames(xb)  # (B, gw, D)
            for j, k in enumerate(ks):
                sel = np.flatnonzero(k_of == k)
                if len(sel):
                    out[torch.from_numpy(sel).to(s.device)] = fr[j, torch.from_numpy(sel - starts[k] // p).to(s.device)].float()
        return out

    def to_repo_grid(self, z, n_frames):
        """(G, D) time-patch vectors -> (n_frames, D) at this repo's frame centres, by linear interpolation."""
        t = torch.arange(n_frames, device=z.device, dtype=torch.float64) * (self.in_hop / self.in_sr)
        patch_s = self.p * self.mel_s
        pos = (t / patch_s - (self.p - 1) / (2 * self.p)).clamp(0, z.shape[0] - 1)
        j0 = pos.floor().long()
        j1 = (j0 + 1).clamp(max=z.shape[0] - 1)
        w = (pos - j0).float()[:, None]
        return z[j0] * (1 - w) + z[j1] * w

    @torch.no_grad()
    def embed_wave(self, x, n_frames):
        """1-D waveform at in_sr -> (n_frames, D) float32 frame embeddings on this repo's grid (model's device)."""
        return self.to_repo_grid(self.encode_mel(self.logmel(x)), n_frames)


def load_songmae_encoder(ckpt_path, cfg, device):
    """(SongMAEWaveEncoder on device, info) from an exported best_SongMAE_state_*.pt (songmae/run_pipeline.py)."""
    sm = songmae_module()
    from songmae import fast_attn
    fast_attn.enable(sm)  # same maths as the explicit attention (songmae/bench.py checks), faster on long songs
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model = sm.make_songmae(ck['model_cfg'])
    model.load_state_dict(ck['model_state'])
    enc = SongMAEWaveEncoder(model, ck['spec_cfg'], cfg['sr'], cfg['hop_length']).to(device).eval()
    info = {k: ck[k] for k in ('step', 'val_loss') if k in ck}
    info['precision'] = 'fp32'
    return enc, info
