"""Extract encoder embeddings from a pretrained MAE/OSC/CosFace checkpoint.

For every recording of the selected bird(s) in a run's manifest this computes frame-level
features (2 ms frames at sr=32k, hop=64) and saves two pooled views:

  files.csv + file_emb.npy        one mean embedding per recording (all frames)
  syllables.csv + syllable_emb.npy one mean embedding per annotated segment (onset/offset/label
                                   from the bird's annotation JSON), when annotations are given

--features encoder (default) takes the encoder output (hidden_dim; for CosFace runs with a projector
this is the general-purpose "foundation" embedding); --features projector takes CosFace's projector
output (projector_dim, the space the CosFace loss shaped; only for checkpoints with a projector).

Preprocessing matches training (no augmentation, no masking): power spectrogram -> drop DC -> dB
(top_db=80), then data/windowing.py: the song is cut into windows of the training crop length
(sample_dur) with --context-s (0.25 s) of context on each side of a core; every window is
min-max normalised on its own like a training crop, and only the cores are kept. --legacy-window
reproduces the earlier behaviour (core = sample_dur, 0.5 s context, per-song min-max) so older
outputs can be regenerated. The window settings are recorded in info.json.

Example:
  python embed.py --run-dir logs/ssl_mae/mae_6birds_2026_12_01_07_14_42 --birds RO \
      --annotations /home/labs/yardenc/vak/data/RO/RO_annotation_RO_merged_2310.json
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchaudio.transforms import Spectrogram, AmplitudeToDB

from data.windowing import encode_windows, window_frames, window_info
from device_utils import pick_device
from models.ssl import MAENet, OSCNet
from models.cosface import CosFaceNet


class WavDataset(Dataset):
    def __init__(self, files, sr):
        self.files, self.sr = list(files), sr

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        x, _ = librosa.load(self.files[i], sr=self.sr, mono=True, res_type='soxr_vhq')
        return i, torch.from_numpy(x)


def encoder_precision(device, precision=None) -> str:
    """'fp16' or 'fp32' for inference. Default (None / 'auto'): fp16 on Apple's mps, fp32 elsewhere; the environment
    variable BIRDSONG_ENCODER_PRECISION=fp32|fp16 overrides it. On an M-series Mac the half encoder (LSTMs included)
    embeds ~2x faster with half the memory; on 2,452 annotated syllables of 5 birds its segment embeddings had cosine
    1.00000 to fp32 and the head gave the same label to every one, so heads trained on fp32 embeddings stay valid."""
    precision = precision if precision not in (None, '', 'auto') else os.environ.get('BIRDSONG_ENCODER_PRECISION', 'auto')
    if precision in ('auto', ''):
        precision = 'fp16' if str(device).startswith('mps') else 'fp32'
    if precision not in ('fp16', 'fp32'):
        raise ValueError(f'encoder precision {precision!r}: use fp16, fp32 or auto')
    return precision


def load_encoder(ckpt_path, cfg, device, features='encoder', precision=None):
    """The run's model rebuilt from the checkpoint's own state_dict keys/shapes (mask_token, projector.*, number of
    prototypes / clusters), so old and new checkpoints load. Returns (module, ckpt info): the encoder, or
    encoder + projector for features='projector' (CosFace checkpoints with a projector only). The module is cast to
    float16 when encoder_precision(device, precision) says so (default: on mps); it takes float32 input either way
    and its output dtype follows (callers take .float()); info['precision'] records which."""
    if cfg['task'] == 'ssl_dae':  # ae_pretrain's DAE: embeds waveforms (zero_shot_label.embed_song), fp32 only
        if features != 'encoder':
            raise ValueError(f'--features {features}: a DAE run has encoder features only')
        from dae.encoder import load_dae_encoder
        return load_dae_encoder(ckpt_path, cfg, device)
    if cfg['task'] == 'ssl_songmae':  # birdsong_mae's SongMAE: embeds waveforms (zero_shot_label.embed_song), fp32
        if features != 'encoder':
            raise ValueError(f'--features {features}: a SongMAE run has encoder features only')
        from songmae.encoder import load_songmae_encoder
        return load_songmae_encoder(ckpt_path, cfg, device)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = ckpt['state_dict']
    kw = dict(input_dim=cfg['input_dim'], hidden_dim=cfg['hidden_dim'], num_layers=cfg['num_layers'])
    if cfg['task'] == 'cosface':
        proj = dict(projector_hidden_dim=sd['projector.1.weight'].shape[0],
                    projector_dim=sd['projector.3.weight'].shape[0]) if 'projector.1.weight' in sd else {}
        model = CosFaceNet(num_classes=sd['head.prototypes'].shape[0], **kw, **proj)
    elif cfg['task'] == 'ssl_osc':
        model = OSCNet(**kw, num_clusters=sd['v'].shape[0])
    else:
        model = MAENet(**kw, mask_token='mask_token' in sd)
    model.load_state_dict(sd)
    if features == 'projector':
        if getattr(model, 'projector', None) is None:
            raise ValueError(f'--features projector: {ckpt_path} ({cfg["task"]}) has no projector')
        module = torch.nn.Sequential(model.encoder, model.projector)
    elif features == 'encoder':
        module = model.encoder
    else:
        raise ValueError(f'unknown features {features!r}')
    info = {k: ckpt[k] for k in ('step', 'val_loss', 'val_syl_loss', 'best_metric') if k in ckpt}
    info['precision'] = encoder_precision(device, precision)
    module = module.to(device).eval()
    if info['precision'] == 'fp16':
        module = module.half()
    return module, info


def add_window_args(p):
    """--features / --context-s / --legacy-window, shared by embed.py, zero_shot_label.py, visualize_results.py."""
    p.add_argument('--features', choices=['encoder', 'projector'], default='encoder',
                   help='encoder output (default) or CosFace projector output')
    p.add_argument('--context-s', type=float, default=None,
                   help='context on each side of every window core (default 0.25 s; 0.5 s with --legacy-window)')
    p.add_argument('--legacy-window', action='store_true',
                   help='old windowing: core = sample_dur, 0.5 s context, per-song min-max (regenerate old outputs)')


def out_tag(a, cfg) -> str:
    """Suffix of the default output dir, so the new windowing does not overwrite earlier (legacy) outputs."""
    tag = '' if a.legacy_window else f"_win{cfg['sample_dur']:g}s"
    return tag + ('_projector' if a.features == 'projector' else '')


def load_annotations(paths):
    """{wav basename: (human_verified, [[onset_s, offset_s, label], ...])} from the bird annotation JSONs."""
    ann = {}
    for p in paths:
        for entries in json.load(open(p)).values():
            for e in entries:
                ann[e['file_name']] = (bool(e.get('human_verified', False)), e['segments'])
    return ann


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', required=True, help='training run dir (config.json, manifest.csv, *.pt)')
    p.add_argument('--checkpoint', default=None, help='default: the best_*.pt in --run-dir')
    p.add_argument('--birds', nargs='+', required=True)
    p.add_argument('--annotations', nargs='*', default=[], help='annotation JSON(s) with segments per file')
    p.add_argument('--out-dir', default=None, help='default: <run-dir>/embeddings/<birds>_step<N>[_win<dur>s]'
                                                   '[_projector] (no _win suffix with --legacy-window)')
    add_window_args(p)
    p.add_argument('--batch-windows', type=int, default=64)
    p.add_argument('--num-workers', type=int, default=6)
    p.add_argument('--device', default='auto', type=pick_device,
                   help='auto (default): cuda if available, else mps, else cpu')
    p.add_argument('--limit', type=int, default=None, help='only the first N files (smoke test)')
    a = p.parse_args()

    run_dir = Path(a.run_dir)
    cfg = json.load(open(run_dir / 'config.json'))
    ckpt_path = Path(a.checkpoint) if a.checkpoint else next(run_dir.glob('best_*.pt'))
    encoder, ckpt_info = load_encoder(ckpt_path, cfg, a.device, a.features)
    sr, hop = cfg['sr'], cfg['hop_length']
    core, ctx = window_frames(cfg['sample_dur'], sr, hop, a.context_s, a.legacy_window)

    df = pd.read_csv(run_dir / 'manifest.csv')
    df = df[df.bird.isin(a.birds)].reset_index(drop=True)
    if a.limit:
        df = df.iloc[:a.limit]
    ann = load_annotations(a.annotations)
    df['annotated'] = df.audio_file.map(lambda f: os.path.basename(f) in ann and len(ann[os.path.basename(f)][1]) > 0)

    out_dir = Path(a.out_dir or run_dir / 'embeddings' /
                   f"{'_'.join(a.birds)}_step{ckpt_info.get('step', 'NA')}{out_tag(a, cfg)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    win = window_info(core, ctx, a.legacy_window, hop / sr)
    print(f'checkpoint {ckpt_path} {ckpt_info} features={a.features}\n{len(df)} files ({df.annotated.sum()} with '
          f'segments, {df.audio_duration.sum() / 3600:.1f} h) -> {out_dir}  device={a.device}\nwindows {win}',
          flush=True)

    spec_fn = Spectrogram(n_fft=cfg['n_fft'], hop_length=hop, power=2).to(a.device)
    db_fn = AmplitudeToDB('power', top_db=80).to(a.device)
    loader = DataLoader(WavDataset(df.audio_file, sr), batch_size=None, num_workers=a.num_workers,
                        prefetch_factor=4 if a.num_workers else None)

    file_emb = None  # (files, D), D from the module's output
    n_frames = np.zeros(len(df), dtype=np.int64)
    syl_rows, syl_emb = [], []
    t0 = time.time()
    for n, (i, x) in enumerate(loader, 1):
        x = x.to(a.device)
        s = db_fn(spec_fn(x)[1:].unsqueeze(0))  # (1, F, T) dB
        s = s.squeeze(0).T.contiguous()  # (T, F), not normalised: windowing normalises
        h = encode_windows(encoder, s, core, ctx, a.batch_windows, legacy=a.legacy_window)  # (T, D)
        if file_emb is None:
            file_emb = np.zeros((len(df), h.shape[1]), dtype=np.float32)
        file_emb[i], n_frames[i] = h.mean(0).cpu().numpy(), h.shape[0]

        name = os.path.basename(df.audio_file[i])
        if name in ann:
            verified, segs = ann[name]
            for k, (on, off, label) in enumerate(s[:3] for s in segs):
                f0 = math.floor(on * sr / hop)
                f1 = min(math.ceil(off * sr / hop) + 1, h.shape[0])
                if f1 <= f0:
                    continue
                syl_emb.append(h[f0:f1].mean(0).cpu().numpy())
                syl_rows.append(dict(file_idx=i, audio_file=df.audio_file[i], bird=df.bird[i], seg_idx=k,
                                     onset_s=on, offset_s=off, label=label, human_verified=verified))
        if n % 500 == 0 or n == len(df):
            el = time.time() - t0
            print(f'{n}/{len(df)} files | {el / 60:.1f} min | eta {el / n * (len(df) - n) / 60:.1f} min', flush=True)

    df['n_frames'] = n_frames
    df.to_csv(out_dir / 'files.csv', index=False)
    np.save(out_dir / 'file_emb.npy', file_emb if file_emb is not None else np.zeros((0, 0), np.float32))
    if syl_rows:
        pd.DataFrame(syl_rows).to_csv(out_dir / 'syllables.csv', index=False)
        np.save(out_dir / 'syllable_emb.npy', np.stack(syl_emb).astype(np.float32))
    json.dump(dict(checkpoint=str(ckpt_path), **ckpt_info, birds=a.birds, annotations=a.annotations,
                   features=a.features, emb_dim=int(file_emb.shape[1]) if file_emb is not None else None, **win,
                   frame_s=hop / sr, n_files=len(df), n_syllables=len(syl_rows)),
              open(out_dir / 'info.json', 'w'), indent=2)
    print(f'done: {len(df)} file embeddings, {len(syl_rows)} syllable embeddings in {out_dir}', flush=True)


if __name__ == '__main__':
    main()
