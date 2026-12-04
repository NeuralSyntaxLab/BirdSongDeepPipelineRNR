"""Extract encoder embeddings from a pretrained MAE/OSC checkpoint.

For every recording of the selected bird(s) in a run's manifest this computes frame-level
encoder features (hidden_dim per 2 ms frame at sr=32k, hop=64) and saves two pooled views:

  files.csv + file_emb.npy        one mean embedding per recording (all frames)
  syllables.csv + syllable_emb.npy one mean embedding per annotated segment (onset/offset/label
                                   from the bird's annotation JSON), when annotations are given

Preprocessing matches the repo's inference path (DataTransforms, no augmentation, no masking):
power spectrogram -> drop DC -> dB (top_db=80) -> per-recording min-max. Long recordings are
cut into windows of the training length (sample_dur) plus context on each side so the BiLSTM
sees the sequence lengths it was trained on; only each window's core is kept.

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

from data.birdsong_datasets import minmax_normalize
from models.ssl import MAENet, OSCNet


class WavDataset(Dataset):
    def __init__(self, files, sr):
        self.files, self.sr = list(files), sr

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        x, _ = librosa.load(self.files[i], sr=self.sr, mono=True, res_type='soxr_vhq')
        return i, torch.from_numpy(x)


def load_encoder(ckpt_path, cfg, device):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    kw = dict(input_dim=cfg['input_dim'], hidden_dim=cfg['hidden_dim'], num_layers=cfg['num_layers'])
    model = OSCNet(**kw, num_clusters=cfg['num_clusters']) if cfg['task'] == 'ssl_osc' else MAENet(**kw)
    model.load_state_dict(ckpt['state_dict'])
    return model.encoder.to(device).eval(), {k: ckpt[k] for k in ('step', 'val_loss') if k in ckpt}


@torch.no_grad()
def encode(encoder, spec, core, ctx, batch_windows):
    """spec: (T, F) normalized spectrogram -> (T, D) encoder features, computed in overlapping windows."""
    T = spec.shape[0]
    starts = list(range(0, T, core))
    padded = torch.nn.functional.pad(spec, (0, 0, ctx, ctx + core))  # room for context and last window
    win = torch.stack([padded[s:s + core + 2 * ctx] for s in starts])  # (W, core+2ctx, F)
    out = torch.cat([encoder(win[i:i + batch_windows]) for i in range(0, len(win), batch_windows)])
    return out[:, ctx:ctx + core].reshape(-1, out.shape[-1])[:T]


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
    p.add_argument('--out-dir', default=None, help='default: <run-dir>/embeddings/<birds>_step<N>')
    p.add_argument('--context-s', type=float, default=0.5, help='context on each side of every window')
    p.add_argument('--batch-windows', type=int, default=64)
    p.add_argument('--num-workers', type=int, default=6)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--limit', type=int, default=None, help='only the first N files (smoke test)')
    a = p.parse_args()

    run_dir = Path(a.run_dir)
    cfg = json.load(open(run_dir / 'config.json'))
    ckpt_path = Path(a.checkpoint) if a.checkpoint else next(run_dir.glob('best_*.pt'))
    encoder, ckpt_info = load_encoder(ckpt_path, cfg, a.device)
    sr, hop = cfg['sr'], cfg['hop_length']
    core = int(cfg['sample_dur'] * sr / hop)
    ctx = int(a.context_s * sr / hop)

    df = pd.read_csv(run_dir / 'manifest.csv')
    df = df[df.bird.isin(a.birds)].reset_index(drop=True)
    if a.limit:
        df = df.iloc[:a.limit]
    ann = load_annotations(a.annotations)
    df['annotated'] = df.audio_file.map(lambda f: os.path.basename(f) in ann and len(ann[os.path.basename(f)][1]) > 0)

    out_dir = Path(a.out_dir or run_dir / 'embeddings' / f"{'_'.join(a.birds)}_step{ckpt_info.get('step', 'NA')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'checkpoint {ckpt_path} {ckpt_info}\n{len(df)} files ({df.annotated.sum()} with segments, '
          f'{df.audio_duration.sum() / 3600:.1f} h) -> {out_dir}  device={a.device}', flush=True)

    spec_fn = Spectrogram(n_fft=cfg['n_fft'], hop_length=hop, power=2).to(a.device)
    db_fn = AmplitudeToDB('power', top_db=80).to(a.device)
    loader = DataLoader(WavDataset(df.audio_file, sr), batch_size=None, num_workers=a.num_workers,
                        prefetch_factor=4 if a.num_workers else None)

    file_emb = np.zeros((len(df), cfg['hidden_dim']), dtype=np.float32)
    n_frames = np.zeros(len(df), dtype=np.int64)
    syl_rows, syl_emb = [], []
    t0 = time.time()
    for n, (i, x) in enumerate(loader, 1):
        x = x.to(a.device)
        s = db_fn(spec_fn(x)[1:].unsqueeze(0))  # (1, F, T)
        s = minmax_normalize(s).squeeze(0).T.contiguous()  # (T, F)
        h = encode(encoder, s, core, ctx, a.batch_windows)  # (T, D)
        file_emb[i], n_frames[i] = h.mean(0).cpu().numpy(), h.shape[0]

        name = os.path.basename(df.audio_file[i])
        if name in ann:
            verified, segs = ann[name]
            for k, (on, off, label) in enumerate(segs):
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
    np.save(out_dir / 'file_emb.npy', file_emb)
    if syl_rows:
        pd.DataFrame(syl_rows).to_csv(out_dir / 'syllables.csv', index=False)
        np.save(out_dir / 'syllable_emb.npy', np.stack(syl_emb).astype(np.float32))
    json.dump(dict(checkpoint=str(ckpt_path), **ckpt_info, birds=a.birds, annotations=a.annotations,
                   window_frames=core, context_frames=ctx, frame_s=hop / sr, n_files=len(df),
                   n_syllables=len(syl_rows)), open(out_dir / 'info.json', 'w'), indent=2)
    print(f'done: {len(df)} file embeddings, {len(syl_rows)} syllable embeddings in {out_dir}', flush=True)


if __name__ == '__main__':
    main()
