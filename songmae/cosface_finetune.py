"""CosFace fine-tuning of a pretrained SongMAE encoder on the labelled birds of a cosface run file.

    python -m songmae.cosface_finetune -c configs/runs/cosface_9birds_songmae.json [main.py options, e.g. --lr 1e-4]
        [--val-max-songs 200]

Same recipe as engine/cosface_trainer.py (frame-level CosFace on 2 ms label frames, within-bird negatives,
silence-aware background, per-syllable validation, best checkpoint by best_metric) with the encoder swapped for
SongMAE (songmae/encoder.py): a crop's waveform (sample_dur, 2.0 s = SongMAE's training window) -> channel
augmentation (reverb + coloured noise; the spectrogram-domain EQ of the repo's pipeline is not applied, SongMAE reads
its own log-mel) -> 32 kHz log-mel -> SongMAE encoder (no masking, gradients on) -> one vector per time patch
(4 frequency rows x 384 = 1536) -> interpolated onto the 2 ms grid -> projector -> prototypes.
The encoder trains at lr * encoder_lr_scale, the projector and prototypes at lr. model.pretrained_path = the
SongMAE checkpoint (best_SongMAE_state_*.pt).

Outputs in logs/cosface/<run_name>_<ts>/: the cosface files (history.csv, learning_curves.png, train.log, ...),
best_CosFace_state_*.pt (full model) and encoder/ = the fine-tuned encoder in the layout of a SongMAE run
(config.json + best_SongMAE_state_*.pt), so head_label.py / embed_sample.py take it as --run-dir.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

pre = argparse.ArgumentParser(add_help=False)
pre.add_argument('--val-max-songs', type=int, default=200, help='random subset of val songs per validation (0 = all)')
pre_args, rest = pre.parse_known_args()
sys.argv = [sys.argv[0]] + rest

from config import get_task_config  # noqa: E402
from data.augmentations import channel_augment_from_args  # noqa: E402
from data.birdsong_datasets import BirdSongDataset, DataTransforms  # noqa: E402
from data.factory import _prepare_split_df  # noqa: E402
from engine import infinite_batch_iterator, seed_everything  # noqa: E402
from engine.cosface_trainer import (_cap_background, _class_birds, _frames, _pool_syllables, _restricted,  # noqa: E402
                                    _same_bird, background_cfg, prototype_separation)
from engine.learning_curves import format_progress, update_learning_report  # noqa: E402
from engine.optim import RiseRunDecay, get_optimizer  # noqa: E402
from engine.run_logging import Throughput, get_logger, gpu_mem, log_environment, save_config, setup_run  # noqa: E402
from models.cosface import CosFaceHead, cosface_loss  # noqa: E402
from songmae import fast_attn  # noqa: E402
from songmae.encoder import SongMAEWaveEncoder  # noqa: E402
from songmae.frontend import LogMel  # noqa: E402
from songmae.root import songmae_module  # noqa: E402


class SongMAECosFace(nn.Module):
    """SongMAE encoder [+ projector] + CosFace prototypes. `encoder` is the SongMAE model (lr x encoder_lr_scale)."""

    def __init__(self, ck, num_classes, proj_hidden, proj_dim, in_sr, in_hop):
        super().__init__()
        sm = songmae_module()
        fast_attn.enable(sm)
        self.encoder = sm.make_songmae(ck['model_cfg'])
        self.encoder.load_state_dict(ck['model_state'])
        for n, p in self.encoder.named_parameters():  # the reconstruction decoder is not used
            if 'decoder' in n or 'mask_token' in n:
                p.requires_grad_(False)
        sc = ck['spec_cfg']
        self.spec_cfg = dict(sc)
        self.mel = LogMel({k: sc[k] for k in ('sr', 'n_mels', 'n_fft', 'win_length', 'hop_length', 'f_min', 'f_max',
                                              'log_eps') if k in sc})
        self.mean, self.std, self.W = float(sc['mel_mean']), float(sc['mel_std']), int(sc['window_frames'])
        self.p = int(self.encoder.patch_time)
        self.in_sr, self.in_hop = in_sr, in_hop
        D = int(self.encoder.grid_h * self.encoder.embed_dim)
        self.projector = None
        if proj_hidden:
            self.projector = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, proj_hidden), nn.GELU(),
                                           nn.Linear(proj_hidden, proj_dim))
        self.head = CosFaceHead(proj_dim if proj_hidden else D, num_classes)

    def project(self, h):
        return self.projector(h) if self.projector is not None else h

    def features(self, x, n_frames):
        """x: (B, N) waveforms at the run's sr -> (B, n_frames, D') frame features on the repo's 2 ms grid."""
        assert self.in_sr == self.mel.spec['sr'], 'SongMAE fine-tuning expects the run sr = the encoder sr (32 kHz)'
        m = (self.mel(x.float()) - self.mean) / self.std  # (B, F, T)
        T = m.shape[-1]
        if T < self.W:
            m = torch.cat([m, m.amin(dim=(1, 2), keepdim=True).expand(m.shape[0], m.shape[1], self.W - T)], dim=-1)
        m = m[..., :self.W]
        enc, gh, gw = self.encoder.encode_grad(m)  # (B, gh*gw, E): train/eval mode of the caller, gradients on
        B = enc.shape[0]
        fr = enc.reshape(B, gh, gw, -1).permute(0, 2, 1, 3).reshape(B, gw, -1)  # (B, gw, gh*E)
        t = torch.arange(n_frames, device=fr.device, dtype=torch.float32) * (self.in_hop / self.in_sr)
        pos = (t / (self.p * self.mel.frame_s) - (self.p - 1) / (2 * self.p)).clamp(0, gw - 1)
        j0 = pos.floor().long()
        j1 = (j0 + 1).clamp(max=gw - 1)
        w = (pos - j0).to(fr.dtype)[None, :, None]
        return self.project(fr[:, j0] * (1 - w) + fr[:, j1] * w)

    def forward(self, x, n_frames):
        return self.head(self.features(x, n_frames))


@torch.no_grad()
def validate(model, wenc, loader, args, class_birds, same_bird):
    """Whole val songs through SongMAE's own windowed inference (songmae/encoder.py embed_wave), then as
    cosface_validate: frame metrics + per-syllable metrics (mean of the normalised frame features of each segment)."""
    from sklearn.metrics import f1_score
    model.eval()
    bg = args.cosface_background
    sb = same_bird.to(args.device) if same_bird is not None else None
    loss_sum, n = 0.0, 0
    y_true, y_pred = [], []
    s_loss, s_true, s_pred, s_amb = 0.0, [], [], 0
    for x, y, seg, n_samples in loader:
        L = int(n_samples[0])
        T = math.ceil(L / args.hop_length)
        if T == 0:
            continue
        with torch.autocast(device_type=args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
            h = wenc.embed_wave(x[0, :L].to(args.device), T)
            f = model.project(h)[None]  # (1, T, D')
            cos_all = model.head(f).float()
            y, seg = y[:, :T].to(args.device), seg[:, :T].to(args.device)
            pooled, lab, amb = _pool_syllables(f, y, seg)
            cos_syl = model.head(pooled).float()
        s_amb += amb
        if len(lab):
            cs, ts = (cos_syl, lab) if bg else (cos_syl[:, 1:], lab - 1)
            allowed = sb[ts] if sb is not None else None
            s_loss += cosface_loss(cs, ts, args.cosface_scale, args.cosface_margin, allowed).item() * len(ts)
            s_true.append(ts.cpu())
            s_pred.append(_restricted(cs, allowed).argmax(1).cpu())
        cos, t = _frames(cos_all, y, bg)
        if len(t):
            allowed = sb[t] if sb is not None else None
            loss_sum += cosface_loss(cos, t, args.cosface_scale, args.cosface_margin, allowed).item() * len(t)
            y_true.append(t.cpu())
            y_pred.append(_restricted(cos, allowed).argmax(1).cpu())
            n += len(t)
    model.train()
    out = dict(val_loss=float('nan'), val_frame_acc=float('nan'), val_syl_loss=float('nan'), val_syl_acc=float('nan'),
               val_syl_n=0, val_syl_ambiguous=s_amb)
    if n:
        yt, yp = torch.cat(y_true).numpy(), torch.cat(y_pred).numpy()
        out.update(val_loss=loss_sum / n, val_frame_acc=float((yt == yp).mean()),
                   val_macro_f1=float(f1_score(yt, yp, labels=np.unique(yt), average='macro', zero_division=0)))
        if bg:
            sy = yt > 0
            out.update(val_frame_acc_syllables=float((yt[sy] == yp[sy]).mean()) if sy.any() else float('nan'),
                       val_bg_recall=float((yp[~sy] == 0).mean()) if (~sy).any() else float('nan'))
        if class_birds is not None:
            birds = np.array(class_birds)[yt]
            for b in sorted(set(birds)):
                out[f'val_acc_{b}'] = float((yt[birds == b] == yp[birds == b]).mean())
    if s_true:
        st, sp = torch.cat(s_true).numpy(), torch.cat(s_pred).numpy()
        out.update(val_syl_loss=s_loss / len(st), val_syl_acc=float((st == sp).mean()), val_syl_n=len(st),
                   val_syl_macro_f1=float(f1_score(st, sp, labels=np.unique(st), average='macro', zero_division=0)))
    return out


def export_encoder(model, ck, run_dir, args, step):
    """The fine-tuned encoder as a SongMAE run (config.json + best_SongMAE_state_*.pt) for head_label / embeds."""
    enc_dir = Path(run_dir) / 'encoder'
    enc_dir.mkdir(exist_ok=True)
    ck2 = dict(ck, model_state={k: v.detach().cpu() for k, v in model.encoder.state_dict().items()}, step=step)
    torch.save(ck2, enc_dir / f'best_SongMAE_state_{args.time_stamp}.pt')
    src = json.load(open(Path(args.pretrained_path).parent / 'config.json'))
    src['run_name'] = f'{args.run_name}_encoder'
    src['run_dir'] = str(enc_dir.resolve())
    src['songmae'] = dict(src.get('songmae', {}), checkpoint=f'best_SongMAE_state_{args.time_stamp}.pt', step=step,
                          finetuned_from=str(args.pretrained_path), finetuned_by=str(Path(run_dir).resolve()))
    json.dump(src, open(enc_dir / 'config.json', 'w'), indent=2)


def main():
    seed_everything()
    args = get_task_config()
    assert args.task == 'cosface'
    run_dir = setup_run(args)
    log = get_logger()
    log_environment(args)
    from cosface_manifest import build_labeled_manifest
    info = build_labeled_manifest(args.dataset, run_dir, log=log.info)
    args.custom_df_path, args.num_classes = info['segments'], info['num_classes']
    save_config(args)

    df = pd.read_csv(args.custom_df_path, index_col=[0, 1])
    train_df = _prepare_split_df(df[df.split == 'train'].copy())
    vdf = df[df.split == 'val'].copy()
    if pre_args.val_max_songs and vdf.audio_file.nunique() > pre_args.val_max_songs:
        keep = np.random.RandomState(0).choice(sorted(vdf.audio_file.unique()), pre_args.val_max_songs, replace=False)
        vdf = vdf[vdf.audio_file.isin(keep)]
    val_df = _prepare_split_df(vdf)
    bg_cfg = background_cfg(args)
    train_set = BirdSongDataset(train_df, sample_dur=args.sample_dur, sr=args.sr, hop_length=args.hop_length,
                                crop=True, background=bg_cfg, n_fft=args.n_fft)
    train_loader = DataLoader(train_set, batch_size=args.train_batch_size, shuffle=True, drop_last=True,
                              collate_fn=train_set.collate_fn, num_workers=args.train_num_workers,
                              persistent_workers=args.train_num_workers > 0)
    val_set = BirdSongDataset(val_df, sr=args.sr, hop_length=args.hop_length, test=True, return_segments=True,
                              background=bg_cfg, n_fft=args.n_fft)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, collate_fn=val_set.collate_fn,
                            num_workers=args.val_num_workers)
    aug = channel_augment_from_args(args).to(args.device)

    ck = torch.load(args.pretrained_path, map_location='cpu', weights_only=False)
    model = SongMAECosFace(ck, args.num_classes, args.projector_hidden_dim, args.projector_dim, args.sr,
                           args.hop_length).to(args.device).train()
    wenc = SongMAEWaveEncoder(model.encoder, ck['spec_cfg'], args.sr, args.hop_length)  # shares the trained weights
    model.train()  # SongMAEWaveEncoder() put the shared encoder in eval mode
    log.info(f'[MODEL] SongMAE encoder from {args.pretrained_path} (step {ck.get("step")}); trainable params '
             f'{sum(p.numel() for p in model.parameters() if p.requires_grad):_}; encoder lr {args.lr * args.encoder_lr_scale:.1e}, '
             f'projector/prototypes lr {args.lr:.1e}; classes {args.num_classes - 1} (+ background)')
    optimizer = get_optimizer(model, args)
    scheduler = RiseRunDecay(optimizer, warmup_steps=args.lr_warmup_steps, total_steps=args.optimization_steps,
                             min_lr=args.min_lr)
    log.info(f'[DATA] train songs {len(train_set)}, val songs {len(val_set)}, crop {args.sample_dur}s, '
             f'batch {args.train_batch_size}, {args.optimization_steps} steps')

    class_birds = _class_birds(args, args.num_classes if args.cosface_background else args.num_classes - 1)
    same_bird = _same_bird(class_birds, args.cosface_background).to(args.device) if args.cosface_within_bird else None
    state_name = f'CosFace_state_{args.species}_{args.time_stamp}.pt'
    loader = infinite_batch_iterator(train_loader)
    throughput = Throughput(args.optimization_steps)
    history, win_loss, win_acc, win_grad = [], [], [], []
    best_val = float('inf')
    val_freq = args.val_frequency or args.log_interval
    pbar = tqdm(total=args.optimization_steps, disable=not sys.stdout.isatty())

    def val_row(n):
        row = validate(model, wenc, val_loader, args, class_birds, same_bird)
        row.update(prototype_separation(model, args.cosface_background, same_bird, class_birds))
        return row

    # step 0: the untrained projector/prototypes only, to show where fine-tuning starts is meaningless: skip
    for n in range(1, args.optimization_steps + 1):
        x, y = next(loader)
        x, y = x.to(args.device, non_blocking=True), y.to(args.device, non_blocking=True)
        with torch.no_grad():
            if args.augment:
                x = aug.noise(aug.reverb(x))
        T = y.shape[1]
        with torch.autocast(device_type=args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
            cos = model(x, T)
        cos, t = _frames(cos, y[:, :cos.shape[1]], args.cosface_background)
        if args.cosface_background:
            cos, t = _cap_background(cos, t, args.cosface_bg_max_ratio)
        if len(t) == 0:
            loss, acc = cos.sum() * 0.0, float('nan')
        else:
            allowed = same_bird[t] if same_bird is not None else None
            loss = cosface_loss(cos, t, args.cosface_scale, args.cosface_margin, allowed)
            acc = (_restricted(cos.detach(), allowed).argmax(1) == t).float().mean().item()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm or float('inf')).item()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        pbar.update(1)
        if not math.isfinite(loss.item()):
            raise RuntimeError(f'Non-finite loss at step {n}')
        win_loss.append(loss.item())
        win_grad.append(gn)
        if math.isfinite(acc):
            win_acc.append(acc)
        last = n == args.optimization_steps
        if n % args.log_interval == 0 or last:
            row = dict(step=n, train_loss=float(np.mean(win_loss)),
                       train_frame_acc=float(np.mean(win_acc)) if win_acc else float('nan'),
                       lr=scheduler.get_last_lr()[0], grad_norm=float(np.mean(win_grad)))
            win_loss, win_acc, win_grad = [], [], []
            msg = f"[TRAIN] step {n:>6d}/{args.optimization_steps} | loss {row['train_loss']:.4f} | " \
                  f"frame_acc {row['train_frame_acc']:.3f} | lr {row['lr']:.2e} | grad_norm {row['grad_norm']:.3f}"
            validated = n % val_freq == 0 or last
            if validated:
                row.update(val_row(n))
                msg += f" | val_loss {row['val_loss']:.4f} | val_frame_acc {row['val_frame_acc']:.3f}" \
                       f" | val_f1 {row.get('val_macro_f1', float('nan')):.3f}" \
                       f" | val_syl_loss {row['val_syl_loss']:.4f} | val_syl_acc {row['val_syl_acc']:.3f}" \
                       f" ({row['val_syl_n']} syllables)"
                score = row[args.best_metric]
                if math.isfinite(score) and score < best_val:
                    best_val = score
                    torch.save({'state_dict': model.state_dict(), 'step': n, 'best_metric': args.best_metric,
                                'val_loss': row['val_loss'], 'val_syl_loss': row['val_syl_loss'],
                                'val_frame_acc': row['val_frame_acc'], 'val_syl_acc': row['val_syl_acc'],
                                'args': vars(args)}, run_dir / f'best_{state_name}')
                    export_encoder(model, ck, run_dir, args, n)
                    msg += f' (best {args.best_metric})'
            log.info(f'{msg} | {throughput.update(n)}{gpu_mem()}')
            history.append(row)
            pd.DataFrame(history).to_csv(run_dir / 'history.csv', index=False)
            progress = update_learning_report(run_dir, history, args.optimization_steps,
                                              title=f'CosFace (SongMAE) | {run_dir.name}',
                                              best_metric=args.best_metric, plot=validated)
            if validated:
                log.info(f'[PROGRESS] {format_progress(progress)}')
    pbar.close()
    torch.save({'state_dict': model.state_dict(), 'step': args.optimization_steps, 'args': vars(args)},
               run_dir / f'last_{state_name}')
    log.info(f'[DONE] best {args.best_metric} {best_val:.4f}; fine-tuned encoder: {run_dir / "encoder"}')


if __name__ == '__main__':
    main()
