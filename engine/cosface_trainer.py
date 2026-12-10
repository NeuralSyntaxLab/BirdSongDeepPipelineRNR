"""CosFace metric-learning stage: shapes the encoder's frame embeddings so syllable types are angularly
separated. Usually initialised from an MAE or OSC checkpoint (pretrained_path, encoder weights only) and trained
on the human-verified songs listed in the run's dataset section (see cosface_manifest.py).

Label ids of different birds are unrelated, so by default (cosface_within_bird) a frame's softmax only runs over
its own bird's classes (+ background when cosface_background). Background (on by default) is silence-aware
(cosface_bg_mode quiet, data/silence.py): only unannotated frames with no energy above cosface_bg_min_hz (2 kHz) are
taught as background, the other unannotated frames (possibly unlabelled syllables) are ignored; in training at most
cosface_bg_max_ratio background frames per syllable frame are used. Training is frame-level on sample_dur crops;
validation runs whole val songs through the same windowing as embed.py (data/windowing.py: windows of sample_dur,
0.25 s context per side, per-window min-max) and adds per-syllable metrics; the best checkpoint is chosen by
best_metric (val_syl_loss by default, or val_loss)."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.augmentations import channel_augment_from_args
from data.birdsong_datasets import BirdSongDataset, DataTransforms
from data.factory import _prepare_split_df
from data.windowing import encode_windows, window_frames, DEFAULT_CONTEXT_S
from engine import infinite_batch_iterator
from engine.optim import get_optimizer, RiseRunDecay
from engine.run_logging import get_logger, Throughput, gpu_mem
from engine.learning_curves import update_learning_report, format_progress
from models.builder import load_pretrained_state
from models.cosface import CosFaceNet, cosface_loss


def _frames(cos: torch.Tensor, y: torch.Tensor, background: bool):
    """Flatten (B, T, C) cosines and (B, T) labels to the frames the loss uses, as (N, C') and (N,)."""
    cos, y = cos.float().flatten(0, 1), y.flatten()
    if background:
        keep = y >= 0
        return cos[keep], y[keep]
    keep = y > 0  # background (0), padding and rare labels (-1) are ignored
    return cos[keep][:, 1:], y[keep] - 1


def _cap_background(cos: torch.Tensor, t: torch.Tensor, ratio: float):
    """Random subsample of the background frames (loss id 0) to at most ratio x the syllable frames (ratio <= 0:
    all kept)."""
    if ratio <= 0:
        return cos, t
    is_bg = t == 0
    n_bg, n_keep = int(is_bg.sum()), int(ratio * (~is_bg).sum())
    if n_bg <= n_keep:
        return cos, t
    keep = ~is_bg | (torch.rand(len(t), device=t.device) < n_keep / n_bg)
    return cos[keep], t[keep]


def background_cfg(args):
    """BirdSongDataset's silence-aware background settings, or None (no background, or every unannotated frame)."""
    if not args.cosface_background or args.cosface_bg_mode != 'quiet':
        return None
    return dict(min_hz=args.cosface_bg_min_hz, alpha=args.cosface_bg_alpha, margin_ms=args.cosface_bg_margin_ms)


def _batch_frames(x, y):
    t = min(x.shape[1], y.shape[1])  # 1 frame difference from rounding in the dataset
    return x[:, :t], y[:, :t]


def _class_birds(args, num_loss_classes: int):
    """Bird of each loss class id, from classes.json ("id": "bird:label"), or None if it can't be found."""
    for d in (Path(args.run_dir), Path(args.custom_df_path).parent):
        f = d / 'classes.json'
        if f.exists():
            names = {int(k): v for k, v in json.load(open(f)).items()}
            offset = 0 if args.cosface_background else 1  # without background, loss class t is manifest id t+1
            return [names.get(t + offset, 'background').split(':')[0] for t in range(num_loss_classes)]
    return None


def _same_bird(class_birds, background: bool) -> torch.Tensor:
    """(C, C) bool over loss ids: True where both classes belong to the same bird. With background (loss id 0) its
    column is all True (background is a valid negative for every syllable) and so is its row (a background frame
    competes with all classes)."""
    b = np.array(class_birds)
    m = torch.from_numpy(b[:, None] == b[None, :])
    if background:
        m[:, 0] = True
        m[0, :] = True
    return m


def _restricted(cos: torch.Tensor, allowed) -> torch.Tensor:
    return cos if allowed is None else cos.masked_fill(~allowed, float('-inf'))


@torch.no_grad()
def prototype_separation(model, background: bool, same_bird=None, class_birds=None) -> dict:
    """Angles in degrees between the learned loss prototypes (larger = classes further apart):
      proto_min/mean_angle_deg   over the pairs that compete in the loss (same bird, the background prototype
                                 with all; every pair without within-bird negatives)
      proto_xbird_nn_angle_deg   mean over syllable prototypes of the angle to the nearest prototype of another
                                 bird (background excluded; only with >= 2 birds). Within-bird training does not
                                 push these apart, so this shows whether birds collapse onto each other."""
    w = F.normalize(model.head.prototypes.float(), dim=1)
    if not background:
        w = w[1:]  # loss ids: the unused background prototype is not part of the loss
    if w.shape[0] < 2:
        return {}
    ang = torch.rad2deg(torch.acos((w @ w.T).clamp(-1, 1)))
    pairs = ~torch.eye(len(w), dtype=torch.bool, device=w.device)
    if same_bird is not None:
        pairs &= same_bird.to(w.device)
    out = {}
    if pairs.any():
        out = {'proto_min_angle_deg': ang[pairs].min().item(), 'proto_mean_angle_deg': ang[pairs].mean().item()}
    if class_birds is not None:
        birds = np.array(class_birds)
        syl = np.arange(len(birds)) >= (1 if background else 0)
        if len(set(birds[syl])) >= 2:
            other = torch.from_numpy((birds[:, None] != birds[None, :]) & syl[:, None] & syl[None, :]).to(w.device)
            nn_ang = ang.masked_fill(~other, float('inf')).min(1).values[torch.from_numpy(syl).to(w.device)]
            out['proto_xbird_nn_angle_deg'] = nn_ang.mean().item()
    return out


def _song_spectrograms(transforms, x: torch.Tensor, n_samples: torch.Tensor, n_frames: int, hop: int):
    """Un-normalised dB spectrograms (B, n_frames, F) of a zero-padded batch, each computed on its own waveform
    x[i, :n_samples[i]] as in embed.py (so the STFT edge frames and the top_db clamp do not depend on the other songs
    of the batch), and each song's frame count ceil(n / hop) (= the dataset's label frames; frames past it are 0)."""
    lengths = [math.ceil(k / hop) for k in n_samples.tolist()]
    out = None
    for i, (k, L) in enumerate(zip(n_samples.tolist(), lengths)):
        if L == 0:
            continue
        s = transforms(x[i:i + 1, :k], augment=False, normalize=False)[0, :L]
        if out is None:
            out = s.new_zeros(x.shape[0], n_frames, s.shape[1])
        out[i, :L] = s
    return out, lengths


def _pool_syllables(feats: torch.Tensor, y: torch.Tensor, seg: torch.Tensor):
    """Mean of the L2-normalised frame features of every (song, segment) in the batch, renormalised.
    Returns (pooled (S, D), label (S,), n_ambiguous): segments whose frames carry more than one label are skipped
    and counted; segments with label <= 0 (rare, background) are skipped."""
    valid = seg >= 0
    if not valid.any():
        return feats.new_zeros(0, feats.shape[-1]), y.new_zeros(0), 0
    key = (torch.arange(seg.shape[0], device=seg.device)[:, None] * (int(seg.max()) + 1) + seg)[valid]
    _, inv = torch.unique(key, return_inverse=True)
    n = int(inv.max()) + 1
    f = F.normalize(feats.float()[valid], dim=-1)
    pooled = torch.zeros(n, f.shape[1], device=f.device).index_add_(0, inv, f)
    lab = y[valid].float()  # float32: mps has no int64 scatter_reduce; class ids are small, so this is exact
    lo = torch.full((n,), float('inf'), device=lab.device).scatter_reduce(0, inv, lab, 'amin').long()
    hi = torch.full((n,), float('-inf'), device=lab.device).scatter_reduce(0, inv, lab, 'amax').long()
    ambiguous = lo != hi
    keep = ~ambiguous & (lo > 0)
    return F.normalize(pooled[keep], dim=-1), lo[keep], int(ambiguous.sum())


@torch.no_grad()
def cosface_validate(model, loader, transforms, args, class_birds=None, same_bird=None) -> dict:
    """Validation on whole val songs, encoded like embed.py (data/windowing.py: windows of sample_dur, 0.25 s
    context per side, per-window min-max). With same_bird (within-bird negatives) predictions and losses are
    restricted to the frame's own bird (+ background), as in training.
    Frame-level:
      val_loss, val_frame_acc   CosFace loss (within-bird softmax) and nearest-prototype accuracy (within-bird argmax)
      val_loss_global, val_frame_acc_global   the same over all classes (comparable with runs before within-bird)
      val_macro_f1              macro-F1 over syllable types present in val (rare types count as much as common)
      val_target_cos            mean cosine of a frame to its own prototype
      val_impostor_cos          mean cosine to the closest wrong prototype of the same bird (all classes without
                                within-bird negatives)
      val_cos_margin            target - impostor (> 0 means the frame is on the right side; grows with learning)
      val_acc_<bird>            frame accuracy per bird (if classes.json is available)
      with background: val_frame_acc_syllables (syllable frames only, comparable with runs without background),
      val_bg_recall (background frames predicted background), val_syl_as_bg (syllable frames predicted background)
    Per syllable (each annotated segment counts once; its embedding = mean of the L2-normalised frame features,
    renormalised):
      val_syl_loss, val_syl_acc, val_syl_macro_f1   CosFace loss (within-bird), within-bird accuracy, macro-F1
      val_syl_n, val_syl_ambiguous                  syllables scored / skipped because their frames had >1 label"""
    model.eval()
    core, ctx = window_frames(args.sample_dur, args.sr, args.hop_length, DEFAULT_CONTEXT_S)
    bg = args.cosface_background
    sb = same_bird.to(args.device) if same_bird is not None else None
    loss_sum, gloss_sum, n = 0.0, 0.0, 0
    target_sum, impostor_sum, n_imp = 0.0, 0.0, 0
    y_true, y_pred, y_pred_g = [], [], []
    s_loss, s_true, s_pred, s_amb = 0.0, [], [], 0
    for x, y, seg, n_samples in loader:
        x, y, seg = x.to(args.device), y.to(args.device), seg.to(args.device)
        x, lengths = _song_spectrograms(transforms, x, n_samples, y.shape[1], args.hop_length)
        if not any(lengths):  # only empty songs: nothing to score (x is None, encode_windows would give D = 0)
            continue
        with torch.autocast(device_type=args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
            feats = encode_windows(model.features, x, core, ctx, lengths=lengths)
            cos_all = model.head(feats).float()
            pooled, lab, amb = _pool_syllables(feats, y, seg)
            cos_syl = model.head(pooled).float()
        s_amb += amb
        if len(lab):
            cs, ts = (cos_syl, lab) if bg else (cos_syl[:, 1:], lab - 1)
            allowed = sb[ts] if sb is not None else None
            s_loss += cosface_loss(cs, ts, args.cosface_scale, args.cosface_margin, allowed).item() * len(ts)
            s_true.append(ts.cpu())
            s_pred.append(_restricted(cs, allowed).argmax(1).cpu())
        cos, t = _frames(cos_all, y, bg)
        if len(t) == 0:
            continue
        allowed = sb[t] if sb is not None else None
        loss_sum += cosface_loss(cos, t, args.cosface_scale, args.cosface_margin, allowed).item() * len(t)
        gloss_sum += cosface_loss(cos, t, args.cosface_scale, args.cosface_margin).item() * len(t)
        target = cos.gather(1, t[:, None]).squeeze(1)
        impostor = _restricted(cos, allowed).scatter(1, t[:, None], float('-inf')).max(1).values
        has_imp = torch.isfinite(impostor)  # a single-class bird without background has no impostor
        target_sum += target.sum().item()
        impostor_sum += impostor[has_imp].sum().item()
        n_imp += int(has_imp.sum())
        y_true.append(t.cpu())
        y_pred.append(_restricted(cos, allowed).argmax(1).cpu())
        y_pred_g.append(cos.argmax(1).cpu())
        n += len(t)
    model.train()
    from sklearn.metrics import f1_score
    out = {'val_loss': float('nan'), 'val_frame_acc': float('nan')}
    if n:
        y_true, y_pred, y_pred_g = torch.cat(y_true).numpy(), torch.cat(y_pred).numpy(), torch.cat(y_pred_g).numpy()
        out = {'val_loss': loss_sum / n,
               'val_frame_acc': float((y_true == y_pred).mean()),
               'val_loss_global': gloss_sum / n,
               'val_frame_acc_global': float((y_true == y_pred_g).mean()),
               'val_macro_f1': float(f1_score(y_true, y_pred, labels=np.unique(y_true), average='macro',
                                              zero_division=0)),
               'val_target_cos': target_sum / n,
               'val_impostor_cos': impostor_sum / max(n_imp, 1)}
        out['val_cos_margin'] = out['val_target_cos'] - out['val_impostor_cos']
        if bg:
            sy = y_true > 0
            out.update(val_frame_acc_syllables=float((y_true[sy] == y_pred[sy]).mean()) if sy.any() else float('nan'),
                       val_bg_recall=float((y_pred[~sy] == 0).mean()) if (~sy).any() else float('nan'),
                       val_syl_as_bg=float((y_pred[sy] == 0).mean()) if sy.any() else float('nan'))
        if class_birds is not None:
            birds = np.array(class_birds)[y_true]
            for b in sorted(set(birds)):
                m = birds == b
                out[f'val_acc_{b}'] = float((y_true[m] == y_pred[m]).mean())
    out.update(val_syl_loss=float('nan'), val_syl_acc=float('nan'), val_syl_n=0, val_syl_ambiguous=s_amb)
    if s_true:
        s_true, s_pred = torch.cat(s_true).numpy(), torch.cat(s_pred).numpy()
        out.update(val_syl_loss=s_loss / len(s_true), val_syl_acc=float((s_true == s_pred).mean()),
                   val_syl_macro_f1=float(f1_score(s_true, s_pred, labels=np.unique(s_true), average='macro',
                                                   zero_division=0)),
                   val_syl_n=len(s_true))
    return out


def run_cosface(args: argparse.Namespace) -> None:
    log = get_logger()
    run_dir = Path(args.run_dir)
    state_name = f'CosFace_state_{args.species}_{args.time_stamp}.pt'

    df = pd.read_csv(args.custom_df_path, index_col=[0, 1])
    train_df = _prepare_split_df(df[df.split == 'train'].copy())
    val_df = _prepare_split_df(df[df.split == 'val'].copy())
    bg_cfg = background_cfg(args)
    train_set = BirdSongDataset(train_df, sample_dur=args.sample_dur, sr=args.sr, hop_length=args.hop_length,
                                crop=True, background=bg_cfg, n_fft=args.n_fft)
    train_loader = DataLoader(train_set, batch_size=args.train_batch_size, shuffle=True, drop_last=True,
                              collate_fn=train_set.collate_fn, num_workers=args.train_num_workers,
                              persistent_workers=args.train_num_workers > 0)
    val_loader = None
    if not val_df.empty:
        val_set = BirdSongDataset(val_df, sr=args.sr, hop_length=args.hop_length, test=True, return_segments=True,
                                  background=bg_cfg, n_fft=args.n_fft)
        val_loader = DataLoader(val_set, batch_size=args.val_batch_size, shuffle=False,
                                collate_fn=val_set.collate_fn, num_workers=args.val_num_workers)
    transforms = DataTransforms(
        sr=args.sr, n_fft=args.n_fft, hop_length=args.hop_length, use_random_gain=args.use_random_gain,
        use_bernoulli_noise=args.use_bernoulli_noise, bernoulli_noise_chance=args.bernoulli_noise_chance,
        use_tf_mask=args.use_tf_mask, freq_mask_param=args.freq_mask_param, time_mask_param=args.time_mask_param,
        tf_mask_repeats=args.tf_mask_repeats, channel_aug=channel_augment_from_args(args)).to(args.device)

    model = CosFaceNet(num_classes=args.num_classes, input_dim=args.input_dim, hidden_dim=args.hidden_dim,
                       num_layers=args.num_layers, encoder_dropout=args.encoder_dropout,
                       projector_hidden_dim=args.projector_hidden_dim, projector_dim=args.projector_dim)
    if args.pretrained_path:
        before = {k: v.clone() for k, v in model.encoder.state_dict().items()}
        load_pretrained_state(model, args.pretrained_path)  # shared loader: only prints [ERROR] on failure
        changed = sum(not torch.equal(v, before[k]) for k, v in model.encoder.state_dict().items())
        if changed == 0:
            raise RuntimeError(f'pretrained_path {args.pretrained_path}: no encoder weights were loaded (missing or '
                               f'unreadable file, or no encoder.* keys of matching shape)')
        log.info(f'[MODEL] encoder initialised from {args.pretrained_path} ({changed}/{len(before)} encoder tensors '
                 f'loaded)')
        if changed < len(before):
            log.warning(f'[MODEL] {len(before) - changed} encoder tensors unchanged by the checkpoint (not in it, '
                        f'shape mismatch or equal to the init)')
    else:
        log.info('[MODEL] no pretrained_path: encoder starts from random weights')
    model.to(args.device).train()
    optimizer = get_optimizer(model, args)
    scheduler = RiseRunDecay(optimizer, warmup_steps=args.lr_warmup_steps, total_steps=args.optimization_steps,
                             min_lr=args.min_lr)

    log.info(f'[MODEL] #parameters: {sum(p.numel() for p in model.parameters()):_}, '
             f'classes: {args.num_classes - 1} syllables'
             + ((f' + silence-aware background (no energy above {args.cosface_bg_min_hz:g} Hz, alpha '
                 f'{args.cosface_bg_alpha:g}, margin {args.cosface_bg_margin_ms:g} ms; at most '
                 f'{args.cosface_bg_max_ratio:g} per syllable frame in training)' if bg_cfg else
                 ' + background (every unannotated frame)') if args.cosface_background else '')
             + f', scale={args.cosface_scale}, margin={args.cosface_margin}, '
             + (f'projector {args.hidden_dim}->{args.projector_hidden_dim}->{args.projector_dim} (full lr; encoder '
                f'lr x {args.encoder_lr_scale})' if args.projector_hidden_dim else 'no projector (loss on the encoder)'))
    log.info(f'[DATA] train songs: {len(train_set)}, val songs: {len(val_loader.dataset) if val_loader else 0}')

    val_freq = args.val_frequency or args.log_interval
    save_freq = args.save_interval or args.optimization_steps
    accum = args.grad_accumulation_steps
    loader = infinite_batch_iterator(train_loader)
    pbar = tqdm(total=args.optimization_steps, desc='CosFace', colour='#87ceeb', disable=not sys.stdout.isatty())
    throughput = Throughput(args.optimization_steps)
    history, win_loss, win_acc, win_grad = [], [], [], []
    class_birds = _class_birds(args, args.num_classes if args.cosface_background else args.num_classes - 1)
    same_bird = None
    if args.cosface_within_bird:
        if class_birds is None:
            raise FileNotFoundError('cosface_within_bird needs classes.json (run dir or next to the manifest); '
                                    'set cosface_within_bird false to train without it')
        same_bird = _same_bird(class_birds, args.cosface_background)
        counts = pd.Series(class_birds[1:] if args.cosface_background else class_birds).value_counts()
        log.info(f'[MODEL] within-bird negatives: {len(counts)} birds, classes per bird: {counts.to_dict()}')
        for b in counts.index[counts == 1]:
            if not args.cosface_background:
                log.warning(f'[MODEL] bird {b} has a single loss class and no background: its frames get zero loss')
        same_bird = same_bird.to(args.device)
    if val_loader is not None:
        core, ctx = window_frames(args.sample_dur, args.sr, args.hop_length, DEFAULT_CONTEXT_S)
        log.info(f'[VAL] whole songs in windows of {core + 2 * ctx} frames ({args.sample_dur}s): core {core}, '
                 f'context {ctx} per side, per-window min-max; best checkpoint by {args.best_metric}')
    best_val = float('inf')
    step_loss, step_acc = 0.0, 0.0

    for it in range(args.optimization_steps * accum):
        x, y = next(loader)
        x, y = x.to(args.device, non_blocking=True), y.to(args.device, non_blocking=True)
        with torch.no_grad():
            x, y = _batch_frames(transforms(x, augment=args.augment), y)
        with torch.autocast(device_type=args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
            cos = model(x)
        cos, t = _frames(cos, y, args.cosface_background)
        if args.cosface_background:
            cos, t = _cap_background(cos, t, args.cosface_bg_max_ratio)
        if len(t) == 0:  # crop without any labelled frame: still step the schedule
            loss = cos.sum() * 0.0
            acc = float('nan')
        else:
            allowed = same_bird[t] if same_bird is not None else None
            loss = cosface_loss(cos, t, args.cosface_scale, args.cosface_margin, allowed)
            acc = (_restricted(cos.detach(), allowed).argmax(1) == t).float().mean().item()
        (loss / accum).backward()
        step_loss += loss.item() / accum
        step_acc += acc / accum

        if (it + 1) % accum:
            continue
        # total gradient norm before clipping (max_norm=inf only measures it)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), args.grad_clip_norm if args.grad_clip_norm is not None else float('inf')).item()
        if math.isfinite(grad_norm):
            win_grad.append(grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        n = (it + 1) // accum
        pbar.update(1)
        if not math.isfinite(step_loss):
            raise RuntimeError(f'Non-finite loss at step {n}: {step_loss}')
        win_loss.append(step_loss)
        if math.isfinite(step_acc):
            win_acc.append(step_acc)
        step_loss, step_acc = 0.0, 0.0
        last = n == args.optimization_steps

        if n % args.log_interval == 0 or last:
            row = dict(step=n, train_loss=sum(win_loss) / len(win_loss),
                       train_frame_acc=sum(win_acc) / len(win_acc) if win_acc else float('nan'),
                       lr=scheduler.get_last_lr()[0], val_loss=None, val_frame_acc=None,
                       grad_norm=sum(win_grad) / len(win_grad) if win_grad else None)
            win_loss, win_acc, win_grad = [], [], []
            msg = f"[TRAIN] step {n:>6d}/{args.optimization_steps} | loss {row['train_loss']:.4f} | " \
                  f"frame_acc {row['train_frame_acc']:.3f} | lr {row['lr']:.2e} | " \
                  f"grad_norm {row['grad_norm'] or float('nan'):.3f}"
            validated = False
            if val_loader is not None and (n % val_freq == 0 or last):
                row.update(cosface_validate(model, val_loader, transforms, args, class_birds, same_bird))
                row.update(prototype_separation(model, args.cosface_background, same_bird, class_birds))
                validated = True
                msg += f" | val_loss {row['val_loss']:.4f} | val_frame_acc {row['val_frame_acc']:.3f}"
                if 'val_macro_f1' in row:
                    msg += f" (global {row['val_frame_acc_global']:.3f}) | val_f1 {row['val_macro_f1']:.3f}" \
                           f" | cos_margin {row['val_cos_margin']:.3f}" \
                           f" | proto_min_angle {row.get('proto_min_angle_deg', float('nan')):.1f}deg"
                msg += f" | val_syl_loss {row['val_syl_loss']:.4f} | val_syl_acc {row['val_syl_acc']:.3f}" \
                       f" ({row['val_syl_n']} syllables)"
                if row['val_syl_ambiguous']:
                    log.warning(f"[VAL] {row['val_syl_ambiguous']} segments skipped: their frames carry >1 label")
                score = row[args.best_metric]
                if not math.isfinite(score):
                    log.warning(f'[VAL] {args.best_metric} is not finite ({score}): no best-checkpoint update')
                elif score < best_val:
                    best_val = score
                    torch.save({'state_dict': model.state_dict(), 'step': n, 'best_metric': args.best_metric,
                                'val_loss': row['val_loss'], 'val_syl_loss': row['val_syl_loss'],
                                'val_frame_acc': row['val_frame_acc'], 'val_syl_acc': row['val_syl_acc'],
                                'args': vars(args)}, run_dir / f'best_{state_name}')
                    msg += f' (best {args.best_metric})'
            log.info(f'{msg} | {throughput.update(n)}{gpu_mem()}')
            history.append(row)
            pd.DataFrame(history).to_csv(run_dir / 'history.csv', index=False)
            # curves are redrawn at every validation (or every log row without a val set) and at the end
            progress = update_learning_report(run_dir, history, args.optimization_steps,
                                              title=f'CosFace | {run_dir.name}', best_metric=args.best_metric,
                                              plot=validated or val_loader is None or last)
            if validated or last:
                log.info(f'[PROGRESS] {format_progress(progress)}')

        if n % save_freq == 0 or last:
            path = run_dir / f'step({n})_{state_name}'
            torch.save({'state_dict': model.state_dict(), 'step': n, 'history': history, 'args': vars(args)}, path)
            log.info(f'[CKPT] saved {path}')

    pbar.close()
    update_learning_report(run_dir, history, args.optimization_steps, title=f'CosFace | {run_dir.name}',
                           best_metric=args.best_metric)
    log.info(f"[DONE] history: {run_dir / 'history.csv'} | curves: {run_dir / 'learning_curves.png'} | "
             f"progress: {run_dir / 'progress.json'}")
