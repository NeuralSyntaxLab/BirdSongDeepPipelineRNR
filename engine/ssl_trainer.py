__author__ = "Houtan Ghaffari"
__email__ = "houtan.ghaffari@gmail.com"
__version__ = "1.0.0"

import contextlib
import math
import random
import sys
from pathlib import Path
import pandas as pd
import torch
import torch.nn.functional as F
from typing import Optional, Any
import argparse
from tqdm import tqdm

from data.factory import get_dataloaders, get_ssl_val_loader
from models.builder import get_model
from engine.optim import get_optimizer, RiseRunDecay, EMA_Scheduler, ema_update
from models.ssl import ClusterLoss
from engine import infinite_batch_iterator
from engine.run_logging import get_logger, Throughput, gpu_mem
from engine.learning_curves import update_learning_report, format_progress


@contextlib.contextmanager
def fixed_rng(seed: int):
    """Seed python + torch RNGs for a block and restore them afterwards (deterministic validation)."""
    py_state, torch_state = random.getstate(), torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        yield
    finally:
        random.setstate(py_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


# *********************
# Masked Auto-Encoder
# *********************

def patch_normalize(y: torch.Tensor, patch_frames: int, patch_bins: int, eps: float = 1e-6) -> torch.Tensor:
    """Normalise y (B, T, F) to zero mean / unit variance within each patch of the patch_frames x patch_bins grid
    (ragged last patches use their valid cells only). Note: near-silent patches get inflated noise."""
    b, t, f = y.shape
    nt, nf = math.ceil(t / patch_frames), math.ceil(f / patch_bins)
    pad = (0, nf * patch_bins - f, 0, nt * patch_frames - t)
    shape = (b, nt, patch_frames, nf, patch_bins)
    v = F.pad(torch.ones_like(y), pad).view(shape)
    yp = F.pad(y, pad).view(shape)
    cnt = v.sum((2, 4), keepdim=True)
    mean = (yp * v).sum((2, 4), keepdim=True) / cnt
    var = ((yp - mean).pow(2) * v).sum((2, 4), keepdim=True) / cnt
    return ((yp - mean) / (var + eps).sqrt()).view(b, nt * patch_frames, nf * patch_bins)[:, :t, :f]


def mae_loss(outputs: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, args) -> torch.Tensor:
    """Reconstruction MSE. mae_loss_on='masked': mean over masked cells (Bird-MAE (loss*mask).sum()/mask.sum())
    + mae_visible_loss_weight * mean over visible cells; with weight 0 the visible cells are no longer denoised.
    'all': mean over all cells (old). mae_norm_target: per-patch normalised targets."""
    if args.mae_norm_target:
        targets = patch_normalize(targets, args.mae_patch_frames, args.mae_patch_freq_bins)
    err = (targets - outputs.float()).pow(2.)
    if args.mae_loss_on == 'all':
        return err.mean()
    m = mask.float()
    loss = (err * m).sum() / m.sum().clamp_min(1)
    if args.mae_visible_loss_weight:
        loss = loss + args.mae_visible_loss_weight * (err * (1 - m)).sum() / (1 - m).sum().clamp_min(1)
    return loss


def mae_train_step(model: torch.nn.Module,
                   inputs: torch.Tensor,
                   targets: torch.Tensor,
                   mask: torch.Tensor,
                   optimizer: torch.optim.Optimizer,
                   args: argparse.Namespace,
                   scheduler: Any = None,
                   device: str = 'cuda',
                   clip_norm: Optional[float] = None,
                   accumulation_steps: int = 1,
                   is_accumulating: bool = False):
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == 'cuda'):
        outputs = model(inputs, mask)

    loss = mae_loss(outputs, targets, mask, args)
    normalized_loss = loss / accumulation_steps
    normalized_loss.backward()

    grad_norm = None
    if not is_accumulating:
        # total gradient norm before clipping (max_norm=inf only measures it)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                   clip_norm if clip_norm is not None else float('inf')).item()
        optimizer.step()
        if scheduler: scheduler.step()
        optimizer.zero_grad(set_to_none=True)

    return loss.item(), grad_norm


@torch.no_grad()
def mae_validate(model: torch.nn.Module, val_loader, data_transforms, args, seed: int = 1234) -> float:
    """Reconstruction loss (same definition as training) on held-out files with fixed masking/augmentation, so
    values are comparable across steps."""
    device = args.device
    with fixed_rng(seed):
        model.eval()
        total, n = 0.0, 0
        for x in val_loader:
            x, y, mask = data_transforms(x.to(device, non_blocking=True))
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                out = model(x, mask)
            total += mae_loss(out, y, mask, args).item() * x.shape[0]
            n += x.shape[0]
        model.train()
    return total / max(n, 1)


def run_ssl_mae(args: argparse.Namespace) -> None:
    """
    Sets up and executes the Masked Auto-Encoder Self-Supervised pretraining pipeline.
    Outputs (train.log, history.csv, checkpoints) go to args.run_dir (see engine/run_logging.py).
    """
    log = get_logger()
    run_dir = Path(args.run_dir)
    history_save_path = run_dir / 'history.csv'
    state_save_path = f'MAE_state_{args.species}_{args.time_stamp}.pt'

    train_loader, data_transforms = get_dataloaders(args)
    val_loader = get_ssl_val_loader(args)
    infinite_loader = infinite_batch_iterator(train_loader)
    model = get_model(args)
    optimizer = get_optimizer(model, args)
    scheduler = RiseRunDecay(optimizer, warmup_steps=args.lr_warmup_steps, total_steps=args.optimization_steps,
                             min_lr=args.min_lr)

    save_freq = args.save_interval if args.save_interval else args.optimization_steps
    val_freq = args.val_frequency if args.val_frequency else args.log_interval
    total_forward_passes = args.optimization_steps * args.grad_accumulation_steps

    log.info(f'[MODEL] #parameters: {sum([p.numel() for p in model.parameters()]):_}')
    log.info(f'[DATA] train files: {len(train_loader.dataset)}, batches/epoch: {len(train_loader)}, '
             f'val files: {len(val_loader.dataset) if val_loader else 0}')
    log.info(f'[TRAIN] steps={args.optimization_steps}, batch={args.train_batch_size}, '
             f'crop={args.sample_dur}s, lr={args.lr}, warmup={args.lr_warmup_steps}')
    mask_desc = (f'patch {args.mae_patch_frames} frames x {args.mae_patch_freq_bins} bins, ratio {args.mae_mask_ratio}'
                 if args.mae_mask_mode == 'patch' else
                 f'time_span {args.mae_span_min_frames}-{args.mae_span_max_frames} frames')
    log.info(f'[MAE] mask {mask_desc}, value={args.mae_mask_value}, loss_on={args.mae_loss_on}, '
             f'visible_weight={args.mae_visible_loss_weight}, norm_target={args.mae_norm_target}')

    pbar = tqdm(total=args.optimization_steps, desc="MAE Pretraining", colour='#87ceeb',
                disable=not sys.stdout.isatty())
    throughput = Throughput(args.optimization_steps)
    history = []
    window_losses, window_grad, window_mask = [], [], []
    best_val = float('inf')
    loss = 0
    for step in range(total_forward_passes):
        x = next(infinite_loader)
        x = x.to(args.device, non_blocking=True)
        with torch.no_grad():
            x, y, mask = data_transforms(x)
        window_mask.append(mask.float().mean().item())

        is_accumulating = (step + 1) % args.grad_accumulation_steps != 0

        step_loss, grad_norm = mae_train_step(
            model=model, inputs=x, targets=y, mask=mask, optimizer=optimizer, args=args, scheduler=scheduler,
            device=args.device, clip_norm=args.grad_clip_norm, accumulation_steps=args.grad_accumulation_steps,
            is_accumulating=is_accumulating
        )

        loss += step_loss

        if not is_accumulating:
            pbar.update(1)
            n = (step + 1) // args.grad_accumulation_steps  # pbar.n stays 0 when tqdm is disabled (non-tty)
            loss = loss / args.grad_accumulation_steps
            if not math.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {n}: {loss}")
            window_losses.append(loss)
            if grad_norm is not None and math.isfinite(grad_norm):
                window_grad.append(grad_norm)
            pbar.set_description(f"loss={loss:3.6f} | LR: {scheduler.get_last_lr()[0]:.2e}")
            loss = 0

            last_step = n == args.optimization_steps
            if n % args.log_interval == 0 or last_step:
                row = {'step': n, 'train_loss': sum(window_losses) / len(window_losses),
                       'lr': scheduler.get_last_lr()[0], 'val_loss': None,
                       'grad_norm': sum(window_grad) / len(window_grad) if window_grad else None,
                       'mask_frac': sum(window_mask) / len(window_mask)}  # realised fraction of masked cells
                window_losses, window_grad, window_mask = [], [], []
                msg = f"[TRAIN] step {n:>6d}/{args.optimization_steps} | loss {row['train_loss']:.6f} | " \
                      f"lr {row['lr']:.2e} | grad_norm {row['grad_norm'] or float('nan'):.3f} | " \
                      f"mask_frac {row['mask_frac']:.3f}"
                validated = False
                if val_loader is not None and (n % val_freq == 0 or last_step):
                    row['val_loss'] = mae_validate(model, val_loader, data_transforms, args)
                    validated = True
                    msg += f" | val_loss {row['val_loss']:.6f}"
                    if row['val_loss'] < best_val:
                        best_val = row['val_loss']
                        torch.save({'state_dict': model.state_dict(), 'step': n, 'val_loss': best_val,
                                    'args': vars(args)}, run_dir / f'best_{state_save_path}')
                        msg += " (best)"
                log.info(f"{msg} | {throughput.update(n)}{gpu_mem()}")
                history.append(row)
                pd.DataFrame(history).to_csv(history_save_path, index=False)
                # curves are redrawn at every validation (or every log row without a val set) and at the end
                progress = update_learning_report(run_dir, history, args.optimization_steps,
                                                  title=f'MAE | {run_dir.name}',
                                                  plot=validated or val_loader is None or last_step)
                if validated or last_step:
                    log.info(f"[PROGRESS] {format_progress(progress)}")

            if n % save_freq == 0 or last_step:
                current_save_path = run_dir / f'step({n})_{state_save_path}'
                torch.save({'state_dict': model.state_dict(), 'history': history, 'args': vars(args)},
                           current_save_path)
                log.info(f"[CKPT] SSL Model saved at: {current_save_path}")

    pbar.close()
    pd.DataFrame(history).to_csv(history_save_path, index=False)
    update_learning_report(run_dir, history, args.optimization_steps, title=f'MAE | {run_dir.name}')
    log.info(f"[DONE] history: {history_save_path} | curves: {run_dir / 'learning_curves.png'} | "
             f"progress: {run_dir / 'progress.json'}")


# ***************************
# Online Syllable Clustering
# ***************************

def osc_train_step(student: torch.nn.Module,
                   teacher: torch.nn.Module,
                   optimizer: torch.optim.Optimizer,
                   concatenated_views: torch.Tensor,
                   scheduler: Any,
                   cluster_loss: torch.nn.Module,
                   ema_scheduler: Any,
                   device='cuda',
                   clip_norm: Optional[float] = None,
                   accumulation_steps: int = 1,
                   is_accumulating: bool = False):
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == 'cuda'):
        student_logits = student(concatenated_views)  # B, T, D -> B*T, C
        with torch.no_grad():
            teacher_logits = teacher(concatenated_views)
            t1, t2 = teacher_logits.chunk(2)
            teacher_logits = torch.cat([t2, t1], dim=0)  # cross-view

    loss, xe_loss, gini_loss = cluster_loss(student_logits.float(), teacher_logits.float())

    normalized_loss = loss / accumulation_steps
    normalized_loss.backward()

    grad_norm, decay = None, None
    if not is_accumulating:
        # total gradient norm before clipping (max_norm=inf only measures it)
        grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(),
                                                   clip_norm if clip_norm is not None else float('inf')).item()
        optimizer.step()
        if scheduler: scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        decay = ema_scheduler.step()
        ema_update(teacher, student, decay=decay)

    return loss.item(), xe_loss.item(), -gini_loss.item(), grad_norm, decay


@torch.no_grad()
def osc_validate(student, teacher, val_loader, data_transforms, cluster_loss, args, seed: int = 1234) -> dict:
    """Monitoring on the held-out files (fixed order, crops and augmentation seeds): the cluster loss as in
    training, and cluster usage of the teacher's frame assignments (argmax over clusters):
      val_clusters_used    number of clusters that get at least one frame (of num_clusters)
      val_assign_entropy   entropy (nats) of the assignment histogram; max ln(num_clusters), collapse -> 0"""
    device = args.device
    counts = torch.zeros(args.num_clusters, device=device)
    loss_sum, xe_sum, n = 0.0, 0.0, 0
    with fixed_rng(seed):
        student.eval()
        for x in val_loader:
            x = x.to(device, non_blocking=True)
            views = torch.cat([data_transforms(x), data_transforms(x)], dim=0)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                s_logits = student(views)
                t_logits = teacher(views)
            t1, t2 = t_logits.chunk(2)
            loss, xe, _ = cluster_loss(s_logits.float(), torch.cat([t2, t1], dim=0).float())
            loss_sum += loss.item() * x.shape[0]
            xe_sum += xe.item() * x.shape[0]
            n += x.shape[0]
            counts += torch.bincount(t_logits.float().argmax(1), minlength=args.num_clusters)
        student.train()
    p = counts[counts > 0] / counts.sum()
    return {'val_loss': loss_sum / max(n, 1), 'val_xe_loss': xe_sum / max(n, 1),
            'val_clusters_used': int((counts > 0).sum().item()), 'val_assign_entropy': float(-(p * p.log()).sum())}


def run_ssl_osc(args: argparse.Namespace) -> None:
    """
    Online Syllable Clustering pretraining: a student and an EMA teacher (DINO-style) assign the frames of two
    independently augmented views to num_clusters prototypes (cross-view, Sinkhorn-balanced teacher targets).
    Outputs go to args.run_dir like run_ssl_mae (train.log, history.csv, learning curves, checkpoints).
    Checkpoints store the EMA teacher as `state_dict` (DINO convention: the teacher is the model used downstream,
    by embed.py and CosFace pretrained_path, which take its encoder) and the student as `student_state_dict`.
    Validation (cluster loss, cluster usage) is for monitoring only: OSC has no reliable model-selection
    criterion, so best_OSC_state_*.pt is simply the final teacher.
    """
    log = get_logger()
    run_dir = Path(args.run_dir)
    history_save_path = run_dir / 'history.csv'
    state_save_path = f'OSC_state_{args.species}_{args.time_stamp}.pt'

    train_loader, data_transforms = get_dataloaders(args)
    val_loader = get_ssl_val_loader(args)
    infinite_train_loader = infinite_batch_iterator(train_loader)
    student, teacher = get_model(args)
    cluster_loss = ClusterLoss()
    if args.ema_warmup_steps > args.optimization_steps:
        log.warning(f'[OSC] ema_warmup_steps ({args.ema_warmup_steps}) > optimization_steps '
                    f'({args.optimization_steps}): the EMA decay never reaches ema_decay_end')
    ema_scheduler = EMA_Scheduler(decay_start=args.ema_decay_start, decay_end=args.ema_decay_end,
                                  ema_warmup_steps=args.ema_warmup_steps)
    optimizer = get_optimizer(student, args)
    scheduler = RiseRunDecay(optimizer, warmup_steps=args.lr_warmup_steps, total_steps=args.optimization_steps,
                             min_lr=args.min_lr)

    save_freq = args.save_interval if args.save_interval else args.optimization_steps
    val_freq = args.val_frequency if args.val_frequency else args.log_interval
    total_forward_passes = args.optimization_steps * args.grad_accumulation_steps

    log.info(f'[MODEL] #parameters (student): {sum([p.numel() for p in student.parameters()]):_}, '
             f'clusters: {args.num_clusters}')
    log.info(f'[DATA] train files: {len(train_loader.dataset)}, batches/epoch: {len(train_loader)}, '
             f'val files: {len(val_loader.dataset) if val_loader else 0}')
    log.info(f'[TRAIN] steps={args.optimization_steps}, batch={args.train_batch_size} x 2 views, '
             f'crop={args.sample_dur}s, lr={args.lr}, warmup={args.lr_warmup_steps}, EMA decay '
             f'{args.ema_decay_start} -> {args.ema_decay_end} over {args.ema_warmup_steps} steps')
    log.info('[OSC] validation is for monitoring only; best_OSC_state_*.pt will be the final teacher')

    pbar = tqdm(total=args.optimization_steps, desc="OSC Pretraining", colour='#87ceeb',
                disable=not sys.stdout.isatty())
    throughput = Throughput(args.optimization_steps)
    history = []
    win = {'train_loss': [], 'xe_loss': [], 'gini_impurity': [], 'grad_norm': []}
    loss, xe_loss, gini_impurity = 0, 0, 0
    decay = None

    for step in range(total_forward_passes):

        x = next(infinite_train_loader)
        x = x.to(args.device, non_blocking=True)
        with torch.no_grad():
            x = torch.cat([data_transforms(x), data_transforms(x)], dim=0)  # 2 views concatenated

        is_accumulating = (step + 1) % args.grad_accumulation_steps != 0

        step_loss, step_xe_loss, step_gini, grad_norm, step_decay = osc_train_step(
            student=student, teacher=teacher, optimizer=optimizer, concatenated_views=x, scheduler=scheduler,
            cluster_loss=cluster_loss, ema_scheduler=ema_scheduler, device=args.device, clip_norm=args.grad_clip_norm,
            accumulation_steps=args.grad_accumulation_steps, is_accumulating=is_accumulating
        )

        loss += step_loss
        xe_loss += step_xe_loss
        gini_impurity += step_gini

        if is_accumulating:
            continue
        pbar.update(1)
        n = (step + 1) // args.grad_accumulation_steps  # pbar.n stays 0 when tqdm is disabled (non-tty)
        loss, xe_loss = loss / args.grad_accumulation_steps, xe_loss / args.grad_accumulation_steps
        gini_impurity = gini_impurity / args.grad_accumulation_steps
        if not math.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {n}: {loss}")
        win['train_loss'].append(loss)
        win['xe_loss'].append(xe_loss)
        win['gini_impurity'].append(gini_impurity)
        if grad_norm is not None and math.isfinite(grad_norm):
            win['grad_norm'].append(grad_norm)
        decay = step_decay
        pbar.set_description(f"loss={loss:3.4f} | xe_loss={xe_loss:3.4f} | gini_impurity={gini_impurity:3.6f} | "
                             f"LR: {scheduler.get_last_lr()[0]:.2e}")
        loss, xe_loss, gini_impurity = 0, 0, 0

        last_step = n == args.optimization_steps
        if n % args.log_interval == 0 or last_step:
            row = {'step': n, **{k: (sum(v) / len(v) if v else None) for k, v in win.items()},
                   'lr': scheduler.get_last_lr()[0], 'ema_decay': decay, 'val_loss': None}
            win = {k: [] for k in win}
            msg = f"[TRAIN] step {n:>6d}/{args.optimization_steps} | loss {row['train_loss']:.4f} | " \
                  f"xe {row['xe_loss']:.4f} | gini {row['gini_impurity']:.4f} | lr {row['lr']:.2e} | " \
                  f"ema {decay:.5f} | grad_norm {row['grad_norm'] or float('nan'):.3f}"
            validated = False
            if val_loader is not None and (n % val_freq == 0 or last_step):
                row.update(osc_validate(student, teacher, val_loader, data_transforms, cluster_loss, args))
                validated = True
                msg += f" | val_loss {row['val_loss']:.4f} | clusters used {row['val_clusters_used']}" \
                       f"/{args.num_clusters} | assign_entropy {row['val_assign_entropy']:.2f}"
            log.info(f"{msg} | {throughput.update(n)}{gpu_mem()}")
            history.append(row)
            pd.DataFrame(history).to_csv(history_save_path, index=False)
            progress = update_learning_report(run_dir, history, args.optimization_steps,
                                              title=f'OSC | {run_dir.name}', best_metric=None,
                                              plot=validated or val_loader is None or last_step)
            if validated or last_step:
                log.info(f"[PROGRESS] {format_progress(progress)}")

        if n % save_freq == 0 or last_step:
            current_save_path = run_dir / f'step({n})_{state_save_path}'
            torch.save({'state_dict': teacher.state_dict(), 'student_state_dict': student.state_dict(), 'step': n,
                        'history': history, 'args': vars(args)}, current_save_path)
            log.info(f"[CKPT] OSC teacher (+ student) saved at: {current_save_path}")

    pbar.close()
    last_val = next((r['val_loss'] for r in reversed(history) if r.get('val_loss') is not None), None)
    best_path = run_dir / f'best_{state_save_path}'
    torch.save({'state_dict': teacher.state_dict(), 'student_state_dict': student.state_dict(),
                'step': args.optimization_steps, 'val_loss': last_val, 'args': vars(args),
                'note': 'final EMA teacher: OSC has no model-selection criterion'}, best_path)
    log.info(f"[CKPT] {best_path.name} = final teacher (OSC has no reliable selection criterion)")
    pd.DataFrame(history).to_csv(history_save_path, index=False)
    update_learning_report(run_dir, history, args.optimization_steps, title=f'OSC | {run_dir.name}',
                           best_metric=None)
    log.info(f"[DONE] history: {history_save_path} | curves: {run_dir / 'learning_curves.png'} | "
             f"progress: {run_dir / 'progress.json'}")
