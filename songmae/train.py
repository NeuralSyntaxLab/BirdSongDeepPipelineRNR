"""Pretrain SongMAE (birdsong_mae/models/songmae.py, unchanged) on a songmae/build_cache.py log-mel cache.

    python -m songmae.train --cache /scratch/$USER/songmae_cache --out-dir logs/ssl_songmae/<run> \\
        --size micro --patch-freq 32 --patch-time 1 --seed-frac 0.1 --steps 10000

Recipe (paper, Section 3.3): random fixed-length crops of the z-scored log-mel, 75 % of the patches masked with
ONE Voronoi mask per batch, masked tokens zeroed before the encoder conv block and dropped before the ViT encoder,
patch-wise MSE on the masked patches only; AdamW lr 1e-4, weight decay 0.01, linear warmup (paper: 5000 steps;
capped here at --warmup-frac of the run) then cosine to 1e-5; batch 128; mixed precision.

Patch shapes are in spectrogram bins: --patch-freq mel bins x --patch-time 5 ms frames, e.g. 32 x 1 = the paper's
"32 mels x 5 ms", 32 x 4 = "32 mels x 20 ms", 4 x 4 = "4 mels x 20 ms" (square in bins).
Masking: --seed-frac C = share of patches that seed the Voronoi regions (paper: 2.5 / 5 / 10 %). --random-mask is
the paper's random-masking baseline: Voronoi growth with C = mask ratio, which masks exactly the seeds, i.e. a
uniformly random 75 % of the patches.

The model's voronoi_mask draws from an unseeded generator; this script swaps in a seeded one (training: resumable;
validation: the same masks at every validation), without editing the model file.

Outputs in --out-dir: best.pt (lowest val loss), last.pt (resume state), history.json, train_args.json, recon.png.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from songmae.root import code_state, size_cfg, songmae_module  # noqa: E402

FRAME_S = 0.005


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cache', required=True)
    p.add_argument('--out-dir', required=True)
    g = p.add_argument_group('model')
    g.add_argument('--size', default='micro', choices=['micro', 'base', 'large'])
    g.add_argument('--patch-freq', type=int, default=32, help='mel bins per patch (divides 128)')
    g.add_argument('--patch-time', type=int, default=1, help='5 ms frames per patch')
    g.add_argument('--mask-ratio', type=float, default=0.75)
    g.add_argument('--seed-frac', type=float, default=0.10, help='Voronoi seed share C')
    g.add_argument('--random-mask', action='store_true', help='random patch masking (sets C = mask ratio)')
    g.add_argument('--window-s', type=float, default=2.0, help='training crop length (embedding uses the same)')
    g = p.add_argument_group('optimisation')
    g.add_argument('--steps', type=int, default=10000)
    g.add_argument('--batch', type=int, default=128)
    g.add_argument('--lr', type=float, default=1e-4)
    g.add_argument('--min-lr', type=float, default=1e-5)
    g.add_argument('--weight-decay', type=float, default=0.01)
    g.add_argument('--warmup', type=int, default=5000)
    g.add_argument('--warmup-frac', type=float, default=0.1, help='warmup <= this share of --steps')
    g.add_argument('--grad-clip', type=float, default=0.0, help='0 = off (the paper does not clip)')
    g.add_argument('--amp', default='auto', choices=['auto', 'bf16', 'fp16', 'off'])
    g.add_argument('--attn', default='fused', choices=['fused', 'explicit'],
                   help="fused: torch scaled_dot_product_attention (songmae/fast_attn.py, same maths); explicit: "
                        "birdsong_mae's own q @ k^T attention")
    g = p.add_argument_group('run')
    g.add_argument('--val-every', type=int, default=500)
    g.add_argument('--val-windows', type=int, default=512)
    g.add_argument('--log-every', type=int, default=50)
    g.add_argument('--save-every', type=int, default=1000, help='last.pt interval (steps)')
    g.add_argument('--workers', type=int, default=6)
    g.add_argument('--seed', type=int, default=0)
    g.add_argument('--device', default=None)
    g.add_argument('--resume', action='store_true', help='continue from <out-dir>/last.pt')
    return p


class Crops(Dataset):
    """Item i = one random crop (F, W) of the z-scored log-mel, drawn with a generator seeded by (seed, i), so a
    run is reproducible and resumable. Files are picked in proportion to their number of possible crop positions."""

    def __init__(self, mm_path, index, W, mean, std, seed):
        idx = index[index['n_frames'] >= W]
        if not len(idx):
            raise SystemExit(f'no file has >= {W} frames')
        self.mm_path, self.W, self.mean, self.std, self.seed = str(mm_path), W, float(mean), float(std), seed
        self.start = idx['start_row'].to_numpy(np.int64)
        self.npos = idx['n_frames'].to_numpy(np.int64) - W + 1
        self.cdf = np.cumsum(self.npos) / self.npos.sum()
        self.n_dropped = int((index['n_frames'] < W).sum())
        self._mm = None

    def __len__(self):
        return 1 << 62

    def __getitem__(self, i):
        if self._mm is None:
            self._mm = np.load(self.mm_path, mmap_mode='r')
        rng = np.random.default_rng([self.seed, int(i)])
        f = min(int(np.searchsorted(self.cdf, rng.random(), side='right')), len(self.cdf) - 1)
        a = self.start[f] + int(rng.integers(0, self.npos[f]))
        x = np.asarray(self._mm[a:a + self.W], dtype=np.float32)
        return torch.from_numpy(((x - self.mean) / self.std).T.copy())  # (F, W)


class Range(Sampler):
    def __init__(self, a, b):
        self.a, self.b = a, b

    def __iter__(self):
        return iter(range(self.a, self.b))

    def __len__(self):
        return self.b - self.a


def lr_at(step, a, warmup):
    if step < warmup:
        return a.lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, a.steps - warmup)
    return a.min_lr + (a.lr - a.min_lr) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


def save_recon_figure(model, sm, xv, mask_fn, path, n=3):
    """Paper Figure 2 style: input / masked input / reconstruction for a few val windows."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    model.eval()
    with torch.no_grad():
        recon, mask_t, gh, gw, xp = model(xv[:n])
    pf, pt = model.patch_freq, model.patch_time
    m = mask_t.view(gh, gw).cpu().numpy()
    m_full = np.kron(m, np.ones((pf, pt)))
    fig, ax = plt.subplots(3, n, figsize=(5 * n, 7), squeeze=False)
    for j in range(n):
        x0 = xp[j, 0].float().cpu().numpy()
        r0 = recon[j, 0].float().cpu().numpy()
        vmin, vmax = np.percentile(x0, [2, 99.5])
        ax[0, j].imshow(x0, origin='lower', aspect='auto', vmin=vmin, vmax=vmax)
        ax[1, j].imshow(np.where(m_full > 0, np.nan, x0), origin='lower', aspect='auto', vmin=vmin, vmax=vmax)
        ax[2, j].imshow(np.where(m_full > 0, r0, x0), origin='lower', aspect='auto', vmin=vmin, vmax=vmax)
        for i, t in enumerate(('input (z-scored log-mel)', f'masked ({m.mean():.0%} of patches)',
                               'reconstruction at masked patches')):
            ax[i, j].set_title(t, fontsize=9)
            ax[i, j].set_ylabel('mel bin')
        ax[2, j].set_xlabel(f'frame (5 ms); patch {pf} mel x {pt * 5} ms')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    a = build_parser().parse_args(argv)
    sm = songmae_module()
    if a.attn == 'fused':
        from songmae import fast_attn
        fast_attn.enable(sm)
    import pandas as pd
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache)
    index = pd.read_csv(cache / 'index.csv')
    stats = json.loads((cache / 'stats.json').read_text())
    prov = json.loads((cache / 'provenance.json').read_text())
    F = int(prov['F'])
    W = int(round(a.window_s / FRAME_S)) // a.patch_time * a.patch_time
    seed_frac = a.mask_ratio if a.random_mask else a.seed_frac
    model_cfg = dict(freq_bins=F, patch_freq=a.patch_freq, patch_time=a.patch_time, mask_ratio=a.mask_ratio,
                     seed_frac=seed_frac, max_grid_w=W // a.patch_time, **size_cfg(a.size))
    spec_cfg = dict(prov['spec'], mel_mean=stats['mean'], mel_std=stats['std'], window_frames=W)

    dev = a.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if dev == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    amp = a.amp
    if amp == 'auto':
        amp = ('bf16' if torch.cuda.is_bf16_supported() else 'fp16') if dev == 'cuda' else 'off'
    amp_dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(amp)

    model = sm.make_songmae(model_cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=(amp == 'fp16'))
    warmup = max(1, min(a.warmup, int(a.warmup_frac * a.steps)))

    # seeded masks (the model calls its module's voronoi_mask(grid_h, grid_w, mask_ratio, seed_frac))
    orig_vm = sm.voronoi_mask
    train_rng = np.random.default_rng([a.seed, 7])
    state = {'rng': train_rng}
    sm.voronoi_mask = lambda gh, gw, mr=0.75, sf=0.1, rng=None: orig_vm(gh, gw, mr, sf, rng=state['rng'])

    step, best, history = 0, float('inf'), []
    if a.resume and (out / 'last.pt').exists():
        ck = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model_state'])
        opt.load_state_dict(ck['opt_state'])
        if ck.get('scaler_state'):
            scaler.load_state_dict(ck['scaler_state'])
        train_rng.bit_generator.state = ck['mask_rng_state']
        step, best, history = int(ck['step']), float(ck['best_val']), ck['history']
        print(f'resumed from {out / "last.pt"} at step {step} (best val {best:.5f})', flush=True)

    tr = index[index['split'] == 'train']
    va = index[index['split'] == 'val']
    ds = Crops(cache / 'mel.f16', tr, W, stats['mean'], stats['std'], a.seed)
    dsv = Crops(cache / 'mel.f16', va, W, stats['mean'], stats['std'], 10_000 + a.seed)
    xv = torch.stack([dsv[i] for i in range(a.val_windows)]).to(dev)
    gh, gw = F // a.patch_freq, W // a.patch_time
    args_out = dict(vars(a), window_frames=W, seed_frac_used=seed_frac, warmup_used=warmup, amp_used=amp,
                    n_params=n_params, model_cfg=model_cfg, spec_cfg=spec_cfg, grid=[gh, gw], tokens=gh * gw,
                    train_files=len(tr), val_files=len(va), train_hours=float(tr['duration_s'].sum() / 3600),
                    files_too_short=ds.n_dropped, songmae_code=code_state(), device=dev,
                    gpu=torch.cuda.get_device_name(0) if dev == 'cuda' else None)
    (out / 'train_args.json').write_text(json.dumps(args_out, indent=2, default=str))
    print(f'SongMAE-{a.size} {n_params / 1e6:.2f}M params | patch {a.patch_freq} mel x {a.patch_time * 5} ms | grid '
          f'{gh} x {gw} = {gh * gw} tokens per {W * FRAME_S:.2f} s window | mask {a.mask_ratio:.0%} '
          f'{"random" if a.random_mask else f"Voronoi C={seed_frac:.3f}"} | batch {a.batch} | {a.steps} steps, '
          f'warmup {warmup} | amp {amp} | attn {a.attn} | {dev} {args_out["gpu"] or ""}\n'
          f'train {len(tr)} files ({args_out["train_hours"]:.2f} h, {ds.n_dropped} shorter than the window skipped), '
          f'val {len(va)} files -> {a.val_windows} fixed windows', flush=True)

    def validate():
        model.eval()
        prev, state['rng'] = state['rng'], np.random.default_rng([a.seed, 99])
        tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(xv), a.batch):
                xb = xv[i:i + a.batch]
                with torch.autocast(device_type='cuda', dtype=amp_dtype, enabled=amp_dtype is not None):
                    recon, mask_t, _, _, xp = model(xb)
                tot += float(model.masked_patch_mse(recon.float(), xp.float(), mask_t)) * len(xb)
                n += len(xb)
        state['rng'] = prev
        model.train()
        return tot / n

    def save(path, **extra):
        torch.save({'model_state': model.state_dict(), 'model_cfg': model_cfg, 'spec_cfg': spec_cfg,
                    'step': step, 'train_args': args_out, **extra}, path)

    def save_last():
        save(out / 'last.tmp', opt_state=opt.state_dict(), scaler_state=scaler.state_dict(),
             mask_rng_state=train_rng.bit_generator.state, best_val=best, history=history)
        (out / 'last.tmp').replace(out / 'last.pt')

    def write_history(partial):
        (out / 'history.json').write_text(json.dumps({'partial': partial, 'history': history,
                                                      'best_val': best, 'args': args_out}, indent=1, default=str))

    if step >= a.steps:
        print('training already finished', flush=True)
    else:
        loader = DataLoader(ds, batch_size=a.batch, sampler=Range(step * a.batch, a.steps * a.batch),
                            num_workers=a.workers, pin_memory=(dev == 'cuda'), drop_last=True,
                            persistent_workers=False, prefetch_factor=4 if a.workers else None)
        model.train()
        t_log, t_wait, run_loss, run_n, t_start = time.time(), 0.0, 0.0, 0, time.time()
        t_fetch = time.time()
        for x in loader:
            t_wait += time.time() - t_fetch
            lr = lr_at(step, a, warmup)
            for gparam in opt.param_groups:
                gparam['lr'] = lr
            x = x.to(dev, non_blocking=True)
            with torch.autocast(device_type='cuda', dtype=amp_dtype, enabled=amp_dtype is not None):
                recon, mask_t, _, _, xp = model(x)
            loss = model.masked_patch_mse(recon.float(), xp.float(), mask_t)
            if not torch.isfinite(loss):
                raise SystemExit(f'non-finite loss at step {step}')
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if a.grad_clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
            scaler.step(opt)
            scaler.update()
            step += 1
            run_loss += float(loss)
            run_n += 1
            if step % a.log_every == 0 or step == a.steps:
                el = time.time() - t_log
                rec = {'step': step, 'loss': run_loss / run_n, 'lr': lr, 's_per_step': el / run_n,
                       'data_wait_frac': t_wait / max(el, 1e-9)}
                if dev == 'cuda':
                    rec['gpu_mem_gb'] = torch.cuda.max_memory_allocated() / 1e9
                history.append(rec)
                eta = (a.steps - step) * el / run_n / 60
                print(f'step {step:6d}/{a.steps}  loss {rec["loss"]:.5f}  lr {lr:.2e}  {rec["s_per_step"]:.3f} s/step '
                      f'(data wait {rec["data_wait_frac"]:.0%})  mem {rec.get("gpu_mem_gb", 0):.1f} GB  '
                      f'ETA {eta:.1f} min', flush=True)
                t_log, t_wait, run_loss, run_n = time.time(), 0.0, 0.0, 0
            if step % a.val_every == 0 or step == a.steps:
                v = validate()
                is_best = v < best
                history.append({'step': step, 'val_loss': v, 'best': is_best})
                if is_best:
                    best = v
                    save(out / 'best.tmp', val_loss=v)
                    (out / 'best.tmp').replace(out / 'best.pt')
                print(f'  val step {step}: masked MSE {v:.5f}{"  * best" if is_best else ""}', flush=True)
                write_history(partial=step < a.steps)
            if step % a.save_every == 0 or step == a.steps:
                save_last()
            t_fetch = time.time()
        print(f'trained {a.steps} steps in {(time.time() - t_start) / 60:.1f} min; best val {best:.5f}', flush=True)
    write_history(partial=False)
    ck = torch.load(out / 'best.pt', map_location=dev, weights_only=False)
    model.load_state_dict(ck['model_state'])
    state['rng'] = np.random.default_rng([a.seed, 99])
    save_recon_figure(model, sm, xv, None, out / 'recon.png')
    print(f'recon figure -> {out / "recon.png"}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
