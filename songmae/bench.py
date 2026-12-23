"""GPU benchmark of SongMAE training steps (random input, no data): s/step and memory per size / patch / attention,
plus an equivalence check of the fused attention (songmae/fast_attn.py) against birdsong_mae's explicit attention.

    python -m songmae.bench --sizes micro base large --batch 128 --window-s 2.0
"""

import argparse
import json
import time

import numpy as np
import torch

from songmae import fast_attn
from songmae.root import size_cfg, songmae_module


def step_time(model, x, opt, n, amp_dtype):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for i in range(n + 3):
        if i == 3:
            torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast('cuda', dtype=amp_dtype):
            recon, m, _, _, xp = model(x)
        loss = model.masked_patch_mse(recon.float(), xp.float(), m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    return (time.time() - t0) / n, torch.cuda.max_memory_allocated() / 1e9


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sizes', nargs='*', default=['micro', 'base', 'large'])
    p.add_argument('--patches', nargs='*', default=['32x1', '16x1', '4x4', '32x4', '128x1'])
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--window-s', type=float, default=2.0)
    p.add_argument('--steps', type=int, default=10)
    a = p.parse_args()
    sm = songmae_module()
    dev = 'cuda'
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    W = int(round(a.window_s / 0.005))
    print(torch.cuda.get_device_name(0), flush=True)

    # equivalence (fp32, same weights, same mask): explicit vs fused attention
    cfg = dict(freq_bins=128, patch_freq=32, patch_time=1, max_grid_w=W, **size_cfg('micro'))
    torch.manual_seed(0)
    m = sm.make_songmae(cfg).to(dev).eval()
    x = torch.randn(4, 128, W, device=dev)
    orig_vm = sm.voronoi_mask
    sm.voronoi_mask = lambda gh, gw, mr=0.75, sf=0.1, rng=None: orig_vm(gh, gw, mr, sf, rng=np.random.default_rng(1))
    with torch.no_grad():
        r0 = m(x)[0]
        e0 = m.encode(x)[0]
        fast_attn.enable(sm)
        r1 = m(x)[0]
        e1 = m.encode(x)[0]
        fast_attn.disable(sm)
    print(f'fused vs explicit attention, fp32: recon max|diff| {float((r0 - r1).abs().max()):.2e} '
          f'(recon scale {float(r0.abs().mean()):.3f}); encoder max|diff| {float((e0 - e1).abs().max()):.2e} '
          f'(scale {float(e0.abs().mean()):.3f})', flush=True)

    rows = []
    for size in a.sizes:
        for pt in a.patches:
            pf, ptime = map(int, pt.split('x'))
            for fused in (False, True):
                (fast_attn.enable if fused else fast_attn.disable)(sm)
                cfg = dict(freq_bins=128, patch_freq=pf, patch_time=ptime, max_grid_w=W // ptime, **size_cfg(size))
                model = opt = None
                try:
                    torch.manual_seed(0)
                    model = sm.make_songmae(cfg).to(dev).train()
                    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
                    x = torch.randn(a.batch, 128, W, device=dev)
                    s, mem = step_time(model, x, opt, a.steps, torch.bfloat16)
                    r = dict(size=size, patch=f'{pf} mel x {ptime * 5} ms', tokens=(128 // pf) * (W // ptime),
                             fused=fused, s_per_step=round(s, 4), mem_gb=round(mem, 1))
                except torch.cuda.OutOfMemoryError:
                    r = dict(size=size, patch=f'{pf} mel x {ptime * 5} ms', fused=fused, s_per_step=None, mem_gb='OOM')
                print(json.dumps(r), flush=True)
                rows.append(r)
                del model, opt
                torch.cuda.empty_cache()
    fast_attn.disable(sm)


if __name__ == '__main__':
    main()
