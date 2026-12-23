"""Figures of what a trained DAE run can do, side by side with the MAE it is meant to replace.

    python -m dae.report --dae-run logs/ssl_dae/<run> --out-dir <dir>
        [--mae-run logs/ssl_mae/mae_patch_8birds_2026_12_08_04_10_42] [--heads RO_nadave_haya_07122026 ...] [--bird RO]
        [--no-example] [--example-song NAME.wav] [--crop-s 4] [--device cpu]

Writes into --out-dir:
    training.png          DAE loss (train, val), its two val terms, lr, latent health, grad norm; the MAE's curve beside
    ro_head_metrics.png   the head_label.py benchmark of both runs (same songs, same split): one row per metric
    ro_head_metrics.csv   the same numbers, with the difference
    ro_per_class_f1.png   F1 of every label, MAE vs DAE (above the diagonal = DAE better)
    ro_confusion.png      where each head errs (row-normalised confusion, correct cells left out)
    example_song.png      one annotated song neither head was trained on: spectrogram, annotation, both heads' end-to-end
                          labels, the DAE's own input / a noisy copy / its reconstruction of the noisy copy, the DAE's
                          16 codes and the MAE's first 16 principal components
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MAE_RUN = REPO / 'logs/ssl_mae/mae_patch_8birds_2026_12_08_04_10_42'
HEAD = 'RO_nadave_haya_07122026'

# palette (dataviz reference instance): slot 1 blue = MAE, slot 2 orange = DAE; inks; status critical for errors
C_MAE, C_DAE = '#257de0', '#f47230'
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
CRIT, NEUTRAL = '#dc3c3d', '#efefef'
BLUES = ['#ffffff', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e']
DIVERGE = ['#1757ac', '#519ced', NEUTRAL, '#f08a8a', '#c62f30']

METRICS = [  # (key, label); all higher = better
    ('acc_syllables', 'Syllable accuracy (annotated segments)'),
    ('acc', 'Accuracy incl. background segments'),
    ('macro_f1', 'Macro F1 over labels'),
    ('balanced_acc', 'Balanced accuracy'),
    ('e2e_acc', 'End-to-end accuracy (own segmenter)'),
    ('seg_frame_f1', 'Segmenter frame F1'),
    ('seg_learned_clean_1to1', 'Segments matched 1:1 (learned)'),
]


def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.size': 9, 'axes.titlesize': 10, 'axes.titleweight': 'normal', 'axes.labelsize': 9,
        'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'axes.titlecolor': INK, 'text.color': INK,
        'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
        'legend.frameon': False, 'lines.linewidth': 2, 'figure.dpi': 130, 'savefig.dpi': 130,
    })
    return plt


def ema(v, alpha=0.02):
    out, m = np.empty(len(v)), None
    for i, x in enumerate(v):
        m = x if m is None or not np.isfinite(m) else (1 - alpha) * m + alpha * x
        out[i] = m
    return out


def end_label(ax, x, y, text, color=INK2):
    ax.annotate(text, (x[-1], y[-1]), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8,
                color=color)


# ---------------------------------------------------------------------------------------------------------- training
def plot_training(plt, dae_run, mae_run, out):
    H = pd.DataFrame(json.load(open(dae_run / 'history.json'))['history'])
    V = H.dropna(subset=['val_loss'])
    fig, axs = plt.subplots(2, 3, figsize=(13, 7))
    st = H.step.values
    mk = dict(marker='o', ms=3.5) if len(V) <= 30 else {}  # markers only while they stay apart
    a_ema = min(0.05, 20 / len(H))

    ax = axs[0, 0]
    ax.plot(st, ema(H.loss.values, a_ema), color=C_DAE, lw=1.5, ls='--', label='train (smoothed)')
    ax.plot(V.step, V.val_loss, color=C_DAE, label='validation', **mk)
    ax.set_yscale('log')
    ax.set(title='DAE loss (reconstruction + prediction)', xlabel='step')
    ax.legend()

    ax = axs[0, 1]
    ax.plot(V.step, V.val_mse_all, color=C_DAE, **mk)
    ax.plot(V.step, V.val_pred, color=C_DAE, ls='--', **mk)
    end_label(ax, V.step.values, V.val_mse_all.values, 'denoise clean frame')
    end_label(ax, V.step.values, V.val_pred.values, 'predict frames ±4-24')
    ax.set_yscale('log')
    ax.set(title='DAE validation terms (MSE, standardized dB)', xlabel='step')
    ax.set_xlim(right=st[-1] * 1.35)

    ax = axs[0, 2]
    ax.plot(st, H.lr, color=C_DAE, lw=1.5)
    ax.set(title='DAE learning rate', xlabel='step')

    ax = axs[1, 0]
    k = st >= min(200, st[-1] // 10)  # the first steps start from ~0 variance and squash the scale
    vm, vn = ema(H.latent_var_mean.values[k], a_ema), ema(H.latent_var_min.values[k], a_ema)
    ax.plot(st[k], vm, color=C_DAE, lw=1.5)
    ax.plot(st[k], vn, color=C_DAE, lw=1.5, ls='--')
    end_label(ax, st[k], vm, 'mean over dims')
    end_label(ax, st[k], vn, 'smallest dim')
    ax.set_yscale('log')
    ax.set_xlim(right=st[-1] * 1.3)
    dead = int(H.latent_dead_dims.iloc[-1])
    ax.set(title=f'DAE code variance, smoothed ({dead} of 16 dims dead at the end)', xlabel='step')

    ax = axs[1, 1]
    ax.plot(st, ema(H.grad_norm.values, a_ema), color=C_DAE, lw=1.5)
    ax.set(title='DAE gradient norm (smoothed)', xlabel='step')

    ax = axs[1, 2]
    if mae_run and (mae_run / 'history.csv').is_file():
        M = pd.read_csv(mae_run / 'history.csv')
        ax.plot(M.step, M.train_loss, color=C_MAE, lw=1.5, ls='--', label='train')
        Mv = M.dropna(subset=['val_loss'])
        ax.plot(Mv.step, Mv.val_loss, color=C_MAE, marker='o', ms=4, label='validation')
        ax.set_yscale('log')
        ax.legend()
        ax.set(title='MAE loss (masked-patch MSE), for context', xlabel='step')
    else:
        ax.set_visible(False)

    b = json.load(open(dae_run / 'history.json'))
    tm = b.get('timing', {})
    fig.suptitle(f'{dae_run.name}: best val {b["best"]["val_loss"]:.4f} at step {b["best"]["step"]}, '
                 f'{tm.get("steps", "?")} steps in {tm.get("total_s", 0) / 60:.0f} min on {tm.get("hardware", {}).get("gpu_name", "?")}',
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / 'training.png')
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------- RO head
def pool_name(head_dir):
    return json.load(open(head_dir / 'head.json')).get('pool', 'mean')


def plot_head_metrics(plt, head_sets, out, bird):
    """head_sets: [(head name, {'MAE': dir, 'DAE': dir})]; one panel per head (pooling), MAE vs DAE per metric."""
    rows = []
    for name, heads in head_sets:
        ms = {n: json.load(open(d / 'metrics.json')) for n, d in heads.items()}
        for k, lab in METRICS + [(k, k) for k in ('novel_frac_known', 'novel_frac_unseen_label', 'n_train_songs',
                                                  'n_test_songs', 'n_test_segments')]:
            rows.append({'head': name, 'pool': pool_name(heads['DAE']), 'metric': k, 'label': lab,
                         **{n: ms[n].get(k, np.nan) for n in heads}})
    df = pd.DataFrame(rows)
    df['DAE_minus_MAE'] = df['DAE'] - df['MAE']
    df.to_csv(out / 'ro_head_metrics.csv', index=False)

    keys = [k for k, _ in METRICS]
    P = df[df.metric.isin(keys)]
    lo = np.nanmin(P[['MAE', 'DAE']].values)
    fig, axs = plt.subplots(1, len(head_sets), figsize=(3.0 * len(head_sets) + 3.4, 0.5 * len(keys) + 1.6),
                            sharey=True, squeeze=False)
    y = np.arange(len(keys))[::-1]
    for ax, (name, heads) in zip(axs[0], head_sets):
        d = P[P['head'] == name].set_index('metric').loc[keys]
        for yi, (_, r) in zip(y, d.iterrows()):
            ax.plot([r.MAE, r.DAE], [yi, yi], color=AXIS, lw=2, zorder=1)
            ax.annotate(f'{r.DAE - r.MAE:+.3f}', (1.0, yi), xycoords=('axes fraction', 'data'), xytext=(4, 0),
                        textcoords='offset points', va='center', fontsize=7.5, color=INK2)
        for n, c in (('MAE', C_MAE), ('DAE', C_DAE)):
            ax.scatter(d[n], y, s=55, color=c, edgecolor='white', linewidth=2, zorder=2, label=n)
        ax.set_xlim(max(0, np.floor(lo * 20) / 20 - 0.02), 1.0)
        ax.grid(axis='y', visible=False)
        ax.set_title(f'{pool_name(heads["DAE"])} pooling', fontsize=9.5)
    axs[0, 0].set_yticks(y, [dict(METRICS)[k] for k in keys])
    ms0 = json.load(open(head_sets[0][1]['MAE'] / 'metrics.json'))
    fig.suptitle(f'{bird} labelling head: same {ms0.get("n_train_songs")} train / {ms0.get("n_test_songs")} held-out '
                 'songs for every encoder (numbers: DAE − MAE)', fontsize=10, x=0.01, ha='left')
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper right', ncol=2, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0, 0.97, 0.94))
    fig.savefig(out / 'ro_head_metrics.png')
    plt.close(fig)
    return df


def plot_head(plt, heads, out, bird):
    """Per-label F1 and confusion of one head per encoder."""
    tag = f'{pool_name(heads["DAE"])} pooling'
    # per-label F1
    pc = {n: pd.read_csv(d / 'per_class.csv') for n, d in heads.items()}
    for n in pc:
        pc[n] = pc[n][pc[n].label.astype(str).str.lstrip('-').str.isdigit()]  # drop accuracy / avg rows
        pc[n]['label'] = pc[n].label.astype(str)
    m = pc['MAE'].merge(pc['DAE'], on='label', suffixes=('_mae', '_dae'))
    fig, ax = plt.subplots(figsize=(6.2, 6))
    lo = min(m['f1-score_mae'].min(), m['f1-score_dae'].min())
    lo = max(0, np.floor(lo * 10) / 10 - 0.05)
    ax.plot([lo, 1], [lo, 1], color=AXIS, lw=1, ls='--', zorder=1)
    ax.scatter(m['f1-score_mae'], m['f1-score_dae'], s=12 + 2.5 * np.sqrt(m.support_mae), color=INK2,
               edgecolor='white', linewidth=1.5, alpha=0.9, zorder=2)
    m['gap'] = (m['f1-score_dae'] - m['f1-score_mae']).abs()
    for k, (_, r) in enumerate(m[m.gap > 0.02].nlargest(10, 'gap').iterrows()):  # the 10 largest differences only
        ax.annotate(f"{r.label} (n={int(r.support_mae)})", (r['f1-score_mae'], r['f1-score_dae']),
                    xytext=(-6, 7 if k % 2 else -9), textcoords='offset points', fontsize=7, color=INK, ha='right',
                    arrowprops=dict(arrowstyle='-', color=AXIS, lw=0.6))
    ax.set(xlim=(lo, 1.01), ylim=(lo, 1.01), xlabel='F1 with MAE features', ylabel='F1 with DAE features')
    better = int((m['f1-score_dae'] > m['f1-score_mae'] + 1e-9).sum())
    ax.set_title(f'{bird}, {tag}: F1 per label ({better} of {len(m)} better with DAE; dot area ~ held-out count)',
                 loc='left', fontsize=9)
    ax.set_aspect('equal')
    fig.tight_layout()
    fig.savefig(out / 'ro_per_class_f1.png')
    plt.close(fig)

    # confusion (errors only)
    from matplotlib.colors import LinearSegmentedColormap
    from sklearn.metrics import confusion_matrix
    pr = {n: np.load(d / 'heldout_predictions.npz', allow_pickle=True) for n, d in heads.items()}
    labs = sorted({str(v) for n in pr for v in pr[n]['y_true']} | {str(v) for n in pr for v in pr[n]['y_pred']},
                  key=lambda s: (not s.lstrip('-').isdigit(), int(s) if s.lstrip('-').isdigit() else 0, s))
    cms = {}
    for n in heads:
        C = confusion_matrix(pr[n]['y_true'].astype(str), pr[n]['y_pred'].astype(str), labels=labs).astype(float)
        C = C / np.maximum(C.sum(1, keepdims=True), 1)
        np.fill_diagonal(C, np.nan)
        cms[n] = C
    vmax = max(np.nanmax(C) for C in cms.values())
    cmap = LinearSegmentedColormap.from_list('blues', BLUES)
    cmap.set_bad('white')
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.8), layout='constrained')
    for ax, (n, C) in zip(axs, cms.items()):
        im = ax.imshow(C, cmap=cmap, vmin=0, vmax=vmax, interpolation='nearest')
        ax.set_xticks(range(len(labs)), labs, rotation=90, fontsize=6)
        ax.set_yticks(range(len(labs)), labs, fontsize=6)
        ax.grid(False)
        err = 1 - np.mean(pr[n]['y_true'].astype(str) == pr[n]['y_pred'].astype(str))
        ax.set(title=f'{n}: {err:.1%} of {len(pr[n]["y_true"])} held-out segments wrong', xlabel='predicted',
               ylabel='annotated')
    fig.colorbar(im, ax=axs, shrink=0.7, label='share of the annotated label\'s segments (row)')
    fig.suptitle(f'{bird}, {tag}: where each head errs (correct predictions left out; -1 = background)', fontsize=10)
    fig.savefig(out / 'ro_confusion.png')
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------- example
def pick_song(bird, ann_path, heads, name=None, seed=0):
    from compare_encoders import find_audio, read_annotations
    songs = read_annotations(ann_path)
    if name:
        return name, songs[name], find_audio(bird, {name})[name]
    used = set()
    for d in heads.values():
        used |= set(json.load(open(d / 'head.json')).get('train_files', []))
    cand = [n for n in songs if n not in used and len(songs[n]) >= 15]
    rng = np.random.default_rng(seed)
    cand = list(rng.choice(sorted(cand), min(200, len(cand)), replace=False))
    paths = find_audio(bird, set(cand))
    cand = [n for n in cand if n in paths]
    n_lab = [len({str(s[2]) for s in songs[n]}) for n in cand]
    n = cand[int(np.argmax(n_lab))]
    return n, songs[n], paths[n]


def best_window(segs, dur, crop):
    if dur <= crop:
        return 0.0, dur
    starts = np.arange(0, dur - crop, 0.05)
    cnt = [len({str(s[2]) for s in segs if s[0] >= t and s[1] <= t + crop}) for t in starts]
    t = float(starts[int(np.argmax(cnt))])
    return t, t + crop


def e2e_labels(E, h, head_dir):
    import head_label as hl
    from frame_segmenter import FrameSegmenter
    head, meta = hl.SegmentHead.load(head_dir)
    seg = FrameSegmenter.load(head_dir, (meta.get('segmenter') or {}).get('decode'))
    segs = seg.segments(h)
    if not segs:
        return []
    lab = head.predict(hl.pool(h, segs, meta.get('pool', 'mean')))
    bg = str((meta.get('background') or {}).get('label'))
    return [(f0 * E.frame_s, f1 * E.frame_s, str(l)) for (f0, f1), l in zip(segs, lab) if str(l) != bg]


def label_track(ax, segs, gold, t0, t1, name):
    from matplotlib.patches import Rectangle
    ax.set_xlim(t0, t1)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.5], [name])
    ax.tick_params(axis='both', length=0)
    ax.grid(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_visible(False)
    for on, off, lab in segs:
        if off < t0 or on > t1:
            continue
        wrong = False
        if gold is not None:
            mid = (on + off) / 2
            g = [s[2] for s in gold if s[0] <= mid <= s[1]]
            wrong = not g or str(g[0]) != lab
        ax.add_patch(Rectangle((on, 0.12), off - on, 0.76, facecolor=CRIT if wrong else NEUTRAL,
                               edgecolor='white', linewidth=1))
        if t0 <= (on + off) / 2 <= t1:  # a box too narrow for the label gets it upright
            wide = off - on > (0.003 + 0.004 * len(lab)) * (t1 - t0)
            ax.text((on + off) / 2, 0.5, lab, ha='center', va='center', fontsize=6.5 if wide else 5.5,
                    rotation=0 if wide else 90, color='white' if wrong else INK)


def plot_example(plt, a, heads, runs, out):
    import torch
    import head_label as hl
    from compare_encoders import BIRD_ANN
    from dae.ae_root import setup
    from matplotlib.colors import LinearSegmentedColormap
    from sklearn.decomposition import PCA

    name, gold_raw, path = pick_song(a.bird, a.annotations or BIRD_ANN[a.bird], heads, a.example_song, a.seed)
    gold = [(float(s[0]), float(s[1]), str(s[2])) for s in gold_raw]
    print(f'example song {path}', flush=True)
    H, S, E = {}, None, {}
    for n, run in runs.items():
        E[n] = hl.load_run_encoder(run, None, 'encoder', None, False, a.device, a.threads)
        (_, h, s), = list(hl.iter_songs(E[n], [path], 0, a.batch_windows))
        H[n], S = h, s
    fs = E['MAE'].frame_s
    dur = S.shape[0] * fs
    t0, t1 = best_window(gold, dur, a.crop_s)
    pred = {n: e2e_labels(E[n], H[n], heads[n]) for n in runs}

    # the DAE's own view: clean, a noisy copy (the training corruption at a fixed draw), its reconstruction
    setup()
    from model.corruption import Corruption  # ae_pretrain
    enc = E['DAE'].encoder
    from embed import WavDataset
    _, x = WavDataset([str(path)], E['DAE'].sr)[0]  # the waveform the heads saw
    s_db, _ = enc.dae_spectrogram(x)
    sc = enc.spec_cfg
    lo, hi = sc.band_slice
    freq = (np.arange(lo, hi) * sc.bin_width_hz(sc.fs_expected)).astype(np.float32)
    clean = torch.from_numpy(((s_db - enc.mean_db) / enc.std_db).astype(np.float32))[None, None]
    corr = Corruption(freq_hz=torch.from_numpy(freq), floor_value=(sc.clip_db[0] - enc.mean_db) / enc.std_db,
                      mean_db=enc.mean_db, std_db=enc.std_db, clip_db=tuple(sc.clip_db), db_factor=float(sc.db_factor),
                      beta_range=(0.0, 0.0), snr_db_range=(a.snr_db, a.snr_db), p_range=(0.0, 0.0), seed=a.seed)
    noisy, prm = corr(clean)
    dev = next(enc.model.parameters()).device
    with torch.no_grad():
        rec = enc.model(noisy.to(dev)).cpu()
        z = enc.encode_db(s_db).cpu().numpy()  # (Td, 16) codes of the clean song
    td = (np.arange(clean.shape[-1]) + enc.dae_origin) * enc.dae_hop_s
    tr = np.arange(S.shape[0]) * fs
    kd = (td >= t0) & (td <= t1)
    kr = (tr >= t0) & (tr <= t1)

    gray = LinearSegmentedColormap.from_list('ink', ['#ffffff', '#191919'])
    div = LinearSegmentedColormap.from_list('div', DIVERGE)
    heights = [2.2, 0.35, 0.35, 0.35, 1.3, 1.3, 1.3, 1.3, 1.3]
    fig, axs = plt.subplots(len(heights), 1, figsize=(12, 14), sharex=True, gridspec_kw={'height_ratios': heights})
    ext_r = (t0, t1, 0, E['MAE'].sr / 2000)
    ax = axs[0]
    ax.imshow(S[kr].T, origin='lower', aspect='auto', cmap=gray, extent=ext_r, interpolation='nearest')
    ax.set(ylabel='kHz', title=f'{a.bird} {name}  ({t0:.2f}-{t1:.2f} s of {dur:.1f} s; neither head trained on it)')
    label_track(axs[1], gold, None, t0, t1, 'annotation')
    label_track(axs[2], pred['MAE'], gold, t0, t1, 'MAE head')
    label_track(axs[3], pred['DAE'], gold, t0, t1, 'DAE head')
    ext_d = (td[kd][0], td[kd][-1], freq[0] / 1000, freq[-1] / 1000)
    vmin, vmax = float(clean.min()), float(np.percentile(clean.numpy(), 99.9))
    for ax, arr, t in ((axs[4], clean, 'DAE input (44.1 kHz, 56 bins, standardized dB)'),
                       (axs[5], noisy, f'same, with coloured noise at {a.snr_db:g} dB SNR (training-type corruption)'),
                       (axs[6], rec, 'DAE output from the noisy input (denoised)')):
        ax.imshow(arr[0, 0][:, kd].numpy(), origin='lower', aspect='auto', cmap=gray, extent=ext_d, vmin=vmin,
                  vmax=vmax, interpolation='nearest')
        ax.set(ylabel='kHz', title=t)
        ax.grid(False)
    zz = z[kd]
    zz = (zz - z.mean(0)) / (z.std(0) + 1e-6)
    axs[7].imshow(zz.T, origin='lower', aspect='auto', cmap=div, vmin=-3, vmax=3, extent=(*ext_d[:2], 0.5, 16.5),
                  interpolation='nearest')
    axs[7].set(ylabel='code', title='DAE codes (16 dims, z-scored per dim over the song)')
    P = PCA(16, random_state=0).fit(H['MAE'])
    pz = P.transform(H['MAE'])
    pz = pz / (pz.std(0) + 1e-6)
    axs[8].imshow(pz[kr].T, origin='lower', aspect='auto', cmap=div, vmin=-3, vmax=3, extent=(t0, t1, 0.5, 16.5),
                  interpolation='nearest')
    axs[8].set(ylabel='PC', xlabel='time (s)',
               title=f'MAE codes: first 16 principal components of 512 dims '
                     f'({P.explained_variance_ratio_.sum():.0%} of variance), z-scored')
    for ax in axs[[0, 4, 5, 6, 7, 8]]:
        ax.grid(False)
    fig.text(0.01, 0.005, 'Label tracks: red = the predicted label differs from the annotation at the segment '
             'centre (or there is no annotated syllable there).', fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.01, 1, 1))
    fig.savefig(out / 'example_song.png')
    plt.close(fig)
    return name


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dae-run', required=True)
    p.add_argument('--mae-run', default=str(MAE_RUN))
    p.add_argument('--heads', nargs='+', default=[HEAD], help='head names (one panel each in ro_head_metrics.png)')
    p.add_argument('--primary-head', default=None, help='head for the per-label, confusion and example figures '
                   '(default: the first of --heads)')
    p.add_argument('--bird', default='RO')
    p.add_argument('--annotations', default=None, help='for the example song; default compare_encoders.BIRD_ANN')
    p.add_argument('--out-dir', required=True)
    p.add_argument('--no-example', action='store_true')
    p.add_argument('--example-song', default=None)
    p.add_argument('--crop-s', type=float, default=4.0)
    p.add_argument('--snr-db', type=float, default=15.0)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=None)
    p.add_argument('--batch-windows', type=int, default=64)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args(argv)
    plt = style()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = {'MAE': Path(a.mae_run), 'DAE': Path(a.dae_run)}
    head_sets = [(h, {n: r / 'heads' / h for n, r in runs.items()}) for h in a.heads]
    heads = {n: r / 'heads' / (a.primary_head or a.heads[0]) for n, r in runs.items()}
    plot_training(plt, runs['DAE'], runs['MAE'], out)
    print('wrote training.png', flush=True)
    df = plot_head_metrics(plt, head_sets, out, a.bird)
    print(df[df.metric.isin([k for k, _ in METRICS])][['pool', 'metric', 'MAE', 'DAE', 'DAE_minus_MAE']]
          .round(4).to_string(index=False), flush=True)
    plot_head(plt, heads, out, a.bird)
    print('wrote ro_head_metrics.png ro_per_class_f1.png ro_confusion.png', flush=True)
    if not a.no_example:
        plot_example(plt, a, heads, runs, out)
        print('wrote example_song.png', flush=True)
    print(f'wrote {out}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
