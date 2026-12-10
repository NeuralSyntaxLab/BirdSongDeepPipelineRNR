"""Visualize how well a pretrained MAE/OSC/CosFace encoder separates a bird's annotated syllable types.

Takes the human-verified, segmented songs of one bird (all of them, or a random subset via
--n-songs), embeds them with the run's encoder (same preprocessing and windowing as embed.py:
data/windowing.py, per-window min-max; --legacy-window for the old per-song windowing; --features
projector for a CosFace projector output), pools one embedding per annotated syllable and writes
to --out-dir:

  umap_syllables.png    UMAP of syllable embeddings coloured by label, next to the same
                        projection of the raw spectrogram (the input-feature baseline)
  separability.png      kNN / linear-probe accuracy, macro-F1 and silhouette, encoder vs
                        spectrogram, plus per-label F1 of the encoder linear probe
  confusion_matrix.png  row-normalised confusion matrix of the encoder linear probe
  example_songs.png     a few songs: spectrogram, true labels, out-of-fold predicted labels,
                        and the frame embeddings projected to RGB (PCA)
  metrics.json, syllables.csv (labels, UMAP coords, out-of-fold predictions)

All scores are 5-fold cross-validated with folds grouped by song, so syllables of the same
recording never sit in both train and test.

Example:
  python visualize_results.py --run-dir logs/ssl_mae/mae_6birds_2026_12_01_07_14_42 \
      --bird RO --annotations /home/labs/yardenc/vak/data/RO/RO_annotation_RO_merged_2310.json \
      --n-songs 150
"""

import argparse
import json
import math
import os
from pathlib import Path

import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import ListedColormap
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, silhouette_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchaudio.transforms import Spectrogram, AmplitudeToDB

from data.birdsong_datasets import minmax_normalize
from data.windowing import encode_windows, window_frames, window_info
from device_utils import pick_device
from embed import load_encoder, add_window_args, out_tag

OTHER = 'other'


def find_audio(names, run_dir, cfg, bird):
    """basename -> wav path, from the run manifest first, then a glob under the data root."""
    m = pd.read_csv(run_dir / 'manifest.csv', usecols=['audio_file', 'bird'])
    paths = {os.path.basename(f): f for f in m.audio_file[m.bird == bird]}
    if not all(n in paths for n in names):
        root = Path(cfg['dataset']['data_root']) / bird
        for f in root.glob('**/wav/*.wav'):
            paths.setdefault(f.name, str(f))
    return paths


def select_songs(ann_paths, n_songs, seed, available=None):
    """Human-verified songs with segments; restricted to `available` file names (if given) before subsampling."""
    rows = []
    for p in ann_paths:
        for day, entries in json.load(open(p)).items():
            for e in entries:
                if e.get('human_verified') and e['segments']:
                    rows.append((e['file_name'], e['segments']))
    rows = list({name: segs for name, segs in rows}.items())  # dedupe by file name
    if available is not None:
        rows = [r for r in rows if r[0] in available]
    rows.sort()
    if n_songs and n_songs < len(rows):
        idx = np.random.default_rng(seed).choice(len(rows), n_songs, replace=False)
        rows = [rows[i] for i in sorted(idx)]
    return rows


def label_colors(labels):
    """Fixed colour per label, ordered by frequency (most frequent first); OTHER is gray."""
    base = list(plt.get_cmap('tab20').colors) + list(plt.get_cmap('tab20b').colors)
    order = [l for l in labels if l != OTHER]
    cols = {l: base[i % len(base)] for i, l in enumerate(order)}
    cols[OTHER] = (0.6, 0.6, 0.6)
    return cols


def cv_scores(X, y, groups, n_splits=5, seed=0):
    """Grouped-CV kNN and linear-probe scores; returns metrics and out-of-fold predictions."""
    gkf = GroupKFold(n_splits=min(n_splits, len(np.unique(groups))))
    models = {
        'knn': lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(5, metric='cosine')),
        'linear': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1)),
    }
    res, oof = {}, {}
    for name, mk in models.items():
        pred = np.empty(len(y), dtype=object)
        for tr, te in gkf.split(X, y, groups):
            pred[te] = mk().fit(X[tr], y[tr]).predict(X[te])
        oof[name] = pred
        res[f'{name}_acc'] = accuracy_score(y, pred)
        res[f'{name}_macro_f1'] = f1_score(y, pred, average='macro')
    Xs = StandardScaler().fit_transform(X)
    sub = np.random.default_rng(seed).choice(len(y), min(len(y), 10000), replace=False)
    res['silhouette'] = float(silhouette_score(Xs[sub], y[sub], metric='cosine'))
    return {k: float(v) for k, v in res.items()}, oof


def run_umap(X, seed):
    Xs = StandardScaler().fit_transform(X)
    if Xs.shape[1] > 50:
        Xs = PCA(50, random_state=seed).fit_transform(Xs)
    try:
        import umap
        return umap.UMAP(n_neighbors=15, min_dist=0.1, metric='cosine', random_state=seed).fit_transform(Xs), 'UMAP'
    except ImportError:
        from sklearn.manifold import TSNE
        print('umap-learn not installed, falling back to t-SNE (pip install umap-learn)')
        return TSNE(2, init='pca', random_state=seed).fit_transform(Xs), 't-SNE'


def scatter_labels(ax, Z, y, cols, order, title):
    for l in order:  # most frequent first, so rare labels are drawn on top and stay visible
        m = y == l
        ax.scatter(Z[m, 0], Z[m, 1], s=3, color=cols[l], alpha=0.6, linewidths=0, rasterized=True)
    for l in order:  # direct labels at each class median, so identity is not colour-only
        if l == OTHER:
            continue
        c = np.median(Z[y == l], axis=0)
        ax.text(*c, str(l), fontsize=7, ha='center', va='center', weight='bold',
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec=cols[l], lw=1, alpha=0.85))
    ax.set_title(title, fontsize=11)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def label_strip(ax, segs, T, frame_s, cols, name):
    ax.set_xlim(0, T * frame_s), ax.set_ylim(0, 1)
    for on, off, l in segs:
        ax.axvspan(on, off, color=cols.get(l, cols[OTHER]), lw=0)
        if off - on > 0.025:
            ax.text((on + off) / 2, 0.5, str(l), fontsize=6, ha='center', va='center')
    ax.set_yticks([]), ax.set_ylabel(name, rotation=0, ha='right', va='center', fontsize=8)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--checkpoint', default=None, help='default: the best_*.pt in --run-dir')
    p.add_argument('--bird', default='RO')
    p.add_argument('--annotations', nargs='+',
                   default=['/home/labs/yardenc/vak/data/RO/RO_annotation_RO_merged_2310.json'])
    p.add_argument('--n-songs', type=int, default=150, help='random subset of labelled songs; 0 = all')
    p.add_argument('--min-count', type=int, default=20, help=f'labels with fewer syllables become "{OTHER}"')
    p.add_argument('--exclude-labels', nargs='*', default=[], help='labels to drop entirely (e.g. noise)')
    p.add_argument('--holdout-only', action='store_true',
                   help="only songs not in the run manifest's train split (use for CosFace runs, which train on labels)")
    p.add_argument('--n-examples', type=int, default=3, help='songs shown in example_songs.png')
    p.add_argument('--out-dir', default=None)
    add_window_args(p)
    p.add_argument('--batch-windows', type=int, default=16)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='auto', type=pick_device,
                   help='auto (default): cuda if available, else mps, else cpu')
    a = p.parse_args()
    torch.set_num_threads(min(16, os.cpu_count()))

    run_dir = Path(a.run_dir)
    cfg = json.load(open(run_dir / 'config.json'))
    ckpt_path = Path(a.checkpoint) if a.checkpoint else next(run_dir.glob('best_*.pt'))
    encoder, ckpt_info = load_encoder(ckpt_path, cfg, a.device, a.features)
    sr, hop = cfg['sr'], cfg['hop_length']
    frame_s = hop / sr
    core, ctx = window_frames(cfg['sample_dur'], sr, hop, a.context_s, a.legacy_window)
    win = window_info(core, ctx, a.legacy_window, frame_s)
    step = ckpt_info.get('step', 'NA')
    out = Path(a.out_dir or run_dir / 'visualize' / f"{a.bird}_step{step}_n{a.n_songs or 'all'}{out_tag(a, cfg)}")
    out.mkdir(parents=True, exist_ok=True)

    all_songs = select_songs(a.annotations, 0, a.seed)
    paths = find_audio([n for n, _ in all_songs], run_dir, cfg, a.bird)
    missing = [n for n, _ in all_songs if n not in paths]
    if a.holdout_only:
        m = pd.read_csv(run_dir / 'manifest.csv', usecols=['audio_file', 'split'])
        train = {os.path.basename(f) for f in m.audio_file[m.split == 'train']}
        paths = {n: f for n, f in paths.items() if n not in train}
    songs = select_songs(a.annotations, a.n_songs, a.seed, available=paths)  # subsample only songs with audio
    print(f'checkpoint {ckpt_path} {ckpt_info} features={a.features}\n{len(songs)} labelled songs '
          f'({len(missing)} audio files not found) -> {out}  device={a.device}\nwindows {win}', flush=True)

    spec_fn = Spectrogram(n_fft=cfg['n_fft'], hop_length=hop, power=2).to(a.device)
    db_fn = AmplitudeToDB('power', top_db=80).to(a.device)
    excl = {str(l) for l in a.exclude_labels}
    rows, emb, base, keep = [], [], [], {}
    ex_idx = set(np.random.default_rng(a.seed + 1).choice(len(songs), min(a.n_examples, len(songs)), replace=False))
    with torch.no_grad():
        for si, (name, segs) in enumerate(songs):
            x, _ = librosa.load(paths[name], sr=sr, mono=True, res_type='soxr_vhq')
            s_db = db_fn(spec_fn(torch.from_numpy(x).to(a.device))[1:].unsqueeze(0))  # (1, F, T) dB
            s = minmax_normalize(s_db).squeeze(0).T.contiguous()  # (T, F) per song: baseline features and plots
            h = encode_windows(encoder, s_db.squeeze(0).T.contiguous(), core, ctx, a.batch_windows,
                               legacy=a.legacy_window)  # (T, D)
            kept = []
            for k, (on, off, label) in enumerate(s[:3] for s in segs):
                f0, f1 = math.floor(on / frame_s), min(math.ceil(off / frame_s) + 1, h.shape[0])
                if f1 <= f0 or str(label) in excl:
                    continue
                emb.append(h[f0:f1].mean(0).cpu().numpy())
                base.append(s[f0:f1].mean(0).cpu().numpy())
                rows.append(dict(song=name, song_idx=si, seg_idx=k, onset_s=on, offset_s=off, label=str(label)))
                kept.append(len(rows) - 1)
            if si in ex_idx:
                keep[si] = dict(name=name, spec=s.cpu().numpy(), h=h.cpu().numpy(), rows=kept)
            if (si + 1) % 25 == 0 or si + 1 == len(songs):
                print(f'{si + 1}/{len(songs)} songs, {len(rows)} syllables', flush=True)

    df = pd.DataFrame(rows)
    E, B = np.stack(emb).astype(np.float32), np.stack(base).astype(np.float32)
    counts = df.label.value_counts()
    rare = counts[counts < a.min_count].index
    df['label_raw'] = df.label
    df.loc[df.label.isin(rare), 'label'] = OTHER
    order = [l for l in df.label.value_counts().index if l != OTHER] + ([OTHER] if len(rare) else [])
    cols = label_colors(order)
    y, groups = df.label.to_numpy(), df.song_idx.to_numpy()
    print(f'{len(df)} syllables, {len(order)} classes '
          f'({len(rare)} rare labels -> "{OTHER}": {", ".join(map(str, rare))})', flush=True)

    # --- separability -----------------------------------------------------------------------------
    metrics, oof = {}, {}
    for key, X in (('encoder', E), ('spectrogram', B)):
        metrics[key], oof[key] = cv_scores(X, y, groups, seed=a.seed)
        print(key, {k: round(v, 3) for k, v in metrics[key].items()}, flush=True)
    df['pred_linear'], df['pred_knn'] = oof['encoder']['linear'], oof['encoder']['knn']

    # --- UMAP -------------------------------------------------------------------------------------
    ZE, method = run_umap(E, a.seed)
    ZB, _ = run_umap(B, a.seed)
    df['umap_x'], df['umap_y'] = ZE[:, 0], ZE[:, 1]
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.5))
    scatter_labels(axes[0], ZE, y, cols, order,
                   f'{cfg["task"]} encoder (step {step}) — kNN acc {metrics["encoder"]["knn_acc"]:.2f}')
    scatter_labels(axes[1], ZB, y, cols, order,
                   f'Spectrogram baseline — kNN acc {metrics["spectrogram"]["knn_acc"]:.2f}')
    handles = [plt.Line2D([], [], marker='o', ls='', color=cols[l], label=f'{l} (n={(y == l).sum()})') for l in order]
    fig.legend(handles=handles, loc='center right', fontsize=7, frameon=False, title='label', title_fontsize=8)
    fig.suptitle(f'{a.bird}: {method} of {len(df)} syllables from {df.song_idx.nunique()} songs', fontsize=13)
    fig.tight_layout(rect=(0, 0, 0.9, 0.96))
    fig.savefig(out / 'umap_syllables.png', dpi=150)
    plt.close(fig)

    # --- separability summary ---------------------------------------------------------------------
    names = ['knn_acc', 'knn_macro_f1', 'linear_acc', 'linear_macro_f1', 'silhouette']
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw=dict(width_ratios=[1, 1.8]))
    w = 0.38
    for j, (key, c) in enumerate((('encoder', '#2a6fdb'), ('spectrogram', '#9aa3ad'))):
        v = [metrics[key][n] for n in names]
        bars = ax0.bar(np.arange(len(names)) + (j - 0.5) * w, v, w * 0.92, color=c, label=key)
        ax0.bar_label(bars, fmt='%.2f', fontsize=7, padding=2)
    ax0.set_xticks(range(len(names)), [n.replace('_', '\n') for n in names], fontsize=8)
    ax0.axhline(0, color='k', lw=0.6)
    ax0.set_ylim(min(0, ax0.get_ylim()[0]), 1.05)
    ax0.legend(frameon=False, fontsize=8), ax0.set_title('Syllable-type separability (grouped 5-fold CV)', fontsize=10)
    f1e = f1_score(y, oof['encoder']['linear'], labels=order, average=None)
    f1b = f1_score(y, oof['spectrogram']['linear'], labels=order, average=None)
    x = np.arange(len(order))
    ax1.bar(x - w / 2, f1e, w * 0.92, color='#2a6fdb', label='encoder')
    ax1.bar(x + w / 2, f1b, w * 0.92, color='#9aa3ad', label='spectrogram')
    ax1.set_xticks(x, [f'{l}\n{(y == l).sum()}' for l in order], fontsize=7)
    ax1.set_ylim(0, 1.05), ax1.set_ylabel('F1 (linear probe)')
    ax1.set_title('Per-label F1 (x: label / #syllables)', fontsize=10), ax1.legend(frameon=False, fontsize=8)
    for ax in (ax0, ax1):
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', lw=0.4, alpha=0.4)
    fig.tight_layout()
    fig.savefig(out / 'separability.png', dpi=150)
    plt.close(fig)

    # --- confusion matrix -------------------------------------------------------------------------
    cm = confusion_matrix(y, oof['encoder']['linear'], labels=order).astype(float)
    cm /= cm.sum(1, keepdims=True).clip(1)
    fig, ax = plt.subplots(figsize=(0.32 * len(order) + 3, 0.32 * len(order) + 2.5))
    im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(order)), order, rotation=90, fontsize=7)
    ax.set_yticks(range(len(order)), order, fontsize=7)
    for i in range(len(order)):
        for j in range(len(order)):
            if cm[i, j] >= 0.1:
                ax.text(j, i, f'{cm[i, j]:.1f}'.lstrip('0'), ha='center', va='center', fontsize=5,
                        color='white' if cm[i, j] > 0.6 else 'black')
    ax.set_xlabel('predicted'), ax.set_ylabel('true')
    ax.set_title(f'Encoder linear probe (acc {metrics["encoder"]["linear_acc"]:.2f}), row-normalised', fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(out / 'confusion_matrix.png', dpi=150)
    plt.close(fig)

    # --- example songs ----------------------------------------------------------------------------
    if keep:
        fig, axes = plt.subplots(4 * len(keep), 1, figsize=(16, 3.6 * len(keep)),
                                 gridspec_kw=dict(height_ratios=[4, 0.6, 0.6, 1.2] * len(keep)))
        for n, (si, ex) in enumerate(sorted(keep.items())):
            ax_s, ax_t, ax_p, ax_e = axes[4 * n:4 * n + 4]
            T = ex['spec'].shape[0]
            dur = T * frame_s
            ax_s.imshow(ex['spec'].T, origin='lower', aspect='auto', cmap='magma',
                        extent=(0, dur, 0, sr / 2000))
            ax_s.set_ylabel('kHz', fontsize=8), ax_s.set_title(ex['name'], fontsize=9, loc='left')
            r = df.loc[ex['rows']]
            label_strip(ax_t, zip(r.onset_s, r.offset_s, r.label), T, frame_s, cols, 'true')
            label_strip(ax_p, zip(r.onset_s, r.offset_s, r.pred_linear), T, frame_s, cols, 'predicted')
            rgb = PCA(3, random_state=a.seed).fit_transform(ex['h'])
            rgb = (rgb - rgb.min(0)) / (np.ptp(rgb, 0) + 1e-9)
            ax_e.imshow(rgb[None], aspect='auto', extent=(0, dur, 0, 1))
            ax_e.set_yticks([]), ax_e.set_ylabel('embedding\n(PCA→RGB)', rotation=0, ha='right', va='center', fontsize=8)
            for ax in (ax_s, ax_t, ax_p):
                ax.set_xticks([])
            ax_e.set_xlabel('time (s)', fontsize=8)
        fig.tight_layout(h_pad=0.3)
        fig.savefig(out / 'example_songs.png', dpi=130)
        plt.close(fig)

    df.drop(columns='song_idx').to_csv(out / 'syllables.csv', index=False)
    json.dump(dict(checkpoint=str(ckpt_path), **ckpt_info, features=a.features, window=win, bird=a.bird,
                   annotations=a.annotations,
                   n_songs=int(df.song_idx.nunique()), n_syllables=len(df), classes=order,
                   rare_labels=list(map(str, rare)), missing_audio=missing, projection=method,
                   metrics=metrics), open(out / 'metrics.json', 'w'), indent=2)
    print(f'done -> {out}', flush=True)


if __name__ == '__main__':
    main()
