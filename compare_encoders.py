"""Compare stage-1 encoders (MAE, DAE, ...) on every annotated bird: syllable UMAPs coloured by label + probe scores.

    python compare_encoders.py --runs MAE=logs/ssl_mae/<run> DAE=logs/ssl_dae/<run> --out-dir reports/dae_vs_mae

For each bird, --n-songs annotated songs (random, --seed) are embedded by every run exactly the way head_label.py does
(head_label.load_run_encoder / iter_songs: same frame grid, windowing, preprocessing; DAE runs through
dae/encoder.py). Every annotated syllable is pooled over its gold frames (zero_shot_label.gold_frames) in two ways:
  mean    the mean frame embedding (what head_label uses)
  stats   [mean, std, mean of each third of the syllable, log duration]: keeps the syllable's time course
The raw input is a baseline: the mean of this repo's per-song min-max dB spectrogram over the syllable (256-D).

Scores, 5-fold cross-validated with folds grouped by song (a song's syllables are never in train and test at once),
on labels with at least --min-count syllables:
  linear  logistic regression on standardised, L2-normalised features (head_label's head)
  knn     15-nearest-neighbour vote, cosine distance on standardised features

Outputs in --out-dir:
  umap_by_bird.png        rows = birds, columns = spectrogram + every run: UMAP of the syllables coloured by label
  umap_<bird>.png         the same row, larger, with a legend
  probe_scores.png        linear / kNN accuracy and macro-F1 per bird and encoder (held-out birds marked)
  pooling.png             mean vs stats pooling, linear accuracy per bird and encoder
  scores.csv              every score; emb/<bird>__<name>.npz the pooled embeddings (re-runs reuse them)
Birds with more than --max-syllables syllables are scored on a random subset of them.
"""

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

D = '/home/labs/yardenc/vak/data'
MAE_MANIFEST = REPO / 'logs/ssl_mae/mae_patch_8birds_2026_12_08_04_10_42/manifest.csv'
# bird -> annotation JSON (the head / visualisation files used so far). llb3's annotated 2018 songs have no audio.
BIRD_ANN = {
    'RO': f'{D}/RO/RO_annotation_RO_nadave_haya_merged_07122026.json',
    'LR06': f'{D}/LR06/LR06_annotation_LR06_Ofek_oct26.json',
    'LY10RB': f'{D}/LY10RB/LY10RB_annotation_manual_annotation_merged_0712.json',
    'lbrk219': f'{D}/lbrk219/LBRK219RT_annotation_nitzan_jun_2026.json',
    'lb4483': f'{D}/lb4483/lb4483_annotation.json',
    'llb11': str(REPO / 'annotations/llb11_annotation.json'),
    'llb16': str(REPO / 'annotations/llb16_annotation.json'),
    'rb4459': str(REPO / 'annotations/rb4459_annotation_Mar_2020_Vika.json'),
    'lb4444': str(REPO / 'annotations/lb4444_annotation_June_2019_Vika.json'),
    'lb9rb16': f'{D}/lb9rb16/lb9rb16_annotation.json',
}
IGNORE_LABEL_ABOVE = 996  # head_label: integer labels 997-999 are not syllable types


def read_annotations(path):
    """{file_name: [(on, off, label), ...]} from a lab annotation JSON ({day: [entry]}), skipping malformed segments."""
    songs = {}
    for entries in json.load(open(path)).values():
        if not isinstance(entries, list):
            continue
        for e in entries:
            if not isinstance(e, dict) or not isinstance(e.get('segments'), list):
                continue
            segs = []
            for s in e['segments']:
                try:
                    on, off, lab = float(s[0]), float(s[1]), str(s[2])
                except (TypeError, ValueError, IndexError):
                    continue
                if off > on and not (lab.lstrip('-').isdigit() and int(lab) > IGNORE_LABEL_ABOVE):
                    segs.append((on, off, lab))
            if segs:
                songs[e['file_name']] = segs
    return songs


def find_audio(bird, names):
    """{file_name: path}: the MAE manifest first, then a walk of <data>/<bird> (no ._ files, no no_song folders)."""
    out = {}
    if MAE_MANIFEST.exists():
        m = pd.read_csv(MAE_MANIFEST, usecols=['audio_file'])
        for p in m['audio_file']:
            n = os.path.basename(p)
            if n in names and os.path.exists(p):
                out.setdefault(n, p)
    if len(out) < len(names):
        for root, dirs, files in os.walk(Path(D) / bird):
            dirs[:] = [d for d in dirs if not d.startswith('._') and 'no_song' not in d]
            for f in files:
                if f in names and not f.startswith('._'):
                    out.setdefault(f, os.path.join(root, f))
    return out


def pretrain_birds(run_dir):
    """Birds in a run's SSL manifest (or the manifest its DAE cache came from)."""
    run_dir = Path(run_dir)
    for p in (run_dir / 'cache_info' / 'index.csv', run_dir / 'manifest.csv'):
        if p.exists():
            return set(pd.read_csv(p, usecols=['bird'])['bird'])
    return set()


def pool_stats(h, f0, f1):
    """[mean, std, mean of thirds 1-3, log duration] of frames f0:f1 of h (T, D)."""
    x = h[f0:f1]
    n = len(x)
    cuts = np.linspace(0, n, 4).round().astype(int)
    thirds = [x[cuts[k]:max(cuts[k + 1], cuts[k] + 1)].mean(0) for k in range(3)]
    return np.concatenate([x.mean(0), x.std(0), *thirds, [np.log(n)]]).astype(np.float32)


def embed_bird(name, run_dir, bird, songs, paths, a, cache):
    """Pooled syllable embeddings of one run for one bird (cached in emb/<bird>__<name>.npz)."""
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        return {k: (z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k]) for k in z.files}
    import head_label as hl
    from zero_shot_label import gold_frames
    E = hl.load_run_encoder(run_dir, None, 'encoder', None, False, a.device, a.threads)
    names = list(songs)
    rows = {'mean': [], 'stats': [], 'spec': [], 'label': [], 'song': [], 'dur_s': []}
    t0 = time.time()
    for n, (i, h, s) in enumerate(hl.iter_songs(E, [paths[k] for k in names], a.num_workers, a.batch_windows), 1):
        T = h.shape[0]
        for f0, f1, lab, on, off in gold_frames(songs[names[i]], E.frame_s, T):
            rows['mean'].append(h[f0:f1].mean(0))
            rows['stats'].append(pool_stats(h, f0, f1))
            rows['spec'].append(s[f0:f1].mean(0))
            rows['label'].append(lab)
            rows['song'].append(i)
            rows['dur_s'].append(off - on)
        if n % 50 == 0:
            print(f'  {bird} {name}: {n}/{len(names)} songs, {len(rows["label"])} syllables, '
                  f'{(time.time() - t0) / 60:.1f} min', flush=True)
    out = {k: (np.asarray(v, dtype=np.float32) if k in ('mean', 'stats', 'spec', 'dur_s') else np.asarray(v))
           for k, v in rows.items()}
    out['label'] = out['label'].astype(str)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **{k: (v.astype(np.float16) if k in ('mean', 'stats', 'spec') else v)  # halves the disk use
                       for k, v in out.items()})
    return out


def cv_scores(X, y, groups, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import GroupKFold
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import Normalizer, StandardScaler

    models = {'linear': lambda: make_pipeline(StandardScaler(), Normalizer(),
                                              LogisticRegression(C=1.0, max_iter=3000)),
              'knn': lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(15, metric='cosine'))}
    n_splits = min(5, len(np.unique(groups)))
    out = {}
    for m, make in models.items():
        pred = np.empty(len(y), dtype=object)
        for tr, te in GroupKFold(n_splits).split(X, y, groups):
            pred[te] = make().fit(X[tr], y[tr]).predict(X[te])
        out[f'{m}_acc'] = float(accuracy_score(y, pred.astype(str)))
        out[f'{m}_macro_f1'] = float(f1_score(y, pred.astype(str), average='macro'))
    return out


def run_umap(X, seed):
    import umap
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    X = StandardScaler().fit_transform(X)
    if X.shape[1] > 50:
        X = PCA(50, random_state=seed).fit_transform(X)
    return umap.UMAP(n_neighbors=15, min_dist=0.1, metric='cosine', random_state=seed).fit_transform(X)


def label_palette(labels):
    """Most frequent labels first; up to 40 distinct colours, the rest grey."""
    import matplotlib.pyplot as plt
    cols = list(plt.get_cmap('tab20').colors) + list(plt.get_cmap('tab20b').colors)
    order = [l for l, _ in Counter(labels).most_common()]
    return {l: (cols[k] if k < len(cols) else (0.7, 0.7, 0.7)) for k, l in enumerate(order)}, order


def scatter(ax, Z, y, pal, title, s=2, names=False, fontsize=6.5):
    """names: print each label at its most central point (the point nearest the label's median), so a label can be
    found without matching colours."""
    import matplotlib.patheffects as pe
    order = np.random.default_rng(0).permutation(len(y))
    ax.scatter(Z[order, 0], Z[order, 1], c=[pal[l] for l in y[order]], s=s, linewidths=0, alpha=0.8,
               rasterized=True)
    if names:
        for l in pal:
            P = Z[y == l]
            if len(P):
                c = P[np.argmin(((P - np.median(P, 0)) ** 2).sum(1))]
                ax.text(c[0], c[1], l, fontsize=fontsize, ha='center', va='center', color='#191919',
                        path_effects=[pe.withStroke(linewidth=2, foreground='white')])
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]), ax.set_yticks([])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', nargs='+', required=True, help='NAME=run_dir, in plot order')
    p.add_argument('--birds', nargs='*', default=list(BIRD_ANN))
    p.add_argument('--n-songs', type=int, default=150)
    p.add_argument('--min-count', type=int, default=10, help='labels with fewer syllables are left out')
    p.add_argument('--max-syllables', type=int, default=20000, help='syllables scored per bird (random subset)')
    p.add_argument('--umap-max', type=int, default=8000, help='syllables per UMAP panel (random subset)')
    p.add_argument('--out-dir', required=True)
    p.add_argument('--device', default=None)
    p.add_argument('--threads', type=int, default=None)
    p.add_argument('--num-workers', type=int, default=2)
    p.add_argument('--batch-windows', type=int, default=64)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args(argv)
    if a.device is None:
        from device_utils import pick_device
        a.device = pick_device('auto')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    runs = [r.split('=', 1) for r in a.runs]
    out = Path(a.out_dir)
    (out / 'emb').mkdir(parents=True, exist_ok=True)
    pre = {name: pretrain_birds(d) for name, d in runs}
    json.dump({'runs': dict(runs), 'args': vars(a), 'pretrain_birds': {k: sorted(v) for k, v in pre.items()}},
              open(out / 'compare_config.json', 'w'), indent=2)

    data, scores = {}, []
    for bird in a.birds:
        songs = read_annotations(BIRD_ANN[bird])
        paths = find_audio(bird, set(songs))
        names = sorted(n for n in songs if n in paths)
        rng = np.random.default_rng(a.seed)
        if a.n_songs and len(names) > a.n_songs:
            names = sorted(rng.choice(names, a.n_songs, replace=False))
        print(f'\n=== {bird}: {len(songs)} annotated songs, {len(paths)} with audio, using {len(names)}', flush=True)
        if len(names) < 5:
            print(f'[WARN] {bird}: too few songs, skipped', flush=True)
            continue
        sub = {n: songs[n] for n in names}
        embs = {name: embed_bird(name, d, bird, sub, paths, a, out / 'emb' / f'{bird}__{name}.npz') for name, d in runs}
        ref = embs[runs[0][0]]
        for name, e in embs.items():  # same songs, same gold frames -> identical syllable lists
            assert (e['label'] == ref['label']).all() and (e['song'] == ref['song']).all(), (bird, name)
        y, groups = ref['label'], ref['song']
        cnt = Counter(y)
        keep = np.array([cnt[l] >= a.min_count for l in y])
        if keep.sum() > a.max_syllables:  # uniform subsample of the syllables (folds stay grouped by song)
            sel = np.random.default_rng(a.seed).choice(np.flatnonzero(keep), a.max_syllables, replace=False)
            keep = np.zeros(len(y), bool)
            keep[sel] = True
        feats = {'spectrogram': {'mean': ref['spec']}}
        for name, e in embs.items():
            feats[name] = {'mean': e['mean'], 'stats': e['stats']}
        data[bird] = dict(y=y, keep=keep, feats=feats)
        n_lab = len({l for l in y[keep]})
        for enc, fs in feats.items():
            for pool, X in fs.items():
                t0 = time.time()
                sc = cv_scores(X[keep], y[keep], groups[keep], a.seed)
                held = all(bird not in pre[n] for n, _ in runs) if pre else None
                scores.append({'bird': bird, 'encoder': enc, 'pool': pool, 'dim': X.shape[1],
                               'n_songs': len(names), 'n_syllables': int(keep.sum()), 'n_labels': n_lab,
                               'held_out_bird': held, **sc})
                print(f'  {enc:12s} {pool:5s} dim {X.shape[1]:4d}  linear acc {sc["linear_acc"]:.3f} '
                      f'f1 {sc["linear_macro_f1"]:.3f} | knn acc {sc["knn_acc"]:.3f} f1 {sc["knn_macro_f1"]:.3f} '
                      f'({time.time() - t0:.0f} s)', flush=True)
        pd.DataFrame(scores).to_csv(out / 'scores.csv', index=False)

    df = pd.DataFrame(scores)
    encs = ['spectrogram'] + [n for n, _ in runs]
    birds = [b for b in a.birds if b in data]

    # ---------------------------------------------------------------------------------------------- UMAP panels
    fig_all, axs_all = plt.subplots(len(birds), len(encs), figsize=(3.4 * len(encs), 3.2 * len(birds)), squeeze=False)
    for r, bird in enumerate(birds):
        d = data[bird]
        idx = np.flatnonzero(d['keep'])
        if len(idx) > a.umap_max:
            idx = np.sort(np.random.default_rng(a.seed).choice(idx, a.umap_max, replace=False))
        y = d['y'][idx]
        pal, order = label_palette(y)
        fig, axs = plt.subplots(1, len(encs), figsize=(4.6 * len(encs) + 1.6, 4.6), squeeze=False)
        for c, enc in enumerate(encs):
            Z = run_umap(d['feats'][enc]['mean'][idx], a.seed)
            s = df[(df.bird == bird) & (df.encoder == enc) & (df.pool == 'mean')].iloc[0]
            t = f'{enc}  lin {s.linear_acc:.2f}  kNN {s.knn_acc:.2f}'
            scatter(axs[0, c], Z, y, pal, t, s=3, names=True)
            scatter(axs_all[r, c], Z, y, pal, (f'{bird}\n' if c == 0 else '') + t, names=True, fontsize=5)
        held = df[df.bird == bird].held_out_bird.iloc[0]
        tag = ' (in no pretraining set)' if held else ''
        fig.suptitle(f'{bird}{tag}: {len(y)} syllables of {int(df[df.bird == bird].n_songs.iloc[0])} songs, '
                     f'{len(order)} labels; colour and text = annotated label', fontsize=10)
        handles = [plt.Line2D([], [], marker='o', ls='', color=pal[l], label=l) for l in order[:40]]
        fig.legend(handles=handles, loc='center right', fontsize=7, ncol=2 if len(handles) > 20 else 1,
                   title='label', title_fontsize=8, markerscale=1.2)
        fig.tight_layout(rect=(0, 0, 1 - 1.5 / fig.get_size_inches()[0], 0.94))
        fig.savefig(out / f'umap_{bird}.png', dpi=130)
        plt.close(fig)
        print(f'wrote umap_{bird}.png', flush=True)
    fig_all.suptitle('Syllable UMAPs per bird (mean-pooled encoder output; colour = annotated label)', fontsize=12)
    fig_all.tight_layout(rect=(0, 0, 1, 0.985))
    fig_all.savefig(out / 'umap_by_bird.png', dpi=110)
    plt.close(fig_all)

    # ---------------------------------------------------------------------------------------------- probe scores
    # dot plots, not bars: the scores sit in 0.6-1.0, and a bar whose axis does not start at 0 misstates the ratio
    run_cols = iter(['#257de0', '#f47230', '#00b894'])  # palette slots 1-3; the spectrogram baseline in grey
    col = {e: ('#9c9c9c' if e == 'spectrogram' else next(run_cols)) for e in encs}
    m = df[df.pool == 'mean']
    x = np.arange(len(birds))
    labels = [f'{b}*' if m[m.bird == b].held_out_bird.iloc[0] else b for b in birds]

    def dots(ax, series, title):
        """series: [(name, values per bird, colour, filled)]; one column per bird, a thin line spanning its dots."""
        V = np.array([v for _, v, _, _ in series])
        off = (np.arange(len(series)) - (len(series) - 1) / 2) * min(0.12, 0.6 / len(series))  # side by side
        for i in range(len(birds)):
            ax.plot(i + off, V[:, i], color='#c2c2c2', lw=1.5, zorder=1)
        for k, (name, v, c, filled) in enumerate(series):
            ax.scatter(x + off[k], v, s=55, color=c if filled else 'white', edgecolor=c if not filled else 'white',
                       linewidth=1.8 if not filled else 1.5, zorder=2, label=name)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(max(0, np.floor(V.min() * 20) / 20 - 0.02), 1.005)
        ax.grid(axis='x', visible=False)
        ax.grid(axis='y', color='#e7e7e7')
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)

    fig, axs = plt.subplots(2, 2, figsize=(max(10, 0.75 * len(birds) + 4), 8), sharex=True)
    for ax, metric in zip(axs.flat, ['linear_acc', 'knn_acc', 'linear_macro_f1', 'knn_macro_f1']):
        dots(ax, [(enc, [m[(m.bird == b) & (m.encoder == enc)][metric].iloc[0] for b in birds], col[enc], True)
                  for enc in encs], metric.replace('_', ' '))
    for ax in axs[1]:
        ax.set_xticks(x, labels, rotation=30)
    axs[0, 0].legend(fontsize=8, ncol=len(encs), loc='lower left')
    fig.suptitle('Syllable-type probes per bird (5-fold CV grouped by song; mean pooling). * = bird in no '
                 'pretraining set', fontsize=10)
    fig.tight_layout()
    fig.savefig(out / 'probe_scores.png', dpi=130)
    plt.close(fig)

    # ---------------------------------------------------------------------------------------------- pooling
    runs_only = [n for n, _ in runs]
    fig, ax = plt.subplots(figsize=(max(8, 0.75 * len(birds) + 3), 4.2))
    dots(ax, [(f'{enc} {pool}', [df[(df.bird == b) & (df.encoder == enc) & (df.pool == pool)].linear_acc.iloc[0]
                                 for b in birds], col[enc], pool == 'stats')
              for enc in runs_only for pool in ('mean', 'stats')],
         'Linear-probe accuracy: mean pooling (hollow) vs stats pooling (filled: mean, std, thirds, log duration)')
    ax.set_xticks(x, labels, rotation=30)
    ax.legend(fontsize=8, ncol=len(runs_only) * 2, loc='lower left')
    fig.tight_layout()
    fig.savefig(out / 'pooling.png', dpi=130)
    plt.close(fig)

    summ = df.groupby(['encoder', 'pool'])[['linear_acc', 'linear_macro_f1', 'knn_acc', 'knn_macro_f1']].mean()
    print('\nmean over birds\n' + summ.round(4).to_string(), flush=True)
    summ.to_csv(out / 'scores_mean_over_birds.csv')
    print(f'\nwrote {out}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
