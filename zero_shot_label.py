"""Zero-shot syllable labelling of a bird with no labels: segment -> embed -> cluster (DBSCAN) -> labels.

Pipeline (no labels are used to produce the clusters):
  1. segment every song into syllables with an energy threshold on the spectrogram
     (or, for the evaluation songs only, the annotated segments with --oracle-segments)
  2. embed each syllable as the mean of the encoder's frame embeddings (same preprocessing and windowing as
     embed.py: data/windowing.py, per-window min-max; --legacy-window for the old per-song windowing;
     --features projector for a CosFace projector output)
  3. L2-normalise -> PCA(50) -> UMAP(--reduce-dim) -> DBSCAN (eps picked at the knee of the
     k-distance curve unless --eps is given) or HDBSCAN; cluster ids are ordered by size (0 = largest)

Quality check on a few labelled songs (--eval-annotations, --n-eval-songs). They are clustered together with
the rest, blind to their labels. Each annotated syllable gets the cluster covering most of its frames
("silence" if the segmenter missed it), and clusters are assigned to the given labels:
  majority   each cluster -> the label most of its syllables carry (many clusters may share a label);
             accuracy is cross-fitted: the map is learned on half the eval songs and scored on the other half
  hungarian  one-to-one cluster <-> label matching
plus ARI, NMI, homogeneity, completeness, V-measure and, for the energy segmenter, frame-level
syllable/silence precision, recall and F1 against the annotation.

Outputs in --out-dir (default <run-dir>/zero_shot/<bird>_<method>):
  syllables.csv          every syllable: song, onset/offset, cluster, mapped_label, umap_x/y
  zero_shot_clusters.json  lab annotation format, label = cluster id ("noise" for DBSCAN outliers)
  zero_shot_mapped.json    same with the majority-mapped labels (only with --eval-annotations)
  eval_syllables.csv     annotated syllables with true label, cluster, cross-fitted predicted label
  cluster_map.csv        cluster -> size, majority label, purity
  metrics.json, umap_clusters.png, contingency.png

Example (llb11 is a canary neither the MAE nor the CosFace run saw):
  python zero_shot_label.py --run-dir logs/cosface/cosface_4birds_2026_12_04_19_00_52 --bird llb11 \\
      --audio-glob '/home/labs/yardenc/vak/data/llb11/*.wav' --max-songs 300 \\
      --eval-annotations annotations/llb11_annotation.json --n-eval-songs 20
"""

import argparse
import glob
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from sklearn import metrics as skm
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from torchaudio.transforms import Spectrogram, AmplitudeToDB

from csv_to_annotation_json import DATE
from data.birdsong_datasets import minmax_normalize
from data.silence import ENVELOPES, band_envelope
from data.windowing import encode_windows, window_frames, window_info
from embed import load_encoder, add_window_args, out_tag

NOISE, SILENCE = -1, -2  # DBSCAN outlier / annotated syllable not covered by any detected segment


# ----------------------------------------------------------------------------------------------- segmentation

def energy_segments(spec, sr, n_fft, frame_s, band_hz=(1000, 10000), alpha=0.3, smooth_ms=4.0,
                    min_dur_ms=8.0, min_gap_ms=4.0, envelope='mean', topk=6, alpha_low=None):
    """spec: (T, F) normalised dB spectrogram without DC. Returns [(f0, f1)] frame ranges, f1 exclusive.
    The band is reduced to a loudness envelope per frame (data/silence.band_envelope: 'mean' of all its bins, or
    'topk' = mean of its topk loudest bins, which does not dilute tonal syllables), smoothed over smooth_ms and
    thresholded at floor + alpha (peak - floor), floor / peak = its 20 % / 99.5 % quantiles over the song.
    alpha_low (hysteresis, None = off): a segment is a run above floor + alpha_low (peak - floor) that reaches the
    alpha threshold somewhere, so it starts on a clear onset and is not cut where the syllable dips in between.
    Then runs closer than min_gap_ms are merged and runs shorter than min_dur_ms dropped."""
    hz = sr / n_fft
    lo, hi = max(int(band_hz[0] / hz) - 1, 0), min(int(band_hz[1] / hz) - 1, spec.shape[1])
    env = band_envelope(spec[:, lo:hi], envelope, topk)
    k = max(1, int(round(smooth_ms / 1000 / frame_s)))
    env = np.convolve(env, np.ones(k) / k, mode='same')
    floor, peak = np.quantile(env, 0.2), np.quantile(env, 0.995)
    high = env > floor + alpha * (peak - floor)
    on = high if alpha_low is None else env > floor + min(alpha_low, alpha) * (peak - floor)
    d = np.diff(np.r_[0, on.astype(np.int8), 0])
    segs = [(s, e) for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if high[s:e].any()]
    gap, dur = min_gap_ms / 1000 / frame_s, min_dur_ms / 1000 / frame_s
    merged = []
    for s, e in segs:
        if merged and s - merged[-1][1] < gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return [(int(s), int(e)) for s, e in merged if e - s >= dur]


def embed_song(x, encoder, spec_fn, db_fn, core, ctx, batch_windows=64, legacy=False):
    """x: 1-D float waveform tensor on the device. Returns (h (T, D) tensor of frame embeddings, s (T, F) numpy
    per-song min-max dB spectrogram for energy_segments). Shared with head_label.py."""
    s_db = db_fn(spec_fn(x)[1:].unsqueeze(0))  # (1, F, T) dB
    s = minmax_normalize(s_db).squeeze(0).T.contiguous()  # (T, F) per song, for the energy segmenter
    if getattr(encoder, 'wave_input', False):  # DAE / SongMAE (dae/, songmae/encoder.py): own spectrogram, codes on this grid
        h = encoder.embed_wave(x, s.shape[0])
    else:
        h = encode_windows(encoder, s_db.squeeze(0).T.contiguous(), core, ctx, batch_windows, legacy=legacy)  # (T, D)
    return h, s.cpu().numpy()


def gold_frames(segs, frame_s, T):
    out = []
    for on, off, label in (s[:3] for s in segs):
        f0, f1 = math.floor(on / frame_s), min(math.ceil(off / frame_s) + 1, T)
        if f1 > f0:
            out.append((f0, f1, str(label), on, off))
    return out


# ------------------------------------------------------------------------------------------------- clustering

def knee_eps(Z, k):
    """eps at the knee of the sorted k-th nearest neighbour distance curve (max distance below the chord)."""
    d = np.sort(NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)[0][:, -1])
    x = np.linspace(0, 1, len(d))
    y = (d - d[0]) / (d[-1] - d[0] + 1e-12)
    return float(d[np.argmax(x - y)])


def reduce(X, a):
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    if X.shape[1] > 50:
        X = PCA(50, random_state=a.seed).fit_transform(X)
    if a.reduce == 'pca':
        return PCA(min(a.reduce_dim, X.shape[1]), random_state=a.seed).fit_transform(X), X
    if a.reduce == 'umap':
        import umap
        Z = umap.UMAP(n_components=a.reduce_dim, n_neighbors=a.umap_neighbors, min_dist=0.0, metric='cosine',
                      random_state=a.seed).fit_transform(X)
        return Z, X
    return X, X


def cluster(Z, a):
    info = {}
    if a.method == 'dbscan':
        eps = a.eps if a.eps else knee_eps(Z, a.min_samples)
        info['eps'] = eps
        labels = DBSCAN(eps=eps, min_samples=a.min_samples).fit_predict(Z)
    else:
        labels = HDBSCAN(min_cluster_size=a.min_cluster_size, min_samples=a.min_samples).fit_predict(Z)
    info['noise_frac_raw'] = float((labels == NOISE).mean())
    if a.assign_noise and (labels != NOISE).any() and (labels == NOISE).any():
        nn = NearestNeighbors(n_neighbors=1).fit(Z[labels != NOISE])
        labels[labels == NOISE] = labels[labels != NOISE][nn.kneighbors(Z[labels == NOISE])[1][:, 0]]
    ids = [c for c, _ in Counter(labels[labels != NOISE]).most_common()]  # relabel by size, 0 = largest
    remap = {c: i for i, c in enumerate(ids)}
    return np.array([remap.get(c, NOISE) for c in labels]), info


# ------------------------------------------------------------------------------------------------- evaluation

def majority_map(y_true, y_pred):
    by = defaultdict(Counter)
    for t, p in zip(y_true, y_pred):
        if p >= 0:
            by[p][t] += 1
    return {p: c.most_common(1)[0][0] for p, c in by.items()}


def apply_map(m, y_pred):
    return np.array([m.get(p, '?') if p >= 0 else '?' for p in y_pred], dtype=object)


def evaluate(ev, seg_pr):
    y, p, song = ev.true.to_numpy(), ev.cluster.to_numpy(), ev.song.to_numpy()
    res = dict(n_syllables=len(ev), n_songs=int(ev.song.nunique()), n_labels=int(ev.true.nunique()),
               missed_frac=float((p == SILENCE).mean()), noise_frac=float((p == NOISE).mean()))
    res.update(ari=skm.adjusted_rand_score(y, p), nmi=skm.normalized_mutual_info_score(y, p),
               homogeneity=skm.homogeneity_score(y, p), completeness=skm.completeness_score(y, p),
               v_measure=skm.v_measure_score(y, p))
    res['acc_majority_insample'] = float((apply_map(majority_map(y, p), p) == y).mean())

    # cross-fitted majority mapping: learn the cluster->label map on one half of the songs, score the other
    songs = np.array(sorted(set(song)))
    rng = np.random.default_rng(0)
    rng.shuffle(songs)
    fold = np.isin(song, songs[: len(songs) // 2])
    cv = np.empty(len(y), dtype=object)
    for tr in (fold, ~fold):
        cv[~tr] = apply_map(majority_map(y[tr], p[tr]), p[~tr]) if tr.any() else '?'
    res['acc_majority_cv'] = float((cv == y).mean())
    res['macro_f1_majority_cv'] = float(skm.f1_score(y, cv.astype(str), average='macro',
                                                     labels=sorted(set(y))))

    # one-to-one matching
    labels, clusters = sorted(set(y)), sorted(set(p[p >= 0]))
    C = np.array([[np.sum((y == l) & (p == c)) for c in clusters] for l in labels])
    r, c = linear_sum_assignment(-C) if C.size else ([], [])
    res['acc_hungarian'] = float(C[r, c].sum() / len(y)) if len(y) else float('nan')
    res.update(seg_pr)
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in res.items()}, cv


# --------------------------------------------------------------------------------------------------- plotting

def palette(n):
    base = list(plt.get_cmap('tab20').colors) + list(plt.get_cmap('tab20b').colors) + \
        list(plt.get_cmap('tab20c').colors)
    return [base[i % len(base)] for i in range(n)]


def plot_umap(df, out, title):
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.5))
    ax = axes[0]
    noise = df.cluster < 0
    ax.scatter(df.umap_x[noise], df.umap_y[noise], s=2, c='#c8c8c8', lw=0, rasterized=True)
    cl = sorted(df.cluster[~noise].unique())
    cols = palette(len(cl))
    for c, col in zip(cl, cols):
        m = df.cluster == c
        ax.scatter(df.umap_x[m], df.umap_y[m], s=2, color=col, lw=0, alpha=0.7, rasterized=True)
        ax.text(*np.median(df.loc[m, ['umap_x', 'umap_y']], 0), str(c), fontsize=6, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.1', fc='white', ec=col, lw=0.8, alpha=0.8))
    ax.set_title(f'{len(cl)} clusters (gray: noise {noise.mean():.0%})', fontsize=11)
    ax = axes[1]
    lab = df.eval_label.fillna('')
    ax.scatter(df.umap_x[lab == ''], df.umap_y[lab == ''], s=1, c='#e4e4e4', lw=0, rasterized=True)
    order = [l for l in lab[lab != ''].value_counts().index]
    for l, col in zip(order, palette(len(order))):
        m = lab == l
        ax.scatter(df.umap_x[m], df.umap_y[m], s=4, color=col, lw=0, alpha=0.8, rasterized=True)
        ax.text(*np.median(df.loc[m, ['umap_x', 'umap_y']], 0), l, fontsize=7, ha='center', va='center',
                weight='bold', bbox=dict(boxstyle='round,pad=0.12', fc='white', ec=col, lw=1, alpha=0.85))
    ax.set_title('annotated eval songs, coloured by the given label', fontsize=11)
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_contingency(ev, cmap, out, title):
    labels = list(ev.true.value_counts().index)
    rank = {l: i for i, l in enumerate(labels)}
    clusters = sorted(set(ev.cluster[ev.cluster >= 0]), key=lambda c: (rank.get(cmap.get(c), 1e9), c))
    cols = clusters + [NOISE, SILENCE]
    M = np.array([[np.sum((ev.true == l) & (ev.cluster == c)) for c in cols] for l in labels], float)
    M /= M.sum(1, keepdims=True).clip(1)
    fig, ax = plt.subplots(figsize=(0.22 * len(cols) + 3, 0.28 * len(labels) + 2.5))
    im = ax.imshow(M, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(len(cols)), [str(c) for c in clusters] + ['noise', 'missed'], rotation=90, fontsize=6)
    ax.set_yticks(range(len(labels)), [f'{l} ({(ev.true == l).sum()})' for l in labels], fontsize=7)
    ax.set_xlabel('cluster (ordered by the label it maps to)'), ax.set_ylabel('given label (n)')
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.03, label='fraction of the label')
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def write_json(df, col, path):
    out = defaultdict(list)
    for song, g in df.groupby('song', sort=True):
        m = DATE.search(song)
        out[f'{m[1]}-{m[2]}-{m[3]}' if m else 'unknown'].append(dict(
            file_name=song, human_verified=False,
            segments=[[float(a), float(b), str(c)] for a, b, c in zip(g.onset_s, g.offset_s, g[col])]))
    json.dump(dict(sorted(out.items())), open(path, 'w'))


# ------------------------------------------------------------------------------------------------------- main

def _pick_device(d):
    from device_utils import pick_device
    return pick_device(d)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', required=True, help='run with config.json and the encoder checkpoint')
    p.add_argument('--checkpoint', default=None, help='default: the best_*.pt in --run-dir')
    p.add_argument('--bird', required=True)
    p.add_argument('--audio-glob', required=True, help="quoted glob of the bird's wavs (recursive ** allowed)")
    p.add_argument('--max-songs', type=int, default=300, help='unlabelled songs clustered with the eval songs; 0=all')
    p.add_argument('--eval-annotations', nargs='*', default=[], help='annotation JSON(s) for the quality check')
    p.add_argument('--n-eval-songs', type=int, default=20)
    p.add_argument('--oracle-segments', action='store_true',
                   help='use the annotated segments for the eval songs (isolates clustering from segmentation)')
    g = p.add_argument_group('energy segmentation')
    g.add_argument('--band-hz', type=float, nargs=2, default=(1000, 10000))
    g.add_argument('--alpha', type=float, default=0.3, help='threshold between noise floor (0) and peak (1)')
    g.add_argument('--alpha-low', type=float, default=None,
                   help='hysteresis: a segment continues while above this threshold (default: off)')
    g.add_argument('--envelope', choices=ENVELOPES, default='mean',
                   help="loudness per frame: mean of the band's bins, or mean of its --topk loudest (tonal syllables)")
    g.add_argument('--topk', type=int, default=6)
    g.add_argument('--min-dur-ms', type=float, default=8.0)
    g.add_argument('--min-gap-ms', type=float, default=4.0)
    g = p.add_argument_group('clustering')
    g.add_argument('--method', choices=['dbscan', 'hdbscan'], default='dbscan')
    g.add_argument('--eps', type=float, default=None, help='DBSCAN radius; default: knee of the k-distance curve')
    g.add_argument('--min-samples', type=int, default=10)
    g.add_argument('--min-cluster-size', type=int, default=30, help='HDBSCAN only')
    g.add_argument('--assign-noise', action='store_true', help='give DBSCAN outliers their nearest cluster')
    g.add_argument('--reduce', choices=['umap', 'pca', 'none'], default='umap')
    g.add_argument('--reduce-dim', type=int, default=10)
    g.add_argument('--umap-neighbors', type=int, default=30)
    p.add_argument('--out-dir', default=None)
    add_window_args(p)
    p.add_argument('--batch-windows', type=int, default=64)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='auto', type=_pick_device,
                   help='auto (default): cuda if available, else mps, else cpu')
    a = p.parse_args()
    torch.set_num_threads(min(16, os.cpu_count()))

    run_dir = Path(a.run_dir)
    cfg = json.load(open(run_dir / 'config.json'))
    ckpt = Path(a.checkpoint) if a.checkpoint else next(run_dir.glob('best_*.pt'))
    encoder, ckpt_info = load_encoder(ckpt, cfg, a.device, a.features)
    sr, hop, n_fft = cfg['sr'], cfg['hop_length'], cfg['n_fft']
    frame_s = hop / sr
    core, ctx = window_frames(cfg['sample_dur'], sr, hop, a.context_s, a.legacy_window)
    win = window_info(core, ctx, a.legacy_window, frame_s)
    trained_birds = set((cfg.get('dataset') or {}).get('birds', {}))
    if a.bird in trained_birds:
        print(f'[WARN] {a.bird} is in the training set of this run: this is not a zero-shot test', flush=True)
    out = Path(a.out_dir or run_dir / 'zero_shot' /
               f'{a.bird}_{a.method}{"_oracle" if a.oracle_segments else ""}{out_tag(a, cfg)}')
    out.mkdir(parents=True, exist_ok=True)

    # songs: a few annotated ones for the quality check + unlabelled ones
    files = {os.path.basename(f): f for f in sorted(glob.glob(a.audio_glob, recursive=True)) if '/._' not in f}
    ann = {}
    for path in a.eval_annotations:
        for entries in json.load(open(path)).values():
            for e in entries:
                if e.get('human_verified') and e['segments'] and e['file_name'] in files:
                    ann[e['file_name']] = e['segments']
    rng = np.random.default_rng(a.seed)
    eval_names = sorted(ann)
    if len(eval_names) > a.n_eval_songs:
        eval_names = sorted(rng.choice(eval_names, a.n_eval_songs, replace=False))
    rest = sorted(set(files) - set(eval_names))
    if a.max_songs and len(rest) > a.max_songs:
        rest = sorted(rng.choice(rest, a.max_songs, replace=False))
    songs = [(n, True) for n in eval_names] + [(n, False) for n in rest]
    print(f'checkpoint {ckpt} {ckpt_info} features={a.features}\n{a.bird}: {len(files)} wavs, {len(eval_names)} '
          f'eval songs, {len(rest)} unlabelled songs -> {out}  device={a.device}\nwindows {win}', flush=True)

    spec_fn = Spectrogram(n_fft=n_fft, hop_length=hop, power=2).to(a.device)
    db_fn = AmplitudeToDB('power', top_db=80).to(a.device)
    rows, emb, ev_songs = [], [], {}
    tp = fp = fn = 0
    with torch.no_grad():
        for si, (name, is_eval) in enumerate(songs):
            x, _ = librosa.load(files[name], sr=sr, mono=True, res_type='soxr_vhq')
            h, s_np = embed_song(torch.from_numpy(x).to(a.device), encoder, spec_fn, db_fn, core, ctx,
                                 a.batch_windows, a.legacy_window)
            T = h.shape[0]
            gold = gold_frames(ann[name], frame_s, T) if is_eval else None
            if is_eval and a.oracle_segments:
                segs = [(f0, f1) for f0, f1, *_ in gold]
            else:
                segs = energy_segments(s_np, sr, n_fft, frame_s, a.band_hz, a.alpha,
                                       min_dur_ms=a.min_dur_ms, min_gap_ms=a.min_gap_ms, envelope=a.envelope,
                                       topk=a.topk, alpha_low=a.alpha_low)
            if is_eval:
                ev_songs[name] = dict(T=T, gold=gold, first_row=len(rows), n=len(segs))
                if not a.oracle_segments:  # frame-level syllable/silence agreement with the annotation
                    gm, pm = np.zeros(T, bool), np.zeros(T, bool)
                    for f0, f1, *_ in gold:
                        gm[f0:f1] = True
                    for f0, f1 in segs:
                        pm[f0:f1] = True
                    tp, fp, fn = tp + (gm & pm).sum(), fp + (~gm & pm).sum(), fn + (gm & ~pm).sum()
            for f0, f1 in segs:
                emb.append(h[f0:f1].mean(0).cpu().numpy())
                rows.append(dict(song=name, eval_song=is_eval, f0=f0, f1=f1,
                                 onset_s=round(f0 * frame_s, 5), offset_s=round(f1 * frame_s, 5)))
            if (si + 1) % 25 == 0 or si + 1 == len(songs):
                print(f'{si + 1}/{len(songs)} songs, {len(rows)} syllables', flush=True)

    df = pd.DataFrame(rows)
    E = np.stack(emb).astype(np.float32)
    print(f'reducing ({a.reduce}) and clustering ({a.method}) {len(df)} syllables', flush=True)
    Z, X50 = reduce(E, a)
    df['cluster'], cinfo = cluster(Z, a)
    import umap
    Z2 = umap.UMAP(n_components=2, n_neighbors=a.umap_neighbors, min_dist=0.1, metric='cosine',
                   random_state=a.seed).fit_transform(X50)
    df['umap_x'], df['umap_y'] = Z2[:, 0], Z2[:, 1]
    n_clusters = int(df.cluster[df.cluster >= 0].nunique())
    print(f'{n_clusters} clusters, noise {np.mean(df.cluster < 0):.1%} {cinfo}', flush=True)

    metrics = dict(bird=a.bird, checkpoint=str(ckpt), **ckpt_info, features=a.features, window=win,
                   method=a.method, n_songs=len(songs),
                   n_syllables=len(df), n_clusters=n_clusters, noise_frac_all=float(np.mean(df.cluster < 0)),
                   **cinfo, args=vars(a))
    df['mapped_label'] = df.cluster.map(lambda c: f'c{c}' if c >= 0 else 'noise')
    df['eval_label'] = None

    if ev_songs:
        # each annotated syllable gets the cluster covering most of its frames
        ev_rows = []
        for name, e in ev_songs.items():
            fc = np.full(e['T'], SILENCE)
            seg_rows = df.iloc[e['first_row']:e['first_row'] + e['n']]
            for r in seg_rows.itertuples():
                fc[r.f0:r.f1] = r.cluster
            for f0, f1, label, on, off in e['gold']:
                v = fc[f0:f1]
                v = v[v != SILENCE]
                c = Counter(v.tolist()).most_common(1)[0][0] if len(v) else SILENCE
                ev_rows.append(dict(song=name, onset_s=on, offset_s=off, true=label, cluster=c))
            gl = np.full(e['T'], '', dtype=object)  # given label of each detected segment, for the UMAP
            for f0, f1, label, *_ in e['gold']:
                gl[f0:f1] = label
            for idx, r in zip(seg_rows.index, seg_rows.itertuples()):
                v = [l for l in gl[r.f0:r.f1] if l]
                df.at[idx, 'eval_label'] = Counter(v).most_common(1)[0][0] if v else None
        ev = pd.DataFrame(ev_rows)
        seg_pr = {}
        if not a.oracle_segments:
            prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            seg_pr = dict(seg_frame_precision=prec, seg_frame_recall=rec,
                          seg_frame_f1=2 * prec * rec / max(prec + rec, 1e-9))
        m, ev['pred_label_cv'] = evaluate(ev, seg_pr)
        metrics['eval'] = m
        print('eval', m, flush=True)

        cmap = majority_map(ev.true.to_numpy(), ev.cluster.to_numpy())
        df['mapped_label'] = df.cluster.map(lambda c: cmap.get(c, f'c{c}') if c >= 0 else 'noise')
        sizes = df.cluster.value_counts()
        cm_rows = []
        for c in sorted(sizes.index):
            sub = ev.true[ev.cluster == c]
            vc = sub.value_counts()
            cm_rows.append(dict(cluster=c, n_all=int(sizes[c]), n_eval=len(sub),
                                label=vc.index[0] if len(vc) else None,
                                purity=round(vc.iloc[0] / len(sub), 3) if len(vc) else None,
                                second=vc.index[1] if len(vc) > 1 else None))
        pd.DataFrame(cm_rows).to_csv(out / 'cluster_map.csv', index=False)
        ev.to_csv(out / 'eval_syllables.csv', index=False)
        write_json(df, 'mapped_label', out / 'zero_shot_mapped.json')
        plot_contingency(ev, cmap, out / 'contingency.png',
                         f'{a.bird}: given label vs zero-shot cluster ({len(ev)} annotated syllables, '
                         f'{ev.song.nunique()} songs) | ARI {m["ari"]:.2f}, NMI {m["nmi"]:.2f}, '
                         f'mapped acc (cv) {m["acc_majority_cv"]:.2f}')

    df['cluster_label'] = df.cluster.map(lambda c: str(c) if c >= 0 else 'noise')
    write_json(df, 'cluster_label', out / 'zero_shot_clusters.json')
    df.drop(columns=['f0', 'f1', 'cluster_label']).to_csv(out / 'syllables.csv', index=False)
    plot_umap(df, out / 'umap_clusters.png',
              f'{a.bird}: {len(df)} syllables from {len(songs)} songs, {a.method} on {cfg["task"]} '
              f'embeddings (step {ckpt_info.get("step", "NA")})')
    json.dump(metrics, open(out / 'metrics.json', 'w'), indent=2, default=str)
    print(f'done -> {out}', flush=True)


if __name__ == '__main__':
    main()
