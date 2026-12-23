"""One table for several stage-1 runs (MAE, SongMAE, DAE ...): labelling heads, zero-shot clustering, probes.

    python -m songmae.compare_runs --runs MAE=logs/ssl_mae/<run> SongMAE=logs/ssl_songmae/<run> \
        --heads RO_nadave_haya_07122026 lb9rb16 --zero-shot lb9rb16_energy lb9rb16_oracle \
        --probe-dir logs/compare/<name> --out-dir logs/compare/<name>

Reads what the evaluation tools already wrote, nothing is recomputed:
  <run>/heads/<head>/metrics.json        head_label.py --train-only (held-out songs of the annotated bird)
  <run>/zero_shot/<name>/metrics.json    zero_shot_label.py (DBSCAN clusters vs the annotation, no labels used)
  <probe-dir>/scores.csv                 compare_encoders.py (5-fold probes per annotated bird)
and, per run, the training facts (steps, data hours, birds, parameters, best validation step).

Writes to --out-dir: summary.csv (one row per run), summary.md (the tables), probes.csv (bird x run), summary.png.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HEAD_METRICS = ['acc_syllables', 'macro_f1', 'balanced_acc', 'e2e_acc', 'seg_learned_clean_1to1', 'seg_frame_f1']
ZS_METRICS = ['acc_majority_cv', 'macro_f1_majority_cv', 'acc_hungarian', 'ari', 'nmi', 'v_measure', 'missed_frac',
              'noise_frac']


def _json(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def md_table(df, fmt='.4f', index=False):
    """A markdown table (pandas needs the tabulate package for this, which the env lacks)."""
    d = df.reset_index() if index else df
    cell = lambda v: (f'{int(v)}' if isinstance(v, (float, np.floating)) and np.isfinite(v) and v >= 2 and v == int(v)
                      else f'{v:{fmt}}' if isinstance(v, (float, np.floating)) and np.isfinite(v)
                      else '' if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
    lines = ['| ' + ' | '.join(map(str, d.columns)) + ' |', '|' + '---|' * d.shape[1]]
    lines += ['| ' + ' | '.join(cell(v) for v in row) + ' |' for row in d.itertuples(index=False)]
    return '\n'.join(lines)


def train_facts(run):
    """Steps, data, size and best validation of a run, from whatever files its trainer leaves."""
    run = Path(run)
    f = {}
    s = _json(run / 'summary.json')  # songmae/run_pipeline.py
    if s:
        m, t = s.get('model', {}), s.get('train', {})
        f.update(model=f"SongMAE-{m.get('size', '?')} {m.get('patch_freq')}x{5 * m.get('patch_time', 1)}ms",
                 params_m=m.get('n_params', np.nan) / 1e6, train_data_h=m.get('train_hours'),
                 steps=t.get('steps'), best_val_step=t.get('val_best_step'),
                 train_min=s.get('steps', {}).get('train', {}).get('minutes'))
    cfg = _json(run / 'config.json') or {}
    if cfg.get('task') in ('ssl_mae', 'ssl_osc'):  # this repo's trainer
        tr = cfg.get('training', cfg)
        f.update(model=f"{cfg.get('task')} ({cfg.get('task_specific', cfg).get('mae_mask_mode', '')})",
                 steps=tr.get('optimization_steps'))
        h = run / 'history.csv'
        if h.exists():
            d = pd.read_csv(h)
            f['steps_done'] = int(d['step'].max()) if 'step' in d else len(d)
            if 'val_loss' in d and d['val_loss'].notna().any():
                f['best_val_step'] = int(d.loc[d['val_loss'].idxmin(), 'step']) if 'step' in d else None
        log = run / 'train.log'
        if log.exists():
            txt = log.read_text(errors='ignore')
            m = re.search(r'#parameters: ([\d_]+)', txt)
            if m:
                f['params_m'] = int(m.group(1).replace('_', '')) / 1e6
            t = re.findall(r'elapsed (\d+):(\d\d):(\d\d)', txt)
            if t:
                h_, m_, s_ = map(int, t[-1])
                f['train_min'] = round(h_ * 60 + m_ + s_ / 60, 1)
    for p in (run / 'cache_info' / 'index.csv', run / 'manifest.csv'):
        if p.exists():
            d = pd.read_csv(p)
            dur = 'duration_s' if 'duration_s' in d else 'audio_duration'
            tr = d[d['split'] == 'train'] if 'split' in d else d
            f['birds'] = ' '.join(sorted(d['bird'].unique()))
            f['n_birds'] = d['bird'].nunique()
            f.setdefault('train_data_h', tr[dur].sum() / 3600)
            break
    return f


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', nargs='+', required=True, help='NAME=run_dir')
    p.add_argument('--heads', nargs='*', default=['RO_nadave_haya_07122026'])
    p.add_argument('--zero-shot', nargs='*', default=[], help='zero_shot/<name> folders inside each run')
    p.add_argument('--probe-dir', default=None, help='compare_encoders.py --out-dir (scores.csv)')
    p.add_argument('--out-dir', required=True)
    a = p.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = [r.split('=', 1) for r in a.runs]

    rows = []
    for name, run in runs:
        r = {'run': name, 'run_dir': run, **train_facts(run)}
        for h in a.heads:
            m = _json(Path(run) / 'heads' / h / 'metrics.json') or {}
            r.update({f'{h}:{k}': m.get(k) for k in HEAD_METRICS + ['n_train_songs', 'n_test_songs']})
        for z in a.zero_shot:
            m = _json(Path(run) / 'zero_shot' / z / 'metrics.json') or {}
            e = m.get('eval', {})
            r.update({f'zs:{z}:{k}': e.get(k) for k in ZS_METRICS})
            r[f'zs:{z}:n_clusters'] = m.get('n_clusters')
        rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(out / 'summary.csv', index=False)

    md = ['# Stage-1 comparison', '', '## Training', '']
    tcols = [c for c in ('run', 'model', 'params_m', 'n_birds', 'train_data_h', 'steps', 'steps_done', 'best_val_step',
                         'train_min') if c in S]
    md += [md_table(S[tcols], '.2f'), '']
    for h in a.heads:
        cols = [f'{h}:{k}' for k in HEAD_METRICS]
        T = S[['run'] + cols].rename(columns={c: c.split(':', 1)[1] for c in cols})
        n = S.get(f'{h}:n_train_songs')
        md += [f'## Head `{h}` (held-out songs; head_label.py --train-only)', '',
               md_table(T), '']
        if n is not None:
            md += [f'train / test songs: {list(zip(n, S.get(f"{h}:n_test_songs")))}', '']
    for z in a.zero_shot:
        cols = [f'zs:{z}:{k}' for k in ZS_METRICS + ['n_clusters']]
        T = S[['run'] + cols].rename(columns={c: c.split(':', 2)[2] for c in cols})
        md += [f'## Zero-shot `{z}` (clusters scored against the annotation; no labels used)', '',
               md_table(T), '']
    P = None
    if a.probe_dir and (Path(a.probe_dir) / 'scores.csv').exists():
        sc = pd.read_csv(Path(a.probe_dir) / 'scores.csv')
        sc = sc[sc['pool'] == 'mean'] if 'pool' in sc else sc
        sc['bird'] = np.where(sc['held_out_bird'].fillna(False).astype(bool), sc['bird'] + '*', sc['bird'])
        P = sc.pivot_table(index='bird', columns='encoder', values=['linear_acc', 'knn_acc'])
        P.to_csv(out / 'probes.csv')
        for v in ('linear_acc', 'knn_acc'):
            md += [f'## Probe `{v}` per bird (compare_encoders.py, mean pooling, 5-fold by song; * = in no '
                   f'pretraining set of the compared runs)', '', md_table(P[v], index=True), '']
    (out / 'summary.md').write_text('\n'.join(md))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels = [(h, k) for h in a.heads for k in ('acc_syllables', 'macro_f1', 'seg_learned_clean_1to1')]
    panels += [(f'zs:{z}', k) for z in a.zero_shot for k in ('acc_majority_cv', 'v_measure')]
    nc = 3
    nr = int(np.ceil(len(panels) / nc)) + (P is not None)
    fig, ax = plt.subplots(nr, nc, figsize=(4.2 * nc, 2.6 * nr), squeeze=False)
    colors = plt.cm.tab10(np.arange(len(S)))
    for i, (g, k) in enumerate(panels):
        x = ax[i // nc][i % nc]
        col = f'{g}:{k}'
        v = pd.to_numeric(S[col], errors='coerce') if col in S else pd.Series([np.nan] * len(S))
        ok = np.isfinite(v.to_numpy(dtype=float))
        lo, hi = (max(0, np.nanmin(v) - 0.08), min(1.0, np.nanmax(v) + 0.04)) if ok.any() else (0, 1)
        x.barh(np.arange(len(S)), np.where(ok, v, lo), color=colors)
        for j, val in enumerate(v):
            x.text(val if ok[j] else lo, j, f' {val:.3f}' if ok[j] else ' n/a', va='center', fontsize=8)
        x.set_yticks(np.arange(len(S)))
        x.set_yticklabels(S['run'])
        x.set_xlim(lo, hi)
        x.set_title(f"{g.replace('zs:', 'zero-shot ')}\n{k}", fontsize=9)
        x.invert_yaxis()
        x.tick_params(labelsize=8)
    for i in range(len(panels), (nr - (P is not None)) * nc):
        ax[i // nc][i % nc].axis('off')
    if P is not None:
        gs = ax[-1][0].get_gridspec()
        for x in ax[-1]:
            x.remove()
        x = fig.add_subplot(gs[-1, :])
        L = P['linear_acc']
        w = 0.8 / L.shape[1]
        for j, c in enumerate(L.columns):
            x.bar(np.arange(len(L)) + j * w, L[c], w, label=c)
        x.set_xticks(np.arange(len(L)) + 0.4 - w / 2)
        x.set_xticklabels(L.index, fontsize=8)
        x.set_ylim(max(0, np.nanmin(L.values) - 0.05), 1)
        x.set_title('linear probe accuracy per annotated bird (* = unseen in pretraining)', fontsize=9)
        x.legend(fontsize=7, ncol=L.shape[1])
    fig.tight_layout()
    fig.savefig(out / 'summary.png', dpi=130)
    print((out / 'summary.md').read_text())
    print(f'\n-> {out}/summary.csv, summary.md, summary.png' + (', probes.csv' if P is not None else ''))


if __name__ == '__main__':
    main()
