"""Table (+ figure) of SongMAE runs' RO-head metrics against MAE's and the DAE's heads on the same annotations.

    python -m songmae.sweep_report --prefix smsw_ --out logs/compare/songmae_sweep

Reads logs/ssl_songmae/<prefix>*/summary.json (+ heads/<head>/metrics.json and train_args.json), writes
<out>/sweep.csv and <out>/sweep.png, prints the table sorted by macro F1.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
REFS = {'MAE (8 birds, stopped at 13.9k of 20k steps)': REPO / 'logs/ssl_mae/mae_patch_8birds_2026_12_08_04_10_42',
        'DAE (frac 0.25, 32k steps)': REPO / 'logs/ssl_dae/dae_8birds_2026_12_19_21_16_51'}
METRICS = ('acc_syllables', 'macro_f1', 'balanced_acc', 'e2e_acc', 'seg_learned_clean_1to1', 'seg_frame_f1')


def row_of(run, head):
    m = run / 'heads' / head / 'metrics.json'
    if not m.exists():
        return None
    r = {'run': run.name, **{k: json.loads(m.read_text()).get(k) for k in METRICS}}
    ta = run / 'train_args.json'
    if ta.exists():
        a = json.loads(ta.read_text())
        r.update(size=a['size'], patch=f"{a['patch_freq']} mel x {a['patch_time'] * 5} ms",
                 masking='random' if a.get('random_mask') else f"Voronoi {a['seed_frac_used'] * 100:g}%",
                 dim=a['model_cfg']['freq_bins'] // a['patch_freq'] * a['model_cfg']['embed_dim'],
                 steps=a['steps'], train_h=round(a['train_hours'], 2), seed=a.get('seed', 0))
    s = run / 'summary.json'
    if s.exists():
        t = json.loads(s.read_text()).get('train', {})
        r.update(val_best=t.get('val_best'), s_per_step=t.get('s_per_step'), gpu_gb=t.get('gpu_mem_gb'),
                 train_min=json.loads(s.read_text()).get('steps', {}).get('train', {}).get('minutes'))
    return r


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--prefix', default='smsw_')
    p.add_argument('--runs', nargs='*', default=None, help='explicit run dirs instead of --prefix')
    p.add_argument('--head', default='RO_nadave_haya_07122026')
    p.add_argument('--out', default=str(REPO / 'logs/compare/songmae_sweep'))
    a = p.parse_args(argv)
    runs = [Path(r) for r in a.runs] if a.runs else sorted((REPO / 'logs/ssl_songmae').glob(f'{a.prefix}*'))
    rows = [r for r in (row_of(run, a.head) for run in runs) if r]
    for name, run in REFS.items():
        r = row_of(run, a.head)
        if r:
            r.update(run=name, size='ref')
            rows.append(r)
    if not rows:
        raise SystemExit('no finished run')
    df = pd.DataFrame(rows).sort_values('macro_f1', ascending=False)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'sweep.csv', index=False)
    cols = [c for c in ('run', 'size', 'patch', 'masking', 'dim', 'train_h', 'steps', *METRICS, 'val_best', 's_per_step',
                        'gpu_gb', 'train_min') if c in df]
    with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.float_format', '{:.4f}'.format):
        print(df[cols].to_string(index=False))
    pending = [r.name for r in runs if not (r / 'heads' / a.head / 'metrics.json').exists()]
    if pending:
        print(f'\nnot finished (no head metrics yet): {", ".join(pending)}')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = df.iloc[::-1]
    lab = [r['run'] if r.get('size') == 'ref' else
           f"{r['size'].capitalize()} | {r['patch']} | {r['masking']}" + (f" | seed {r['seed']:g}" if r.get('seed') else '')
           for _, r in d.iterrows()]
    fig, ax = plt.subplots(1, 3, figsize=(16, 0.42 * len(d) + 1.5), sharey=True)
    for k, met in enumerate(('acc_syllables', 'macro_f1', 'seg_learned_clean_1to1')):
        col = ['#888888' if r.get('size') == 'ref' else '#3a6ea5' for _, r in d.iterrows()]
        ax[k].barh(range(len(d)), d[met], color=col)
        lo = max(0.0, float(d[met].min()) - 0.03)
        ax[k].set_xlim(lo, min(1.0, float(d[met].max()) + 0.01))
        for i, v in enumerate(d[met]):
            ax[k].text(v, i, f' {v:.3f}', va='center', fontsize=8)
        ax[k].set_title(met)
    ax[0].set_yticks(range(len(d)))
    ax[0].set_yticklabels(lab, fontsize=8)
    fig.suptitle(f'RO head (unseen bird), {a.head}: SongMAE runs (blue) vs references (grey)')
    fig.tight_layout()
    fig.savefig(out / 'sweep.png', dpi=110)
    print(f'\n-> {out / "sweep.csv"}, {out / "sweep.png"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
