"""Learning curves and learning-progress metrics for a training run.

The trainers (MAE, CosFace) call `update_learning_report(run_dir, history)` every time they log a row, so
while a run is going its directory always holds:

  learning_curves.png   train/val loss, task metrics, gradient norm and learning rate against step
  progress.json         a summary of how far training has got and whether it is still improving

Any history.csv can also be redrawn afterwards, including runs made before this module existed:

  python -m engine.learning_curves logs/cosface/cosface_4birds_2026_12_04_19_00_52 [more run dirs ...]

progress.json fields (all computed from history.csv):
  steps_done, last_step            how far the run has got
  train_loss_first/last            mean train loss of the first / last logged window
  train_loss_smoothed              mean train loss over the last ~5% of logged windows (less noisy than the last)
  train_loss_reduction_pct         100 * (first - smoothed) / first
  best_val_loss, best_val_step     best validation loss and when it happened
  steps_since_best_val             > a few val periods with no improvement means a plateau or overfitting
  val_improvement_last_pct         relative change of val loss over the most recent quarter of val points
  generalization_gap               last val_loss - train loss at the same step (positive: val worse)
  train_loss_slope_per_1k          linear slope of log(train loss) over the last 25% of steps, per 1000 steps
                                   (near 0: converged; negative: still learning)
  step_to_90pct_improvement        first step at which 90% of the total train-loss drop was reached
  status                           'improving', 'plateau' or 'overfitting' (heuristic, see _status)
  best_metric, best_metric_value, best_metric_step
                                   the checkpoint-selection metric (e.g. CosFace val_syl_loss) and its minimum
  plus last/best values of any task metric in the history (e.g. val_macro_f1, val_target_cos).
"""

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

LOSS_COLS = ('train_loss', 'val_loss', 'val_loss_global', 'val_syl_loss')
# metric panels: (title, columns, y-limits or None). Columns missing from a history are skipped.
METRIC_PANELS = [
    ('Accuracy (frames; syllables)', ['train_frame_acc', 'val_frame_acc', 'val_frame_acc_global', 'val_syl_acc'],
     (0, 1)),
    ('Validation macro-F1', ['val_macro_f1', 'val_syl_macro_f1'], (0, 1)),
    ('Cosine to own prototype vs. hardest other', ['val_target_cos', 'val_impostor_cos', 'val_cos_margin'], None),
    ('Prototype separation', ['proto_min_angle_deg', 'proto_mean_angle_deg', 'proto_xbird_nn_angle_deg'], None),
    ('MAE realised mask fraction', ['mask_frac'], (0, 1)),
    ('OSC cluster loss terms', ['xe_loss', 'gini_impurity', 'val_xe_loss'], None),
    ('OSC cluster usage (val)', ['val_clusters_used'], None),
    ('OSC assignment entropy (val, nats)', ['val_assign_entropy'], None),
    ('Gradient norm (before clipping)', ['grad_norm'], None),
    ('Learning rate', ['lr'], None),
]
COLORS = {'train': '#1f77b4', 'val': '#d62728', 'other': '#2ca02c', 'extra': '#9467bd'}


def _color(col: str, cols: List[str]) -> str:
    if col.startswith('train'):
        return COLORS['train']
    if col == 'lr':
        return 'black'
    others = [c for c in cols if not c.startswith('train')]
    return [COLORS['val'], COLORS['other'], COLORS['extra']][others.index(col) % 3]


def _window(n: int) -> int:
    return max(1, n // 20)


def _smooth(values: np.ndarray) -> np.ndarray:
    """Centered moving average (window ~5% of the points); no lag, unlike an EMA started at the first value."""
    return pd.Series(values).rolling(_window(len(values)), center=True, min_periods=1).mean().to_numpy()


def _series(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if col not in df:
        return df.iloc[0:0][['step']].assign(**{col: []})
    s = df[['step', col]].copy()
    s[col] = pd.to_numeric(s[col], errors='coerce')
    return s.dropna()


def _status(p: Dict) -> str:
    """Heuristic: overfitting if val loss rose >5% above its best while train loss kept falling; plateau if
    neither val (when present) nor smoothed train loss moved >1% over the last quarter of the run."""
    val_up = p.get('val_loss_last') is not None and p.get('best_val_loss') is not None and \
        p['val_loss_last'] > 1.05 * p['best_val_loss']
    train_falling = (p.get('train_loss_slope_per_1k') or 0) < -0.01
    if val_up and train_falling:
        return 'overfitting'
    val_flat = p.get('val_improvement_last_pct') is None or abs(p['val_improvement_last_pct']) < 1.0
    train_flat = abs(p.get('train_loss_slope_per_1k') or 0) < 0.01
    return 'plateau' if val_flat and train_flat else 'improving'


def _best_col(df: pd.DataFrame, best_metric: Optional[str]) -> Optional[str]:
    """Column used to mark the best point: best_metric if the history has it, else val_loss (None: no marking)."""
    if best_metric is None:
        return None
    return best_metric if len(_series(df, best_metric)) else 'val_loss'


def compute_progress(history: Union[pd.DataFrame, List[Dict]], total_steps: Optional[int] = None,
                     best_metric: Optional[str] = 'val_loss') -> Dict:
    df = pd.DataFrame(history) if not isinstance(history, pd.DataFrame) else history
    p: Dict = {}
    if df.empty or 'train_loss' not in df:
        return p
    tr = _series(df, 'train_loss')
    steps, loss = tr.step.to_numpy(float), tr.train_loss.to_numpy(float)
    smooth = _smooth(loss)
    p['last_step'] = int(steps[-1])
    if total_steps:
        p['total_steps'] = int(total_steps)
        p['steps_done_pct'] = round(100 * steps[-1] / total_steps, 1)
    p['train_loss_first'] = float(loss[0])
    p['train_loss_last'] = float(loss[-1])
    p['train_loss_smoothed'] = float(loss[-_window(len(loss)):].mean())  # mean of the last ~5% of windows
    if loss[0] != 0:
        p['train_loss_reduction_pct'] = round(100 * (loss[0] - p['train_loss_smoothed']) / abs(loss[0]), 2)

    # slope of log-loss over the last quarter of logged steps
    tail = steps >= steps[0] + 0.75 * (steps[-1] - steps[0])
    if tail.sum() >= 3 and np.all(loss[tail] > 0):
        slope = np.polyfit(steps[tail] / 1000.0, np.log(loss[tail]), 1)[0]
        p['train_loss_slope_per_1k'] = round(float(slope), 4)

    drop = smooth[0] - smooth.min()
    if drop > 0:
        reached = np.nonzero(smooth[0] - smooth >= 0.9 * drop)[0]
        p['step_to_90pct_improvement'] = int(steps[reached[0]])

    va = _series(df, 'val_loss')
    if len(va):
        vs, vl = va.step.to_numpy(int), va.val_loss.to_numpy(float)
        b = int(np.argmin(vl))
        p['val_loss_last'] = float(vl[-1])
        p['best_val_loss'] = float(vl[b])
        p['best_val_step'] = int(vs[b])
        p['steps_since_best_val'] = int(vs[-1] - vs[b])
        q = max(1, len(vl) // 4)
        if len(vl) > q and vl[-q - 1] != 0:
            p['val_improvement_last_pct'] = round(100 * (vl[-q - 1] - vl[-1]) / abs(vl[-q - 1]), 2)
        tr_at = tr.set_index('step').train_loss.reindex([vs[-1]]).iloc[0]
        if not math.isnan(tr_at):
            p['generalization_gap'] = float(vl[-1] - tr_at)

    bcol = _best_col(df, best_metric)
    bs = _series(df, bcol) if bcol else []
    if len(bs):
        b = bs[bcol].idxmin()
        p['best_metric'], p['best_metric_value'], p['best_metric_step'] = bcol, float(bs[bcol][b]), int(bs.step[b])

    for col in df.columns:
        if col in ('step', 'lr', 'train_loss', 'val_loss'):
            continue
        s = _series(df, col)
        if not len(s):
            continue
        v = s[col].to_numpy(float)
        p[f'{col}_last'] = float(v[-1])
        if col.endswith(('acc', 'f1', 'target_cos', 'cos_margin', 'angle_deg')):
            p[f'{col}_best'] = float(v.max())
        elif col.endswith('loss'):
            p[f'{col}_best'] = float(v.min())
    p['status'] = _status(p)
    return p


def plot_learning_curves(history: Union[pd.DataFrame, List[Dict]], out_path: Union[str, Path],
                         title: str = '', best_metric: Optional[str] = 'val_loss') -> Optional[Path]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    df = pd.DataFrame(history) if not isinstance(history, pd.DataFrame) else history
    if df.empty or 'step' not in df:
        return None
    panels = [('Loss', [c for c in LOSS_COLS if c in df], None)]
    panels += [(t, cols, lim) for t, cols, lim in METRIC_PANELS if any(len(_series(df, c)) for c in cols)]
    per_bird = [c for c in df.columns if c.startswith('val_acc_')]
    if per_bird:
        panels.insert(2, ('Validation frame accuracy per bird', per_bird, (0, 1)))

    ncols = 2 if len(panels) > 1 else 1
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 3.6 * nrows), squeeze=False)
    for ax, (ptitle, cols, lim) in zip(axes.flat, panels):
        many = len(cols) > 3
        cmap = plt.get_cmap('tab10')
        for i, col in enumerate(cols):
            s = _series(df, col)
            if not len(s):
                continue
            label = col.replace('val_acc_', '') if many else col
            color = cmap(i % 10) if many else _color(col, cols)
            if col == 'train_loss' and len(s) > 20:
                ax.plot(s.step, s[col], color=color, alpha=0.35, lw=1, label=col)
                ax.plot(s.step, _smooth(s[col].to_numpy(float)), color=color, lw=1.8, label=f'{col} (smoothed)')
            else:
                marker = 'o' if col.startswith('val') and len(s) < 60 else None
                ax.plot(s.step, s[col], color=color, lw=1.6, marker=marker, ms=3, label=label)
        bcol = _best_col(df, best_metric)
        if ptitle == 'Loss' and bcol:
            v = _series(df, bcol)
            if len(v):
                b = v[bcol].idxmin()
                ax.axvline(v.step[b], color=COLORS['val'], ls=':', lw=1)
                ax.annotate(f"best {bcol} {v[bcol][b]:.4g}\n@ step {int(v.step[b])}", (v.step[b], v[bcol][b]),
                            textcoords='offset points', xytext=(6, 10), fontsize=8, color=COLORS['val'])
            vals = pd.concat([_series(df, c)[c] for c in cols])
            if len(vals) and (vals > 0).all() and vals.max() / max(vals.min(), 1e-12) > 20:
                ax.set_yscale('log')
        if ptitle.startswith('Learning rate') or ptitle.startswith('Gradient'):
            s = pd.concat([_series(df, c)[c] for c in cols])
            if len(s) and (s > 0).all():
                ax.set_yscale('log')
        if lim:
            ax.set_ylim(*lim)
        ax.set_title(ptitle, fontsize=10)
        ax.set_xlabel('optimization step')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2 if many else 1)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis('off')
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out_path = Path(out_path)
    tmp = out_path.with_suffix('.tmp.png')  # write then rename, so a viewer never sees a half-written file
    fig.savefig(tmp, dpi=110)
    plt.close(fig)
    tmp.replace(out_path)
    return out_path


def update_learning_report(run_dir: Union[str, Path], history: Union[pd.DataFrame, List[Dict]],
                           total_steps: Optional[int] = None, title: str = '', plot: bool = True,
                           best_metric: Optional[str] = 'val_loss') -> Dict:
    """Rewrite progress.json (and, with plot, redraw learning_curves.png) in run_dir. Never raises: a
    plotting problem must not kill a training run. best_metric: the (minimised) checkpoint-selection column marked
    in the loss panel (falls back to val_loss if absent; None = no marking, e.g. OSC)."""
    run_dir = Path(run_dir)
    progress: Dict = {}
    try:
        progress = compute_progress(history, total_steps, best_metric)
        with open(run_dir / 'progress.json', 'w') as f:
            json.dump(progress, f, indent=2)
        if plot:
            plot_learning_curves(history, run_dir / 'learning_curves.png', title or run_dir.name, best_metric)
    except Exception as e:  # noqa: BLE001
        print(f'[WARN] learning report failed: {e!r}', file=sys.stderr)
    return progress


def format_progress(p: Dict) -> str:
    """One log line out of progress.json."""
    parts = [f"status {p.get('status', '?')}"]
    if 'train_loss_reduction_pct' in p:
        parts.append(f"train loss {-p['train_loss_reduction_pct']:+.1f}%")
    if 'train_loss_slope_per_1k' in p:
        parts.append(f"log-loss slope {p['train_loss_slope_per_1k']:+.3f}/1k")
    if 'best_val_step' in p:
        parts.append(f"best val {p['best_val_loss']:.4g} @ {p['best_val_step']} "
                     f"({p['steps_since_best_val']} steps ago)")
    if p.get('best_metric') not in (None, 'val_loss'):
        parts.append(f"best {p['best_metric']} {p['best_metric_value']:.4g} @ {p['best_metric_step']}")
    if 'generalization_gap' in p:
        parts.append(f"gap {p['generalization_gap']:+.4g}")
    return ' | '.join(parts)


def main(run_dirs: Sequence[str]) -> None:
    for d in run_dirs:
        d = Path(d)
        hist = d / 'history.csv'
        if not hist.exists():
            print(f'[SKIP] {d}: no history.csv')
            continue
        total, best = None, 'val_loss'
        if (d / 'config.json').exists():
            cfg = json.load(open(d / 'config.json'))
            total = cfg.get('optimization_steps')
            best = {'cosface': cfg.get('best_metric', 'val_loss'), 'ssl_osc': None}.get(cfg.get('task'), 'val_loss')
        p = update_learning_report(d, pd.read_csv(hist), total, best_metric=best)
        print(f'[OK] {d / "learning_curves.png"} | {format_progress(p)}')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
