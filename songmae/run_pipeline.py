"""birdsong_mae's SongMAE as stage 1 on this repo's data, end to end, with the same RO head evaluation as MAE / DAE.

    python -m songmae.run_pipeline --run-name songmae_micro_32x5_v10 --cache-dir /scratch/$USER/sm_cache \\
        --max-train-files-per-bird 100 --max-val-files-per-bird 6 --size micro --patch-freq 32 --patch-time 1 \\
        --seed-frac 0.1 --steps 10000                                  # lsf/songmae_pipeline.lsf wraps this

Steps (each one is skipped when its output already exists, so --run-dir <existing run> resumes a run):
  1 cache        songmae/build_cache.py: the SSL manifest's files (default: MAE's 8-bird run, same train/val split)
                 -> 32 kHz log-mel cache in --cache-dir (node-local disk in the LSF job) + train z-score stats
  2 train        songmae/train.py -> best.pt, last.pt, history.json, recon.png in the run dir (resumes from last.pt)
  3 export       best_SongMAE_state_<ts>.pt and config.json (task ssl_songmae + this repo's 32 kHz / hop 64 frame
                 grid, copied from the manifest's MAE run)
  4 check        on --check-files val files: the time alignment of SongMAE's frames on this repo's 2 ms grid (lag of
                 the energy envelopes, ms), and the embedding's shape / finiteness
  5 eval         head_label.py --train-only for --eval-bird with --eval-annotations into heads/<--eval-head-name>
  6 label        (only with --label-dates) head_label.py labelling of a few songs with the new head
  7 summary      summary.json + a table against MAE's head on the same annotations

Outputs: logs/ssl_songmae/<run_name>_<YYYY_MM_DD_HH_MM_SS>/ (or --run-dir).
"""

import argparse
import json
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from songmae.root import check, code_state  # noqa: E402

MAE_RUN = REPO / 'logs/ssl_mae/mae_patch_8birds_2026_12_08_04_10_42'
RO_ANN = '/home/labs/yardenc/vak/data/RO/RO_annotation_RO_nadave_haya_merged_07122026.json'
GRID_KEYS = ('sr', 'n_fft', 'hop_length', 'sample_dur', 'input_dim')
GRID_DEFAULT = {'sr': 32000, 'n_fft': 512, 'hop_length': 64, 'sample_dur': 1.5, 'input_dim': 256}
SUMMARY_KEYS = ('acc', 'acc_syllables', 'macro_f1', 'balanced_acc', 'e2e_acc', 'seg_frame_f1',
                'seg_learned_clean_1to1', 'seg_energy_clean_1to1', 'novel_frac_known',
                'n_train_segments', 'n_test_segments', 'n_train_songs', 'n_test_songs')


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-name', required=True)
    p.add_argument('--run-dir', default=None, help='resume this run dir (default: a new logs/ssl_songmae/<name>_<ts>)')
    g = p.add_argument_group('data (songmae/build_cache.py)')
    g.add_argument('--manifest', default=str(MAE_RUN / 'manifest.csv'), help="this repo's SSL manifest.csv")
    g.add_argument('--cache-dir', default=None, help='where the cache is built (default: <run-dir>/cache)')
    g.add_argument('--frac', type=float, default=1.0)
    g.add_argument('--max-train-files-per-bird', type=int, default=0)
    g.add_argument('--max-val-files-per-bird', type=int, default=0)
    g.add_argument('--birds', nargs='*', default=None)
    g.add_argument('--select-seed', type=int, default=0)
    g.add_argument('--workers', type=int, default=0, help='cache build processes (0: LSF slots or min(8, cpus))')
    g = p.add_argument_group('model and training (songmae/train.py)')
    g.add_argument('--size', default='micro', choices=['micro', 'base', 'large'])
    g.add_argument('--patch-freq', type=int, default=32)
    g.add_argument('--patch-time', type=int, default=1, help='5 ms frames per patch (4 = 20 ms)')
    g.add_argument('--seed-frac', type=float, default=0.10)
    g.add_argument('--random-mask', action='store_true')
    g.add_argument('--window-s', type=float, default=2.0)
    g.add_argument('--steps', type=int, default=10000)
    g.add_argument('--batch', type=int, default=128)
    g.add_argument('--train-args', default='', help='extra songmae/train.py arguments, e.g. "--lr 2e-4"')
    g = p.add_argument_group('evaluation (head_label.py)')
    g.add_argument('--eval-bird', default='RO')
    g.add_argument('--eval-data-dir', default='/home/labs/yardenc/vak/data')
    g.add_argument('--eval-annotations', nargs='*', default=[RO_ANN])
    g.add_argument('--eval-head-name', default='RO_nadave_haya_07122026')
    g.add_argument('--eval-args', default='', help='extra head_label.py arguments, e.g. "--max-train-songs 60"')
    g.add_argument('--compare-metrics', default=str(MAE_RUN / 'heads/RO_nadave_haya_07122026/metrics.json'))
    g.add_argument('--label-dates', nargs='*', default=[], help='also label these dates with the new head (test)')
    g.add_argument('--label-max-songs', type=int, default=3)
    g.add_argument('--check-files', type=int, default=3, help='0 = skip the alignment check')
    g.add_argument('--skip-eval', action='store_true')
    g.add_argument('--keep-last', action='store_true', help='keep last.pt (optimizer state) after training')
    return p


class Pipeline:
    def __init__(self, a):
        self.a = a
        self.name = a.run_name
        if a.run_dir:
            self.run_dir = Path(a.run_dir).resolve()
        else:
            ts = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
            self.run_dir = REPO / 'logs' / 'ssl_songmae' / f'{self.name}_{ts}'
        self.ts = self.run_dir.name[-19:]
        self.cache = Path(a.cache_dir).resolve() if a.cache_dir else self.run_dir / 'cache'
        (self.run_dir / 'logs').mkdir(parents=True, exist_ok=True)
        self.state_path = self.run_dir / 'pipeline.json'
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {'steps': {}}
        self.state.setdefault('invocations', []).append(
            {'argv': sys.argv, 'args': vars(a), 'started': datetime.now().isoformat(timespec='seconds'),
             'cache_dir': str(self.cache), 'songmae_code': code_state()})
        self.save()

    def save(self):
        self.state_path.write_text(json.dumps(self.state, indent=2, default=str))

    def run(self, step, cmd, cwd=REPO):
        log = self.run_dir / 'logs' / f'{step}.log'
        print(f'\n$ {" ".join(shlex.quote(str(c)) for c in cmd)}\n  (log {log})', flush=True)
        with open(log, 'a', encoding='utf-8') as f:
            f.write(f'\n===== {datetime.now().isoformat(timespec="seconds")} {" ".join(map(str, cmd))}\n')
            proc = subprocess.Popen([str(c) for c in cmd], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding='utf-8', errors='replace', bufsize=1)
            for line in proc.stdout:
                sys.stdout.write(line)
                f.write(line)
            rc = proc.wait()
        if rc:
            raise SystemExit(f'step {step} failed (exit {rc}); log: {log}')

    def step(self, name, fn, done=None):
        if done is not None and done():
            print(f'\n=== {name}: already done, skipped', flush=True)
            return
        print(f'\n{"=" * 100}\n=== {name}  ({datetime.now():%H:%M:%S})\n{"=" * 100}', flush=True)
        t0 = time.time()
        fn()
        self.state['steps'][name] = {'finished': datetime.now().isoformat(timespec='seconds'),
                                     'minutes': round((time.time() - t0) / 60, 2)}
        self.save()

    # ------------------------------------------------------------------------------------------------------ steps
    def build_cache(self):
        a = self.a
        cmd = [sys.executable, '-u', '-m', 'songmae.build_cache', '--manifest', Path(a.manifest).resolve(),
               '--out', self.cache, '--frac', a.frac, '--max-train-files-per-bird', a.max_train_files_per_bird,
               '--max-val-files-per-bird', a.max_val_files_per_bird, '--seed', a.select_seed]
        if a.birds:
            cmd += ['--birds', *a.birds]
        if a.workers:
            cmd += ['--workers', a.workers]
        self.run('cache', cmd)

    def keep_cache_info(self):
        dst = self.run_dir / 'cache_info'
        dst.mkdir(exist_ok=True)
        for n in ('index.csv', 'provenance.json', 'stats.json', 'skipped.csv'):
            if (self.cache / n).exists():
                shutil.copy2(self.cache / n, dst / n)

    def training_finished(self):
        h = self.run_dir / 'history.json'
        return h.exists() and (self.run_dir / 'best.pt').exists() and not json.loads(h.read_text()).get('partial')

    def train(self):
        a = self.a
        cmd = [sys.executable, '-u', '-m', 'songmae.train', '--cache', self.cache, '--out-dir', self.run_dir,
               '--size', a.size, '--patch-freq', a.patch_freq, '--patch-time', a.patch_time,
               '--seed-frac', a.seed_frac, '--window-s', a.window_s, '--steps', a.steps, '--batch', a.batch,
               *shlex.split(a.train_args)]
        if a.random_mask:
            cmd.append('--random-mask')
        if (self.run_dir / 'last.pt').exists():
            cmd.append('--resume')
        self.run('train', cmd)

    @property
    def ckpt_path(self):
        return self.run_dir / f'best_SongMAE_state_{self.ts}.pt'

    def export(self):
        import torch
        ck = torch.load(self.run_dir / 'best.pt', map_location='cpu', weights_only=False)
        torch.save({'model_state': ck['model_state'], 'model_cfg': ck['model_cfg'], 'spec_cfg': ck['spec_cfg'],
                    'step': int(ck['step']), 'val_loss': ck.get('val_loss'), 'train_args': ck['train_args'],
                    'songmae_code': code_state(), 'source_checkpoint': str(self.run_dir / 'best.pt')},
                   self.ckpt_path)
        grid_src = Path(self.a.manifest).resolve().parent / 'config.json'
        grid = GRID_DEFAULT
        if grid_src.exists():
            src = json.loads(grid_src.read_text())
            grid = {k: src.get(k, GRID_DEFAULT[k]) for k in GRID_KEYS}
        mc = ck['model_cfg']
        cfg = {'task': 'ssl_songmae', 'run_name': self.name, 'run_dir': str(self.run_dir), **grid,
               'hidden_dim': int(mc['freq_bins'] // mc['patch_freq'] * mc['embed_dim']), 'num_layers': None,
               '_comment': "sr / n_fft / hop_length / sample_dur / input_dim are this repo's frame grid (for head_label "
                           "/ zero_shot_label), copied from " + str(grid_src) + '. SongMAE itself reads its own 32 kHz '
                           'log-mel (songmae/encoder.py).',
               'songmae': {'checkpoint': self.ckpt_path.name, 'step': int(ck['step']), 'val_loss': ck.get('val_loss'),
                           'model_cfg': mc, 'spec_cfg': ck['spec_cfg'], 'code': code_state(),
                           'manifest': str(Path(self.a.manifest).resolve()),
                           'cache': json.loads((self.run_dir / 'cache_info' / 'provenance.json').read_text())}}
        (self.run_dir / 'config.json').write_text(json.dumps(cfg, indent=2, default=str))
        print(f'exported {self.ckpt_path.name} (step {ck["step"]}, val {ck.get("val_loss")}) and config.json',
              flush=True)

    def check(self):
        """Timing of SongMAE's frames on this repo's grid (energy-envelope lag) and the embeddings' sanity."""
        import librosa
        import numpy as np
        import pandas as pd
        import torch
        from torchaudio.transforms import Spectrogram
        from songmae.encoder import load_songmae_encoder

        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        cfg = json.loads((self.run_dir / 'config.json').read_text())
        enc, _ = load_songmae_encoder(self.ckpt_path, cfg, dev)
        idx = pd.read_csv(self.run_dir / 'cache_info' / 'index.csv')
        files = idx[idx['split'] == 'val'].sort_values('n_frames', ascending=False)['path'].head(
            self.a.check_files).tolist()
        sr, hop, n_fft = cfg['sr'], cfg['hop_length'], cfg['n_fft']
        spec_fn = Spectrogram(n_fft=n_fft, hop_length=hop, power=2)
        rows = []
        for path in files:
            x, _ = librosa.load(path, sr=sr, mono=True, res_type='soxr_vhq')
            xt = torch.from_numpy(x)
            T = len(x) // hop + 1  # this repo's frame count (torchaudio Spectrogram, center=True)
            t0 = time.time()
            h = enc.embed_wave(xt, T)
            t_emb = time.time() - t0
            # timing: this repo's broadband energy vs SongMAE's mel energy, both on the repo grid
            p = spec_fn(xt).numpy()
            e_repo = 10 * np.log10(p.mean(0) + 1e-12)
            s = enc.logmel(xt) * enc.std + enc.mean  # (F, Tm) raw log-mel
            e_mel = torch.log10(torch.exp(s).mean(0) + 1e-12)
            G = -(-e_mel.shape[0] // enc.p)
            e_mel = torch.nn.functional.pad(e_mel, (0, G * enc.p - e_mel.shape[0]), value=float(e_mel.min()))
            e_mel = e_mel.view(G, enc.p).mean(1, keepdim=True)
            e_m = enc.to_repo_grid(e_mel.float(), p.shape[1])[:, 0].cpu().numpy()
            a_, b_ = (e_repo - e_repo.mean()) / e_repo.std(), (e_m - e_m.mean()) / e_m.std()
            lags = range(-8, 9)
            corr = [np.mean(a_[max(0, -k):len(a_) - max(0, k)] * b_[max(0, k):len(b_) - max(0, -k)]) for k in lags]
            hn = h.cpu().numpy()
            rows.append({'file': Path(path).name, 'seconds': len(x) / sr, 'repo_frames': p.shape[1],
                         'emb_frames': hn.shape[0], 'emb_dim': hn.shape[1], 'finite': bool(np.isfinite(hn).all()),
                         'emb_norm_median': float(np.median(np.linalg.norm(hn, axis=1))),
                         'embed_s': round(t_emb, 3),
                         'envelope_best_lag_ms': list(lags)[int(np.argmax(corr))] * hop / sr * 1000,
                         'envelope_corr_at_0': float(corr[8]), 'envelope_corr_best': float(max(corr))})
        df = pd.DataFrame(rows)
        print(df.to_string(index=False), flush=True)
        df.to_csv(self.run_dir / 'check.csv', index=False)
        self.state['check'] = rows
        self.save()
        if not df['finite'].all() or (df['emb_frames'] != df['repo_frames']).any():
            raise SystemExit('check failed: non-finite embeddings or frame count mismatch')

    @property
    def head_dir(self):
        return self.run_dir / 'heads' / self.a.eval_head_name

    def eval(self):
        a = self.a
        cmd = [sys.executable, '-u', 'head_label.py', '--run-dir', self.run_dir, '--checkpoint', self.ckpt_path,
               '--bird', a.eval_bird, '--data-dir', a.eval_data_dir, '--annotations', *a.eval_annotations,
               '--head', self.head_dir, '--train-only', *shlex.split(a.eval_args)]
        self.run('eval', cmd)

    def label(self):
        a = self.a
        out = self.head_dir / 'labels' / 'pipeline_label_test.json'
        cmd = [sys.executable, '-u', 'head_label.py', '--run-dir', self.run_dir, '--checkpoint', self.ckpt_path,
               '--bird', a.eval_bird, '--data-dir', a.eval_data_dir, '--head', self.head_dir,
               '--dates', *a.label_dates, '--max-songs', a.label_max_songs, '--output', out, '--overwrite']
        self.run('label', cmd)
        lab = json.loads(out.read_text())
        n_songs = sum(len(v) for v in lab.values())
        n_seg = sum(len(e['segments']) for v in lab.values() for e in v)
        print(f'labelled {n_songs} songs, {n_seg} segments -> {out}', flush=True)
        self.state['label_test'] = {'output': str(out), 'songs': n_songs, 'segments': n_seg}
        self.save()

    def summary(self):
        hist = json.loads((self.run_dir / 'history.json').read_text())
        h = [r for r in hist.get('history', []) if 'val_loss' in r]
        tr = [r for r in hist.get('history', []) if 'loss' in r]
        args = hist.get('args', {})
        out = {'run_dir': str(self.run_dir), 'checkpoint': str(self.ckpt_path),
               'model': {k: args.get(k) for k in ('size', 'patch_freq', 'patch_time', 'seed_frac_used', 'random_mask',
                                                  'window_s', 'n_params', 'tokens', 'train_hours')},
               'train': {'steps': tr[-1]['step'] if tr else None,
                         'loss_first': tr[0]['loss'] if tr else None, 'loss_last': tr[-1]['loss'] if tr else None,
                         'val_first': h[0]['val_loss'] if h else None,
                         'val_best': min(r['val_loss'] for r in h) if h else None,
                         'val_best_step': min(h, key=lambda r: r['val_loss'])['step'] if h else None,
                         's_per_step': (sum(r['s_per_step'] for r in tr[1:]) / max(1, len(tr) - 1)) if tr else None,
                         'gpu_mem_gb': max((r.get('gpu_mem_gb', 0) for r in tr), default=None)},
               'steps': self.state['steps']}
        mpath = self.head_dir / 'metrics.json'
        if mpath.exists():
            m = json.loads(mpath.read_text())
            out['head_metrics'] = m
            ref = json.loads(Path(self.a.compare_metrics).read_text()) if Path(self.a.compare_metrics).exists() else {}
            print(f'\n{"metric":28s} {"SongMAE (run)":>16s} {"compare":>12s}   compare = {self.a.compare_metrics}')
            for k in SUMMARY_KEYS:
                fmt = (lambda v: f'{v:.4f}' if isinstance(v, float) else str(v))
                print(f'{k:28s} {fmt(m.get(k, "-")):>16s} {fmt(ref.get(k, "-")):>12s}')
        (self.run_dir / 'summary.json').write_text(json.dumps(out, indent=2, default=str))
        print(f'\nmodel: {json.dumps(out["model"], default=str)}\ntrain: {json.dumps(out["train"], default=str)}\n'
              f'summary -> {self.run_dir / "summary.json"}', flush=True)


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    a = build_parser().parse_args(argv)
    check()
    P = Pipeline(a)
    print(f'SongMAE pipeline {P.name}\n  run dir   {P.run_dir}\n  cache dir {P.cache}\n  code {code_state()}',
          flush=True)
    P.step('cache', P.build_cache, done=lambda: (P.cache / 'index.csv').exists())
    P.keep_cache_info()
    P.step('train', P.train, done=P.training_finished)
    P.step('export', P.export, done=lambda: P.ckpt_path.exists() and (P.run_dir / 'config.json').exists())
    if a.check_files:
        P.step('check', P.check, done=lambda: (P.run_dir / 'check.csv').exists())
    if not a.skip_eval:
        P.step('eval', P.eval, done=lambda: (P.head_dir / 'metrics.json').exists())
        if a.label_dates:
            P.step('label', P.label, done=lambda: (P.head_dir / 'labels' / 'pipeline_label_test.json').exists())
    P.step('summary', P.summary)
    for f in ('last.pt',):  # resume state is only needed while training; best.pt + the export stay
        if not a.keep_last and (P.run_dir / f).exists() and P.training_finished():
            (P.run_dir / f).unlink()
    print(f'\nDONE {P.run_dir}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
