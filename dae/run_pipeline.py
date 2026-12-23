"""ae_pretrain's denoising AE as stage 1 on this repo's data, end to end, with the same head evaluation as MAE.

    python -m dae.run_pipeline --config configs/dae/dae_8birds.yaml --frac 0.25 --cache-dir /scratch/$USER/dae_cache
    python -m dae.run_pipeline --config configs/dae/dae_tiny.yaml --max-train-files-per-bird 6 \\
        --max-val-files-per-bird 2 --eval-args "--max-train-songs 60"            # smoke test (lsf/dae_smoke.lsf)

Steps (each one is skipped when its output already exists, so --run-dir <existing run> resumes a run):
  1 cache         dae/build_cache.py: the SSL manifest's files (default: MAE's 8-bird run, same train/val split)
                  -> ae_pretrain spectrogram cache in --cache-dir (node-local disk in the LSF job)
  2 activity      ae_pretrain data.annotate_activity (energy song detector, drives the 80 % song quota)
  3 standardizer  ae_pretrain data.fit_standardizer (global dB mean / std on the 80 % song mix, train split)
  4 train         ae_pretrain train.train_ae with --config (cache / out_dir / run_name filled in) -> best.pt,
                  last.pt, history.json in the run dir; a run with last.pt and an unfinished history resumes
  5 export        best_DAE_state_<ts>.pt (weights + standardizer + spectrogram hash) and config.json
                  (task ssl_dae + this repo's 32 kHz / hop 64 frame grid, copied from the manifest's MAE run)
  6 check-chain   on --check-chain-files val files: DAE codes from the native 44.1 kHz WAV vs from the 32 kHz waveform
                  head_label hands over, and the time alignment of the codes on this repo's frame grid (lag in ms)
  7 eval          head_label.py --train-only for --eval-bird with --eval-annotations into heads/<--eval-head-name>
  8 label         (only with --label-dates) head_label.py labelling of a few songs with the new head
  9 summary       summary.json + a table against --compare-metrics (MAE's head on the same annotations)

Outputs: logs/ssl_dae/<run_name>_<YYYY_MM_DD_HH_MM_SS>/ (or --run-dir) with pipeline.json (arguments, step timings),
logs/<step>.log, cache_info/ (the cache's index/provenance/activity/standardizer), the training outputs, the
exported encoder, heads/ and summary.json.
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

import yaml

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from dae.ae_root import AE_ROOT, SPEC_CONFIG, check, git_state, setup, subprocess_env  # noqa: E402

MAE_RUN = REPO / 'logs/ssl_mae/mae_patch_8birds_2026_12_08_04_10_42'
RO_ANN = '/home/labs/yardenc/vak/data/RO/RO_annotation_RO_nadave_haya_merged_07122026.json'
GRID_KEYS = ('sr', 'n_fft', 'hop_length', 'sample_dur', 'input_dim')
GRID_DEFAULT = {'sr': 32000, 'n_fft': 512, 'hop_length': 64, 'sample_dur': 1.5, 'input_dim': 256}
SUMMARY_KEYS = ('acc', 'acc_syllables', 'macro_f1', 'balanced_acc', 'e2e_acc', 'seg_frame_f1',
                'seg_learned_clean_1to1', 'seg_energy_clean_1to1', 'novel_frac_known',
                'n_train_segments', 'n_test_segments', 'n_train_songs', 'n_test_songs')


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True, help='ae_pretrain TrainConfig yaml (configs/dae/*.yaml)')
    p.add_argument('--run-name', default=None, help="default: the config's run_name")
    p.add_argument('--run-dir', default=None, help='resume this run dir (default: a new logs/ssl_dae/<name>_<ts>)')
    g = p.add_argument_group('data (dae/build_cache.py)')
    g.add_argument('--manifest', default=str(MAE_RUN / 'manifest.csv'), help="this repo's SSL manifest.csv")
    g.add_argument('--cache-dir', default=None, help='where the cache is built (default: <run-dir>/cache)')
    g.add_argument('--frac', type=float, default=1.0)
    g.add_argument('--max-train-files-per-bird', type=int, default=0)
    g.add_argument('--max-val-files-per-bird', type=int, default=0)
    g.add_argument('--birds', nargs='*', default=None)
    g.add_argument('--select-seed', type=int, default=0)
    g.add_argument('--workers', type=int, default=0, help='cache build processes (0: LSF slots or min(8, cpus))')
    g = p.add_argument_group('training overrides (train.train_ae)')
    g.add_argument('--steps', type=int, default=None, help='moves steps AND the cosine horizon')
    g.add_argument('--device', default=None, choices=['cpu', 'cuda'])
    g = p.add_argument_group('evaluation (head_label.py)')
    g.add_argument('--eval-bird', default='RO')
    g.add_argument('--eval-data-dir', default='/home/labs/yardenc/vak/data')
    g.add_argument('--eval-annotations', nargs='*', default=[RO_ANN])
    g.add_argument('--eval-head-name', default='RO_nadave_haya_07122026')
    g.add_argument('--eval-args', default='', help='extra head_label.py arguments, e.g. "--max-train-songs 60"')
    g.add_argument('--compare-metrics', default=str(MAE_RUN / 'heads/RO_nadave_haya_07122026/metrics.json'))
    g.add_argument('--label-dates', nargs='*', default=[], help='also label these dates with the new head (test)')
    g.add_argument('--label-max-songs', type=int, default=3)
    g.add_argument('--check-chain-files', type=int, default=4, help='0 = skip the chain / alignment check')
    g.add_argument('--skip-eval', action='store_true')
    return p


class Pipeline:
    def __init__(self, a):
        self.a = a
        cfg = yaml.safe_load(Path(a.config).read_text())
        self.name = a.run_name or cfg['run_name']
        if a.run_dir:
            self.run_dir = Path(a.run_dir).resolve()
        else:
            ts = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
            self.run_dir = REPO / 'logs' / 'ssl_dae' / f'{self.name}_{ts}'
        self.ts = self.run_dir.name[-19:]
        self.cache = Path(a.cache_dir).resolve() if a.cache_dir else self.run_dir / 'cache'
        (self.run_dir / 'logs').mkdir(parents=True, exist_ok=True)
        self.state_path = self.run_dir / 'pipeline.json'
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {'steps': {}}
        self.state.setdefault('invocations', []).append(
            {'argv': sys.argv, 'args': vars(a), 'started': datetime.now().isoformat(timespec='seconds'),
             'cache_dir': str(self.cache), 'ae_pretrain': git_state(), 'repo': git_state(REPO)})
        self.save()

    def save(self):
        self.state_path.write_text(json.dumps(self.state, indent=2, default=str))

    def run(self, step, cmd, cwd, env=None):
        log = self.run_dir / 'logs' / f'{step}.log'
        print(f'\n$ {" ".join(shlex.quote(str(c)) for c in cmd)}\n  (cwd {cwd}, log {log})', flush=True)
        with open(log, 'a', encoding='utf-8') as f:
            f.write(f'\n===== {datetime.now().isoformat(timespec="seconds")} {" ".join(map(str, cmd))}\n')
            proc = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', bufsize=1)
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
        cmd = [sys.executable, '-u', '-m', 'dae.build_cache', '--manifest', Path(a.manifest).resolve(),
               '--out', self.cache, '--frac', a.frac, '--max-train-files-per-bird', a.max_train_files_per_bird,
               '--max-val-files-per-bird', a.max_val_files_per_bird, '--seed', a.select_seed]
        if a.birds:
            cmd += ['--birds', *a.birds]
        if a.workers:
            cmd += ['--workers', a.workers]
        self.run('cache', cmd, REPO)

    def ae(self, step, module, *args):
        self.run(step, [sys.executable, '-u', '-m', module, *args], AE_ROOT, env=subprocess_env())

    def keep_cache_info(self):
        dst = self.run_dir / 'cache_info'
        dst.mkdir(exist_ok=True)
        for n in ('index.csv', 'provenance.json', 'activity.json', 'standardizer.json', 'skipped.csv'):
            if (self.cache / n).exists():
                shutil.copy2(self.cache / n, dst / n)

    def train_config(self):
        cfg = yaml.safe_load(Path(self.a.config).read_text())
        cfg.update(cache=str(self.cache), out_dir=str(self.run_dir), run_name=self.name)
        path = self.run_dir / 'train_config.yaml'
        path.write_text(f'# generated by dae/run_pipeline.py from {self.a.config}\n' + yaml.safe_dump(cfg, sort_keys=False))
        return path

    def training_finished(self):
        h = self.run_dir / 'history.json'
        return h.exists() and (self.run_dir / 'best.pt').exists() and not json.loads(h.read_text()).get('partial')

    def train(self):
        args = ['--config', self.train_config()]
        if self.a.steps:
            args += ['--steps', self.a.steps, '--lr-total-steps', self.a.steps]
        if self.a.device:
            args += ['--device', self.a.device]
        if (self.run_dir / 'last.pt').exists():
            args += ['--resume', self.run_dir / 'last.pt']
            print(f'resuming from {self.run_dir / "last.pt"}', flush=True)
        self.ae('train', 'train.train_ae', *args)

    @property
    def ckpt_path(self):
        return self.run_dir / f'best_DAE_state_{self.ts}.pt'

    def export(self):
        import torch
        setup()
        from spec import SpecConfig  # ae_pretrain

        scfg = SpecConfig.from_yaml(SPEC_CONFIG)
        ck = torch.load(self.run_dir / 'best.pt', map_location='cpu', weights_only=False)
        prov = ck['provenance']
        if prov['spec_config_hash'] != scfg.hash():
            raise SystemExit(f"best.pt spectrogram hash {prov['spec_config_hash']} != {scfg.hash()}")
        nperseg, hop = scfg.resolve_frame(scfg.fs_expected)
        val = ck.get('val') or {}
        torch.save({
            'state_dict': ck['model'], 'step': int(ck['step']), 'val_loss': val.get('val_loss'),
            'f_bins': int(scfg.f_expected), 'd_latent': int(ck['model']['to_latent.weight'].shape[0]),
            'standardizer_mean_db': float(prov['standardizer']['mean']),
            'standardizer_std_db': float(prov['standardizer']['std']),
            'spec_config_hash': prov['spec_config_hash'], 'hop_s': hop / scfg.fs_expected,
            'frame_origin': nperseg / 2 / hop, 'train_config': prov['train_config'],
            'corruption': ck.get('corruption_params'), 'ae_pretrain_git': prov.get('git'),
            'source_checkpoint': str(self.run_dir / 'best.pt'), 'selected_on': ck.get('selected_on', 'val_loss'),
        }, self.ckpt_path)
        grid_src = Path(self.a.manifest).resolve().parent / 'config.json'
        grid = GRID_DEFAULT
        if grid_src.exists():
            src = json.loads(grid_src.read_text())
            grid = {k: src.get(k, GRID_DEFAULT[k]) for k in GRID_KEYS}
        cache_prov = json.loads((self.cache / 'provenance.json').read_text())
        cfg = {'task': 'ssl_dae', 'run_name': self.name, 'run_dir': str(self.run_dir), **grid,
               'hidden_dim': int(ck['model']['to_latent.weight'].shape[0]), 'num_layers': None,
               '_comment': 'sr / n_fft / hop_length / sample_dur / input_dim are this repo\'s frame grid (for '
                           'head_label / zero_shot_label), copied from ' + str(grid_src) + '. The DAE itself reads '
                           'its own 44.1 kHz spectrogram (dae/encoder.py).',
               'dae': {'checkpoint': self.ckpt_path.name, 'step': int(ck['step']), 'val_loss': val.get('val_loss'),
                       'train_config': prov['train_config'], 'spec_config_hash': prov['spec_config_hash'],
                       'standardizer': prov['standardizer'], 'ae_pretrain_git': prov.get('git'),
                       'manifest': str(Path(self.a.manifest).resolve()),
                       'cache': {k: cache_prov.get(k) for k in ('n_files', 'n_frames', 'hours', 'selection',
                                                                 'n_skipped', 'build_minutes')}}}
        (self.run_dir / 'config.json').write_text(json.dumps(cfg, indent=2, default=str))
        print(f'exported {self.ckpt_path.name} (step {ck["step"]}, val {val.get("val_loss")}) and config.json',
              flush=True)

    def check_chain(self):
        """Native 44.1 kHz chain vs the 32 kHz waveform head_label hands over; and the code timing on the repo grid."""
        import librosa
        import numpy as np
        import pandas as pd
        import torch
        from torchaudio.transforms import Spectrogram
        from dae.encoder import load_dae_encoder
        setup()
        from spec.pipeline import spectrogram_from_wav  # ae_pretrain

        cfg = json.loads((self.run_dir / 'config.json').read_text())
        enc, _ = load_dae_encoder(self.ckpt_path, cfg, 'cpu')
        idx = pd.read_csv(self.run_dir / 'cache_info' / 'index.csv')
        files = idx[idx['split'] == 'val'].sort_values('n_frames', ascending=False)['path'].head(
            self.a.check_chain_files).tolist()
        sr, hop, n_fft = cfg['sr'], cfg['hop_length'], cfg['n_fft']
        spec_fn = Spectrogram(n_fft=n_fft, hop_length=hop, power=2)
        f_hz = np.arange(n_fft // 2 + 1) * sr / n_fft
        band = (f_hz >= 689) & (f_hz <= 10164)
        rows = []
        for path in files:
            s_nat, _ = spectrogram_from_wav(path, enc.spec_cfg)
            z_nat = enc.encode_db(s_nat).numpy()
            x32, _ = librosa.load(path, sr=sr, mono=True, res_type='soxr_vhq')
            s_32, _ = enc.dae_spectrogram(torch.from_numpy(x32))
            z_32 = enc.encode_db(s_32).numpy()
            n = min(len(z_nat), len(z_32))
            cos = (z_nat[:n] * z_32[:n]).sum(1) / (np.linalg.norm(z_nat[:n], axis=1) * np.linalg.norm(z_32[:n], axis=1) + 1e-9)
            rel = np.linalg.norm(z_nat[:n] - z_32[:n]) / (np.linalg.norm(z_nat[:n]) + 1e-9)
            loud = (s_nat[:, :n] > -40) | (s_32[:, :n] > -40)
            # timing: in-band energy of this repo's spectrogram vs the DAE spectrogram put on the repo grid
            p = spec_fn(torch.from_numpy(x32)).numpy()  # (F, T) power, frame i centred at i * hop / sr
            e_repo = 10 * np.log10(p[band].mean(0) + 1e-12)
            e_dae = torch.from_numpy(10 * np.log10((10 ** (s_nat / 10)).mean(0))).float()[:, None]
            e_dae = enc.to_repo_grid(e_dae, p.shape[1])[:, 0].numpy()
            a_, b_ = (e_repo - e_repo.mean()) / e_repo.std(), (e_dae - e_dae.mean()) / e_dae.std()
            lags = range(-5, 6)
            corr = [np.mean(a_[max(0, -k):len(a_) - max(0, k)] * b_[max(0, k):len(b_) - max(0, -k)]) for k in lags]
            best = list(lags)[int(np.argmax(corr))]
            rows.append({'file': Path(path).name, 'dae_frames_native': len(z_nat), 'dae_frames_via_32k': len(z_32),
                         'code_cosine_median': float(np.median(cos)), 'code_cosine_min': float(cos.min()),
                         'code_rel_l2': float(rel),
                         'spec_max_abs_db_diff_above_-40dB': float(np.abs(s_nat[:, :n] - s_32[:, :n])[loud].max()),
                         'envelope_best_lag_ms': best * hop / sr * 1000, 'envelope_corr_at_0': float(corr[5]),
                         'envelope_corr_best': float(max(corr))})
        df = pd.DataFrame(rows)
        print(df.to_string(index=False), flush=True)
        df.to_csv(self.run_dir / 'check_chain.csv', index=False)
        self.state['check_chain'] = rows
        self.save()

    @property
    def head_dir(self):
        return self.run_dir / 'heads' / self.a.eval_head_name

    def eval(self):
        a = self.a
        cmd = [sys.executable, '-u', 'head_label.py', '--run-dir', self.run_dir, '--checkpoint', self.ckpt_path,
               '--bird', a.eval_bird, '--data-dir', a.eval_data_dir, '--annotations', *a.eval_annotations,
               '--head', self.head_dir, '--train-only', *shlex.split(a.eval_args)]
        self.run('eval', cmd, REPO)

    def label(self):
        a = self.a
        out = self.head_dir / 'labels' / 'pipeline_label_test.json'
        cmd = [sys.executable, '-u', 'head_label.py', '--run-dir', self.run_dir, '--checkpoint', self.ckpt_path,
               '--bird', a.eval_bird, '--data-dir', a.eval_data_dir, '--head', self.head_dir,
               '--dates', *a.label_dates, '--max-songs', a.label_max_songs, '--output', out, '--overwrite']
        self.run('label', cmd, REPO)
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
        out = {'run_dir': str(self.run_dir), 'checkpoint': str(self.ckpt_path),
               'train': {'steps': tr[-1]['step'] if tr else None,
                         'loss_first': tr[0]['loss'] if tr else None, 'loss_last': tr[-1]['loss'] if tr else None,
                         'val_first': h[0]['val_loss'] if h else None, 'val_best': min(r['val_loss'] for r in h) if h else None,
                         'val_best_step': min(h, key=lambda r: r['val_loss'])['step'] if h else None,
                         'timing': hist.get('timing')},
               'steps': self.state['steps']}
        mpath = self.head_dir / 'metrics.json'
        if mpath.exists():
            m = json.loads(mpath.read_text())
            out['head_metrics'] = m
            ref = json.loads(Path(self.a.compare_metrics).read_text()) if Path(self.a.compare_metrics).exists() else {}
            print(f'\n{"metric":28s} {"DAE (this run)":>16s} {"compare":>12s}   compare = {self.a.compare_metrics}')
            for k in SUMMARY_KEYS:
                fmt = (lambda v: f'{v:.4f}' if isinstance(v, float) else str(v))
                print(f'{k:28s} {fmt(m.get(k, "-")):>16s} {fmt(ref.get(k, "-")):>12s}')
        (self.run_dir / 'summary.json').write_text(json.dumps(out, indent=2, default=str))
        print(f'\ntrain: {json.dumps(out["train"], default=str)}\nsummary -> {self.run_dir / "summary.json"}', flush=True)


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    a = build_parser().parse_args(argv)
    check()
    P = Pipeline(a)
    print(f'DAE pipeline {P.name}\n  run dir   {P.run_dir}\n  cache dir {P.cache}\n  ae_pretrain {git_state()}',
          flush=True)
    P.step('cache', P.build_cache, done=lambda: (P.cache / 'index.csv').exists())
    P.step('activity', lambda: P.ae('activity', 'data.annotate_activity', '--cache', P.cache, '--config', SPEC_CONFIG),
           done=lambda: (P.cache / 'activity.npy').exists())
    P.step('standardizer', lambda: P.ae('standardizer', 'data.fit_standardizer', '--cache', P.cache,
                                        '--config', SPEC_CONFIG),
           done=lambda: (P.cache / 'standardizer.json').exists())
    P.keep_cache_info()
    P.step('train', P.train, done=P.training_finished)
    P.step('export', P.export, done=lambda: P.ckpt_path.exists() and (P.run_dir / 'config.json').exists())
    if a.check_chain_files:
        P.step('check_chain', P.check_chain, done=lambda: (P.run_dir / 'check_chain.csv').exists())
    if not a.skip_eval:
        P.step('eval', P.eval, done=lambda: (P.head_dir / 'metrics.json').exists())
        if a.label_dates:
            P.step('label', P.label, done=lambda: (P.head_dir / 'labels' / 'pipeline_label_test.json').exists())
    P.step('summary', P.summary)
    print(f'\nDONE {P.run_dir}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
