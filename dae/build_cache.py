"""Build an ae_pretrain spectrogram cache from this repo's SSL manifest (the same files and train/val split as MAE).

    python -m dae.build_cache --manifest logs/ssl_mae/<run>/manifest.csv --out /scratch/$USER/dae_cache --frac 0.25

The cache has the exact layout ae_pretrain's own data/build_cache.py writes, so its data.annotate_activity,
data.fit_standardizer and train.train_ae run on it unchanged:
  spec.f16         one float16 .npy memmap (n_frames_total, 56): pre-standardization dB, frames along rows
  index.csv        one row per file: filename, path, bird, split, start_row, n_frames, ref_db, clip fractions, ...
  provenance.json  spectrogram config + hash, selection, counts
  skipped.csv      files that could not be read (if any)

Every spectrogram is ae_pretrain's spec.pipeline chain (load_audio -> 44.1 kHz -> Hann STFT 256/64 -> bins 4..59
(689-10164 Hz) -> dB re the file's in-band p99.5 -> clip [-62.5, 0]), computed per whole file.

Selection: per (bird, split) of the manifest, a random --frac of the files (at least one), optionally capped by
--max-train-files-per-bird / --max-val-files-per-bird. The manifest's split is kept: MAE's val files stay DAE's val
files, so the DAE's checkpoint selection never sees a file MAE trained on, and vice versa.
"""

import argparse
import json
import os
import shutil
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dae.ae_root import SPEC_CONFIG, git_state, setup  # noqa: E402

setup()
from spec import SpecConfig  # noqa: E402  (ae_pretrain)
from spec.pipeline import load_audio, spectrogram_from_array  # noqa: E402  (ae_pretrain)

_CFG = None


def _init(cfg_path):
    global _CFG
    _CFG = SpecConfig.from_yaml(cfg_path)


def _work(item):
    i, path = item
    try:
        info = {}
        x, fs = load_audio(path, _CFG, info=info)
        s_db, meta = spectrogram_from_array(x, fs, _CFG)
        return i, np.ascontiguousarray(s_db.T, dtype=np.float16), meta, info, None
    except Exception as err:  # noqa: BLE001 (corrupt / empty wav: skipped and listed)
        return i, None, None, None, repr(err)


def select(df, frac, max_train, max_val, seed):
    rng = np.random.default_rng(seed)
    parts = []
    for (bird, split), g in df.groupby(['bird', 'split'], sort=True):
        n = len(g) if frac >= 1 else max(1, int(round(frac * len(g))))
        cap = max_train if split == 'train' else max_val
        if cap:
            n = min(n, cap)
        parts.append(g.iloc[np.sort(rng.choice(len(g), size=n, replace=False))])
    return pd.concat(parts).reset_index(drop=True)


def shrink_npy_rows(path, n_rows):
    """Rewrite an .npy header in place to fewer rows and truncate the file (no copy of the data).
    The new header text is never longer than the old one (fewer or equal digits), so it is padded to the old
    header's exact length and the data offset does not move."""
    with open(path, 'r+b') as f:
        major, _ = np.lib.format.read_magic(f)
        len_bytes = 2 if major == 1 else 4
        f.seek(8)
        hlen = int.from_bytes(f.read(len_bytes), 'little')
        old = f.read(hlen).decode('latin1')
        d = eval(old.strip(), {'__builtins__': {}}, {})  # noqa: S307 (numpy's own header dict literal)
        shape = (int(n_rows),) + tuple(d['shape'][1:])
        new = "{'descr': %r, 'fortran_order': %r, 'shape': %r, }" % (d['descr'], d['fortran_order'], shape)
        if len(new) + 1 > hlen:
            raise RuntimeError(f'{path}: new header longer than the old one')
        f.seek(8 + len_bytes)
        f.write((new + ' ' * (hlen - len(new) - 1) + '\n').encode('latin1'))
        offset = 8 + len_bytes + hlen
        f.truncate(offset + int(np.prod(shape)) * np.dtype(d['descr']).itemsize)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--manifest', required=True, help="this repo's SSL manifest.csv (audio_file, bird, split, ...)")
    p.add_argument('--out', required=True, help='cache directory (created; must not hold a cache already)')
    p.add_argument('--spec-config', default=str(SPEC_CONFIG), help="ae_pretrain's spectrogram config")
    p.add_argument('--frac', type=float, default=1.0, help='fraction of each (bird, split) group to take')
    p.add_argument('--max-train-files-per-bird', type=int, default=0, help='0 = no cap')
    p.add_argument('--max-val-files-per-bird', type=int, default=0, help='0 = no cap')
    p.add_argument('--birds', nargs='*', default=None, help='only these birds (default: all in the manifest)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=int(os.environ.get('LSB_DJOB_NUMPROC', 0)) or min(8, os.cpu_count()))
    a = p.parse_args(argv)

    out = Path(a.out)
    if (out / 'index.csv').exists():
        raise SystemExit(f'{out} already holds a cache (index.csv); refusing to overwrite')
    out.mkdir(parents=True, exist_ok=True)
    cfg = SpecConfig.from_yaml(a.spec_config)
    nperseg, hop = cfg.resolve_frame(cfg.fs_expected)
    print(cfg.summary(), flush=True)

    df = pd.read_csv(a.manifest)
    if a.birds:
        df = df[df['bird'].isin(a.birds)]
    sel = select(df, a.frac, a.max_train_files_per_bird, a.max_val_files_per_bird, a.seed)
    if not (sel['split'] == 'train').any() or not (sel['split'] == 'val').any():
        raise SystemExit('the selection needs both train and val files')
    print(f'\nmanifest {a.manifest}: {len(df)} files -> selected {len(sel)} '
          f'({sel["audio_duration"].sum() / 3600:.2f} h of {df["audio_duration"].sum() / 3600:.2f} h)', flush=True)
    g = sel.groupby(['bird', 'split'])['audio_duration'].agg(['count', 'sum'])
    g['hours'] = (g['sum'] / 3600).round(3)
    print(g[['count', 'hours']].to_string(), flush=True)

    # upper bound on the frame count (exact count is known only after loading); trimmed in place at the end
    n_up = np.ceil(sel['audio_duration'].to_numpy() * cfg.fs_expected).astype(np.int64) + cfg.fs_expected // 100
    bound = int(np.clip((n_up - nperseg) // hop + 1, 1, None).sum())
    need, free = bound * cfg.f_expected * 2, shutil.disk_usage(out).free
    print(f'\nallocating <= {bound:,} frames x F={cfg.f_expected} float16 = {need / 1e9:.2f} GB '
          f'({free / 1e9:.0f} GB free at {out}); {a.workers} workers', flush=True)
    if free < 1.1 * need:  # a sparse memmap that outgrows the disk dies with SIGBUS mid-write, not an error
        raise SystemExit(f'not enough disk at {out}: need {need / 1e9:.1f} GB (+10 %), {free / 1e9:.1f} GB free. '
                         'Lower --frac or use another --out')
    mm_path = out / 'spec.f16'
    mm = np.lib.format.open_memmap(mm_path, mode='w+', dtype=np.float16, shape=(bound, cfg.f_expected))

    rows, skipped, cursor, t0, audio_s = [], [], 0, time.time(), 0.0
    items = list(enumerate(sel['audio_file']))
    with get_context('fork').Pool(a.workers, initializer=_init, initargs=(a.spec_config,)) as pool:
        for k, (i, block, meta, info, err) in enumerate(pool.imap(_work, items, chunksize=2), 1):
            r = sel.iloc[i]
            if err is not None:
                skipped.append({'path': r['audio_file'], 'bird': r['bird'], 'split': r['split'], 'error': err})
                print(f'[WARN] skipped {r["audio_file"]}: {err}', flush=True)
                continue
            t = block.shape[0]
            if cursor + t > bound:
                raise RuntimeError(f'frame bound exceeded at {r["audio_file"]}: {cursor + t} > {bound}')
            mm[cursor:cursor + t] = block
            path = Path(r['audio_file'])
            rows.append({
                'filename': path.name, 'path': str(path), 'bird': r['bird'], 'session': path.parent.name,
                'channel': '', 'date': '', 'directory': str(path.parent), 'split': r['split'],
                'fs': meta['fs'], 'duration_s': meta['duration_s'],
                'fs_original': info.get('fs_original', meta['fs']), 'resampled': info.get('resampled', False),
                'start_row': cursor, 'n_frames': t, 'ref_power': meta['ref_power'], 'ref_db': meta['ref_db'],
                'floor_db_p10': meta['floor_db_p10'], 'floor_db_p10_preclip': meta['floor_db_p10_preclip'],
                'frac_at_floor': meta['frac_at_floor'], 'frac_at_ceiling': meta['frac_at_ceiling'],
                'db_mean': meta['db_mean'], 'n_syllables': 0,
            })
            cursor += t
            audio_s += meta['duration_s']
            if k % 200 == 0 or k == len(items):
                el = time.time() - t0
                print(f'    {k:6d}/{len(items)} files  {cursor:,} frames  {audio_s / 3600:.2f} h audio  '
                      f'{el / 60:.1f} min ({audio_s / max(el, 1e-9):.0f}x real time)', flush=True)
    mm.flush()
    del mm
    if not rows:
        raise SystemExit('no file could be read')
    if cursor != bound:
        shrink_npy_rows(mm_path, cursor)
    check = np.load(mm_path, mmap_mode='r')
    assert check.shape == (cursor, cfg.f_expected), (check.shape, cursor)
    del check

    idx = pd.DataFrame(rows)
    idx.to_csv(out / 'index.csv', index=False)
    if skipped:
        pd.DataFrame(skipped).to_csv(out / 'skipped.csv', index=False)
    prov = {
        'config': cfg.to_dict(), 'config_hash': cfg.hash(), 'cache_stem': cfg.cache_stem(),
        'n_files': len(idx), 'n_frames': int(cursor), 'F': cfg.f_expected, 'dtype': 'float16',
        'standardized': False, 'hours': float(idx['duration_s'].sum() / 3600),
        'source': 'BirdSongDeepPipelineRNR dae/build_cache.py', 'manifest': str(Path(a.manifest).resolve()),
        'selection': {'frac': a.frac, 'max_train_files_per_bird': a.max_train_files_per_bird,
                      'max_val_files_per_bird': a.max_val_files_per_bird, 'birds': a.birds, 'seed': a.seed},
        'n_skipped': len(skipped), 'ae_pretrain': git_state(),
        'build_minutes': round((time.time() - t0) / 60, 2),
    }
    (out / 'provenance.json').write_text(json.dumps(prov, indent=2))
    print(f'\nCACHE BUILT {out}: {len(idx)} files ({len(skipped)} skipped), {cursor:,} frames, '
          f'{prov["hours"]:.2f} h, {mm_path.stat().st_size / 1e9:.2f} GB, {prov["build_minutes"]} min', flush=True)
    print(idx.groupby(['bird', 'split'])['n_frames'].agg(['count', 'sum']).to_string(), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
