"""Build a SongMAE log-mel cache from this repo's SSL manifest (the same files and train/val split as MAE).

    python -m songmae.build_cache --manifest logs/ssl_mae/<run>/manifest.csv --out /scratch/$USER/songmae_cache \\
        --max-train-files-per-bird 100 --max-val-files-per-bird 6

Layout:
  mel.f16          one float16 .npy memmap (n_frames_total, 128): log-mel (songmae/frontend.py), NOT z-scored,
                   5 ms frames along rows
  index.csv        one row per file: path, bird, split, start_row, n_frames, duration_s, native_sr
  stats.json       the dataset-wide z-score (mean / std of every log-mel value of the TRAIN files), as in the paper
  provenance.json  spectrogram parameters, selection, counts
  skipped.csv      files that could not be read (if any)

Every file is loaded exactly as head_label.py loads a song (librosa, 32 kHz, mono, soxr_vhq) and turned into log-mel
with the paper's parameters. Selection: per (bird, split) of the manifest, a random --frac of the files (at least
one), optionally capped by --max-train-files-per-bird / --max-val-files-per-bird (the same rule and seed as
dae/build_cache.py, so the same arguments pick the same files).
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
from songmae.frontend import SPEC_DEFAULT  # noqa: E402

_MEL = None


def _init(spec):
    global _MEL
    import torch
    torch.set_num_threads(1)
    from songmae.frontend import LogMel
    _MEL = LogMel(spec)


def _work(item):
    i, path = item
    try:
        import librosa
        import torch
        x, _ = librosa.load(path, sr=_MEL.spec['sr'], mono=True, res_type='soxr_vhq')
        if len(x) < _MEL.spec['n_fft']:
            raise ValueError(f'too short: {len(x)} samples')
        with torch.no_grad():
            s = _MEL(torch.from_numpy(x))  # (n_mels, T)
        s = s.T.contiguous().numpy()
        if not np.isfinite(s).all():
            raise ValueError('non-finite log-mel')
        return i, s.astype(np.float16), len(x) / _MEL.spec['sr'], None
    except Exception as err:  # noqa: BLE001 (corrupt / empty wav: skipped and listed)
        return i, None, None, repr(err)


def select(df, frac, max_train, max_val, seed):
    """Same as dae/build_cache.select (copied: that module imports ae_pretrain)."""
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
    """Rewrite an .npy header in place to fewer rows and truncate the file (same as dae/build_cache.py)."""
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
    spec = dict(SPEC_DEFAULT)
    F, sr, hop = spec['n_mels'], spec['sr'], spec['hop_length']
    print(f'log-mel: {json.dumps(spec)}', flush=True)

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
    if 'native_sr' in sel:
        print(f'native sample rates of the selection: {sel["native_sr"].value_counts().to_dict()} -> all resampled '
              f'to {sr} Hz (soxr_vhq)', flush=True)

    unk = sel['audio_duration'].isna()
    if unk.any():  # unreadable when the manifest was built (ssl_manifest keep_unreadable, e.g. still uploading)
        import soundfile as sf
        from concurrent.futures import ThreadPoolExecutor

        def probe(f):
            try:
                return sf.info(f).duration
            except Exception:  # noqa: BLE001
                return np.nan
        with ThreadPoolExecutor(16) as ex:
            sel.loc[unk, 'audio_duration'] = list(ex.map(probe, sel.loc[unk, 'audio_file']))
        print(f'{int(unk.sum())} files were unreadable in the manifest: {int(sel.loc[unk, "audio_duration"].notna().sum())} '
              f'readable now; every file is read once below and whatever is valid then goes into the cache', flush=True)

    # upper bound on the frame count (center=True: n_samples // hop + 1); trimmed in place at the end
    n_samp = np.ceil(sel['audio_duration'].fillna(0).to_numpy() * sr).astype(np.int64) + sr // 100
    bound = int((n_samp // hop + 1).sum())
    # room for files still unreadable now that become readable before they are read (2 x the median length each)
    bound += int(sel['audio_duration'].isna().sum() * 2 * np.nanmedian(sel['audio_duration']) * sr / hop)
    need, free = bound * F * 2, shutil.disk_usage(out).free
    print(f'\nallocating <= {bound:,} frames x {F} float16 = {need / 1e9:.2f} GB ({free / 1e9:.0f} GB free at {out}); '
          f'{a.workers} workers', flush=True)
    if free < 1.1 * need:  # a sparse memmap that outgrows the disk dies with SIGBUS mid-write, not an error
        raise SystemExit(f'not enough disk at {out}: need {need / 1e9:.1f} GB (+10 %), {free / 1e9:.1f} GB free')
    mm_path = out / 'mel.f16'
    mm = np.lib.format.open_memmap(mm_path, mode='w+', dtype=np.float16, shape=(bound, F))

    rows, skipped, cursor, t0, audio_s = [], [], 0, time.time(), 0.0
    tot, tot2, tot_n = 0.0, 0.0, 0  # train-split z-score statistics (float64)
    items = list(enumerate(sel['audio_file']))
    with get_context('fork').Pool(a.workers, initializer=_init, initargs=(spec,)) as pool:
        for k, (i, block, dur, err) in enumerate(pool.imap(_work, items, chunksize=2), 1):
            r = sel.iloc[i]
            if err is not None:
                skipped.append({'path': r['audio_file'], 'bird': r['bird'], 'split': r['split'], 'error': err})
                print(f'[WARN] skipped {r["audio_file"]}: {err}', flush=True)
                continue
            t = block.shape[0]
            if cursor + t > bound:  # only a file that grew since it was probed (still being written) can do this
                err = f'longer than when probed ({t} frames): still being written?'
                skipped.append({'path': r['audio_file'], 'bird': r['bird'], 'split': r['split'], 'error': err})
                print(f'[WARN] skipped {r["audio_file"]}: {err}', flush=True)
                continue
            mm[cursor:cursor + t] = block
            if r['split'] == 'train':
                b64 = block.astype(np.float64)
                tot += float(b64.sum())
                tot2 += float((b64 * b64).sum())
                tot_n += b64.size
            rows.append({'path': r['audio_file'], 'bird': r['bird'], 'split': r['split'], 'start_row': cursor,
                         'n_frames': t, 'duration_s': dur, 'native_sr': r.get('native_sr', np.nan)})
            cursor += t
            audio_s += dur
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
    assert check.shape == (cursor, F), (check.shape, cursor)
    del check

    idx = pd.DataFrame(rows)
    idx.to_csv(out / 'index.csv', index=False)
    if skipped:
        pd.DataFrame(skipped).to_csv(out / 'skipped.csv', index=False)
    mean = tot / max(tot_n, 1)
    std = float(np.sqrt(max(tot2 / max(tot_n, 1) - mean * mean, 1e-12)))
    stats = {'mean': mean, 'std': std, 'n_values': tot_n, 'split': 'train',
             '_comment': 'dataset-wide z-score of the log-mel (paper: mean -58.69 / std 20.18 on their own dB scale; '
                         'recomputed here on this corpus, as birdsong_mae does)'}
    (out / 'stats.json').write_text(json.dumps(stats, indent=2))
    prov = {
        'spec': spec, 'n_files': len(idx), 'n_frames': int(cursor), 'F': F, 'dtype': 'float16', 'zscored': False,
        'hours': float(idx['duration_s'].sum() / 3600), 'source': 'BirdSongDeepPipelineRNR songmae/build_cache.py',
        'manifest': str(Path(a.manifest).resolve()),
        'selection': {'frac': a.frac, 'max_train_files_per_bird': a.max_train_files_per_bird,
                      'max_val_files_per_bird': a.max_val_files_per_bird, 'birds': a.birds, 'seed': a.seed},
        'n_skipped': len(skipped), 'build_minutes': round((time.time() - t0) / 60, 2), 'stats': stats,
    }
    (out / 'provenance.json').write_text(json.dumps(prov, indent=2))
    print(f'\nCACHE BUILT {out}: {len(idx)} files ({len(skipped)} skipped), {cursor:,} frames, '
          f'{prov["hours"]:.2f} h, {mm_path.stat().st_size / 1e9:.2f} GB, {prov["build_minutes"]} min\n'
          f'train z-score: mean {mean:.4f}, std {std:.4f}', flush=True)
    print(idx.groupby(['bird', 'split'])['n_frames'].agg(['count', 'sum']).to_string(), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
