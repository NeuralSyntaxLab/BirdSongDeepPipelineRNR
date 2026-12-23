__author__ = "Houtan Ghaffari"
__email__ = "houtan.ghaffari@gmail.com"
__version__ = "1.0.0"

import argparse
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np

from .birdsong_datasets import IGNORE_LABEL_ABOVE, SSLDataset, BirdSongDataset, OSCDataTransforms, MAEDataTransforms, DataTransforms
from .augmentations import channel_augment_from_args


def _prepare_split_df(df_split: pd.DataFrame) -> pd.DataFrame:
    """
    Helper function to reset indices, convert strings to bytes to prevent memory leaks,
    and recreate the multi-level index required by the BirdSongDataset.
    """
    if df_split.empty:
        return df_split

    # reset indices to remove gaps from splitting
    df_split = df_split.reset_index(drop=True)

    # this is to prevent memory leak in data loader workers
    df_split['audio_file'] = df_split['audio_file'].astype(np.bytes_)

    # recreate multi-level indexing based on unique audio files
    df_split['file_id'] = pd.factorize(df_split['audio_file'])[0]
    df_split['row_id'] = df_split.index

    return df_split.set_index(['file_id', 'row_id'])


def _fix_val_set(df: pd.DataFrame) -> pd.DataFrame:
    """Validation files the manifest could not read (audio_duration NaN, e.g. still uploading) are probed once, now:
    the readable ones join with their current length, the rest are left out, so the validation set stays the same
    for the whole run (the training set takes them whenever they become readable, see SSLDataset)."""
    unk = df['audio_duration'].isna()
    if not unk.any():
        return df
    import concurrent.futures
    import soundfile as sf

    def probe(f):
        try:
            return sf.info(f).duration
        except Exception:  # noqa: BLE001
            return float('nan')
    with concurrent.futures.ThreadPoolExecutor(16) as ex:
        df.loc[unk, 'audio_duration'] = list(ex.map(probe, df.loc[unk, 'audio_file']))
    ok = df['audio_duration'] > 0
    print(f'[DATA] validation: {int(unk.sum())} files were unreadable in the manifest, {int((unk & ok).sum())} readable '
          f'now and used, {int((~ok).sum())} left out of the validation set', flush=True)
    return df[ok].reset_index(drop=True)


def get_ssl_val_loader(args: argparse.Namespace):
    """Loader over the manifest's 'val' files (deterministic crops), or None if there are none."""
    path = getattr(args, 'custom_df_path', None)
    if args.species != 'custom' or not path:
        return None
    df = pd.read_csv(path, index_col=[0, 1])
    if 'split' not in df.columns or not (df['split'] == 'val').any():
        return None
    df = df[df['split'] == 'val'][['audio_file', 'audio_duration']].drop_duplicates().reset_index(drop=True)
    df = _fix_val_set(df)
    df['audio_file'] = df['audio_file'].astype(np.bytes_)
    val_set = SSLDataset(df, sample_dur=args.sample_dur, sr=args.sr, random_offset=False)
    return DataLoader(val_set, batch_size=args.val_batch_size or args.train_batch_size, shuffle=False,
                      num_workers=args.val_num_workers or 0, collate_fn=val_set.collate_fn)


def get_dataloaders(args: argparse.Namespace):
    """Routes dataset initialization based on args.task."""

    if args.task in ['ssl_osc', 'ssl_mae']:  # SSL Tasks
        dfs = []
        species_list = ['canary', 'bengalese_finch'] if args.species == 'mixed' else [args.species]
        custom_path = getattr(args, 'custom_df_path', None)
        if args.species == 'mixed' and custom_path:
            species_list.append('custom')

        for sp in species_list:
            if sp == 'canary':
                df = pd.read_csv(args.canary_df_path, index_col=[0, 1])
            elif sp == 'bengalese_finch':
                df = pd.read_csv(args.bengalese_finch_df_path, index_col=[0, 1])
            elif sp == 'custom':
                df = pd.read_csv(args.custom_df_path, index_col=[0, 1])
            else:
                raise ValueError(f"Species {sp} is not recognized for SSL.")

            # for SSL tasks, we only need 'audio_file' and 'audio_duration' fields.
            # we remove multi-index/row duplicates to keep only one row per file.
            if 'split' in df.columns and sp == 'custom':
                df = df[df['split'] != 'val']  # held-out files are used by get_ssl_val_loader
            df_ssl = df[['audio_file', 'audio_duration']].drop_duplicates().reset_index(drop=True)
            df_ssl['audio_file'] = df_ssl['audio_file'].astype(np.bytes_)
            dfs.append(df_ssl)

        df = pd.concat(dfs, ignore_index=True)
        assert not df.empty, "dataframe is empty!"

        train_set = SSLDataset(df, sample_dur=args.sample_dur, sr=args.sr)
        train_loader = DataLoader(train_set, batch_size=args.train_batch_size, shuffle=True, drop_last=True,
                                  num_workers=args.train_num_workers, collate_fn=train_set.collate_fn,
                                  persistent_workers=args.train_num_workers > 0)

        if args.task == 'ssl_osc':
            data_transforms = OSCDataTransforms(
                sr=args.sr, n_fft=args.n_fft, hop_length=args.hop_length, use_random_gain=args.use_random_gain,
                use_bernoulli_noise=args.use_bernoulli_noise, bernoulli_noise_chance=args.bernoulli_noise_chance,
                channel_aug=channel_augment_from_args(args))

        elif args.task == 'ssl_mae':
            data_transforms = MAEDataTransforms(
                sr=args.sr, n_fft=args.n_fft, hop_length=args.hop_length, use_random_gain=args.use_random_gain,
                use_bernoulli_noise=args.use_bernoulli_noise, bernoulli_noise_chance=args.bernoulli_noise_chance,
                mask_mode=args.mae_mask_mode, mask_ratio=args.mae_mask_ratio, patch_frames=args.mae_patch_frames,
                patch_bins=args.mae_patch_freq_bins, span_min_frames=args.mae_span_min_frames,
                span_max_frames=args.mae_span_max_frames, channel_aug=channel_augment_from_args(args))

        return train_loader, data_transforms.to(args.device)

    # Supervised and Semi-Supervised Tasks
    if args.species == 'canary':
        df = pd.read_csv(args.canary_df_path, index_col=[0, 1])
    elif args.species == 'bengalese_finch':
        df = pd.read_csv(args.bengalese_finch_df_path, index_col=[0, 1])
    elif args.species == 'custom':
        df = pd.read_csv(args.custom_df_path, index_col=[0, 1])
    else:
        raise ValueError(f'Species {args.species} is not recognized')

    # filter the df based on 'bird' column to have only files for the specific individual
    if not hasattr(args, 'bird') or args.bird is None:
        raise ValueError("args.bird must be specified for supervised tasks.")

    df = df[df['bird'] == args.bird].copy()
    if df.empty:
        raise ValueError(f"No data found for bird: {args.bird}!")

    train_df = _prepare_split_df(df[df['split'] == 'train'])
    test_df = _prepare_split_df(df[df['split'] == 'test'])
    val_df = _prepare_split_df(df[df['split'] == 'val'])

    n_valid = lambda d: d.label[d.label <= IGNORE_LABEL_ABOVE].unique().shape[0]  # ignored labels don't count
    assert n_valid(train_df) == n_valid(test_df)
    num_classes = n_valid(train_df) + 1  # +1 for background class

    train_set = BirdSongDataset(train_df, sample_dur=args.sample_dur, sr=args.sr, hop_length=args.hop_length, crop=True)
    train_loader = DataLoader(train_set, batch_size=args.train_batch_size, shuffle=True, persistent_workers=True,
                              collate_fn=train_set.collate_fn, num_workers=args.train_num_workers)

    test_set = BirdSongDataset(test_df, sr=args.sr, hop_length=args.hop_length, test=True)
    test_loader = DataLoader(test_set, batch_size=args.test_batch_size, shuffle=False, persistent_workers=False,
                             collate_fn=test_set.collate_fn, num_workers=args.test_num_workers)

    if not val_df.empty:
        val_set = BirdSongDataset(val_df, sr=args.sr, hop_length=args.hop_length, test=True)
        val_loader = DataLoader(val_set, batch_size=args.val_batch_size, shuffle=False, collate_fn=val_set.collate_fn,
                                num_workers=args.val_num_workers, persistent_workers=True)
        assert n_valid(val_df) == n_valid(test_df)
    else:
        val_loader = None

    data_transforms = DataTransforms(
        sr=args.sr, n_fft=args.n_fft, hop_length=args.hop_length, use_bernoulli_noise=args.use_bernoulli_noise,
        use_random_gain=args.use_random_gain, use_color_noise=args.use_color_noise, use_tf_mask=args.use_tf_mask,
        color_noise_chance=args.color_noise_chance, bernoulli_noise_chance=args.bernoulli_noise_chance,
        freq_mask_param=args.freq_mask_param, time_mask_param=args.time_mask_param,
        tf_mask_repeats=args.tf_mask_repeats).to(args.device)

    if args.task == 'supervised':
        return train_loader, val_loader, test_loader, data_transforms, num_classes

    # for Semi-Supervised
    unlabeled_set = BirdSongDataset(test_df, sample_dur=args.unlabeled_sample_dur, sr=args.sr,
                                    hop_length=args.hop_length,
                                    crop=True)
    unlabeled_loader = DataLoader(unlabeled_set, batch_size=args.unlabeled_batch_size, shuffle=True,
                                  persistent_workers=True, collate_fn=unlabeled_set.collate_fn,
                                  num_workers=args.unlabeled_num_workers, drop_last=True)

    return train_loader, val_loader, test_loader, data_transforms, unlabeled_loader, num_classes
