__author__ = "Houtan Ghaffari"
__email__ = "houtan.ghaffari@gmail.com"
__version__ = "1.0.0"

import argparse
import json


def get_task_config() -> argparse.Namespace:
    """Parses and validates configuration arguments for the Birdsong Pipeline."""

    parser = argparse.ArgumentParser(
        prog='Birdsong Syllable Detection Pipeline',
        description='Executes SSL, Supervised, or Semi-Supervised training.'
    )

    # system
    sys_group = parser.add_argument_group('System & Environment')
    sys_group.add_argument('-c', '--config', type=str, help='Path to a YAML or JSON (run file) config.')
    sys_group.add_argument('--run-name', type=str, default=None, help='Name of the run directory under log-dir.')
    sys_group.add_argument('--log-dir', type=str, default='logs', help='Root directory for run outputs.')
    sys_group.add_argument('--log-interval', type=int, default=50, help='Log training stats every N steps.')
    sys_group.add_argument('--manifest-path', type=str, default=None,
                           help='Reuse an existing SSL manifest CSV instead of building one from the dataset section.')
    sys_group.add_argument('--device', default='auto', type=str,
                           help='auto: cuda if available, else mps, else cpu; an unavailable device falls back the same way')
    sys_group.add_argument('--train-num-workers', default=8, type=int)
    sys_group.add_argument('--val-num-workers', default=4, type=int)
    sys_group.add_argument('--test-num-workers', default=4, type=int)
    sys_group.add_argument('--unlabeled-num-workers', default=8, type=int)
    sys_group.add_argument('--save-interval', type=int)
    # sys_group.add_argument('--compile', action="store_true", help='Use PyTorch 2.0 torch.compile.')

    # data
    data_group = parser.add_argument_group('Data & Features')
    data_group.add_argument('--canary-df-path', type=str, help='Path to curated canary CSV')
    data_group.add_argument('--bengalese-finch-df-path', type=str, help='Path to curated bengalese finch CSV')
    data_group.add_argument('--custom-df-path', type=str, help='Path to curated custom-format CSV (see prepare_custom_df)')
    data_group.add_argument('--species', type=str, choices=['canary', 'bengalese_finch', 'custom', 'mixed'])
    data_group.add_argument('--bird', type=str, help='Specific individual bird ID for downstream tasks.')
    data_group.add_argument('--sr', default=32000, type=int)
    data_group.add_argument('--n-fft', default=512, type=int)
    data_group.add_argument('--hop-length', default=64, type=int)
    data_group.add_argument('--sample-dur', default=10, type=float, help='Duration in seconds for training crops')
    data_group.add_argument('--unlabeled-sample-dur', default=10, type=float)

    # model
    model_group = parser.add_argument_group('Model Architecture')
    model_group.add_argument('--num-classes', type=int, help='Includes background class (0).')
    model_group.add_argument('--num-clusters', default=1024, type=int, help='For OSC task.')
    model_group.add_argument('--input-dim', default=256, type=int, help='Should match n_fft // 2')
    model_group.add_argument('--hidden-dim', default=512, type=int)
    model_group.add_argument('--num-layers', default=2, type=int)
    model_group.add_argument('--encoder-dropout', default=0.25, type=float)
    model_group.add_argument('--head-dropout', default=0.25, type=float)
    model_group.add_argument('--head-norm', action="store_true")
    model_group.add_argument('--pretrained-path', type=str, default="", help='Path to load pretrained weights.')
    model_group.add_argument('--finetune', action="store_true", help='If False, freezes encoder.')
    model_group.add_argument('--projector-hidden-dim', default=1024, type=int,
                             help='CosFace projector LayerNorm-Linear-GELU-Linear hidden width; 0 = no projector '
                                  '(CosFace directly on the encoder output, the old architecture).')
    model_group.add_argument('--projector-dim', default=256, type=int, help='CosFace projector output dim.')

    # training
    train_group = parser.add_argument_group('Training & Optimization')
    train_group.add_argument('--train-batch-size', default=32, type=int)
    train_group.add_argument('--val-batch-size', default=4, type=int)
    train_group.add_argument('--test-batch-size', default=4, type=int)
    train_group.add_argument('--unlabeled-batch-size', default=32, type=int)
    train_group.add_argument('--optimization-steps', default=10000, type=int)
    train_group.add_argument('--val-frequency', default=100, type=int)
    train_group.add_argument('--metric-to-track', default='f1', type=str)
    train_group.add_argument('--lr', default=1e-3, type=float)
    train_group.add_argument('--min-lr', default=1e-6, type=float)
    train_group.add_argument('--lr-warmup-steps', default=1000, type=int)
    train_group.add_argument('--weight-decay', default=0.001, type=float)
    train_group.add_argument('--adam-beta1', default=0.9, type=float)
    train_group.add_argument('--adam-beta2', default=0.999, type=float)
    train_group.add_argument('--encoder-lr-scale', default=1.0, type=float)
    train_group.add_argument('--grad-clip-norm', type=float, default=1.0)
    train_group.add_argument('--grad-accumulation-steps', default=1, type=int)

    # augmentations
    aug_group = parser.add_argument_group('Augmentations')
    aug_group.add_argument('--augment', action="store_true", help='Enable augmentations during training')
    aug_group.add_argument('--use-bernoulli-noise', action="store_true")
    aug_group.add_argument('--bernoulli-noise-chance', default=0.9, type=float)
    aug_group.add_argument('--use-random-gain', action="store_true")
    aug_group.add_argument('--use-color-noise', action="store_true")
    aug_group.add_argument('--color-noise-chance', default=0.9, type=float)
    aug_group.add_argument('--color-noise-snr-min', default=5.0, type=float, help='coloured-noise SNR range (dB)')
    aug_group.add_argument('--color-noise-snr-max', default=25.0, type=float)
    aug_group.add_argument('--use-gain-db', action="store_true",
                           help='+-gain_db_max signal gain over the noise floor: shifts the coloured-noise SNR; '
                                'no effect on examples without noise (see data/augmentations.py)')
    aug_group.add_argument('--gain-db-max', default=12.0, type=float)
    aug_group.add_argument('--use-random-eq', action="store_true", help='smooth random EQ curve on the power spectrogram')
    aug_group.add_argument('--eq-chance', default=0.5, type=float)
    aug_group.add_argument('--eq-max-db', default=6.0, type=float)
    aug_group.add_argument('--use-reverb', action="store_true", help='synthetic exponential-decay room reverb')
    aug_group.add_argument('--reverb-chance', default=0.3, type=float)
    aug_group.add_argument('--reverb-rt60-min', default=0.05, type=float, help='seconds')
    aug_group.add_argument('--reverb-rt60-max', default=0.3, type=float, help='seconds')
    aug_group.add_argument('--use-tf-mask', action="store_true")
    aug_group.add_argument('--freq-mask-param', default=8, type=int)
    aug_group.add_argument('--time-mask-param', default=8, type=int)
    aug_group.add_argument('--tf-mask-repeats', default=1, type=int)

    # task
    task_group = parser.add_argument_group('Task Specifics')
    task_group.add_argument('--task', type=str,
                            choices=['ssl_mae', 'ssl_osc', 'supervised', 'semi-supervised', 'cosface'])
    task_group.add_argument('--cosface-scale', type=float, default=30.0, help='CosFace logit scale s.')
    task_group.add_argument('--cosface-margin', type=float, default=0.35, help='CosFace additive cosine margin m.')
    task_group.add_argument('--cosface-background', action=argparse.BooleanOptionalAction, default=True,
                            help='Also learn a background (non-syllable) class (default); --no-cosface-background '
                                 'ignores the unannotated frames (old behaviour).')
    task_group.add_argument('--cosface-bg-mode', type=str, default='quiet', choices=['quiet', 'all'],
                            help='background frames: quiet = unannotated AND no energy above cosface_bg_min_hz '
                                 '(data/silence.py; the other unannotated frames are ignored); all = every '
                                 'unannotated frame (old).')
    task_group.add_argument('--cosface-bg-min-hz', type=float, default=2000.0,
                            help='quiet mode: background frames have no energy above this frequency.')
    task_group.add_argument('--cosface-bg-alpha', type=float, default=0.15,
                            help='quiet mode: "no energy" = below floor + alpha (peak - floor) of that band in the '
                                 'song; lower = stricter.')
    task_group.add_argument('--cosface-bg-margin-ms', type=float, default=10.0,
                            help='quiet mode: background frames are at least this far from annotated or loud frames.')
    task_group.add_argument('--cosface-bg-max-ratio', type=float, default=1.0,
                            help='training: at most this many background frames per syllable frame in a batch '
                                 '(random subsample; 0 = no cap). Validation uses all.')
    task_group.add_argument('--cosface-within-bird', action=argparse.BooleanOptionalAction, default=True,
                            help='CosFace negatives only from the same bird (needs classes.json).')
    task_group.add_argument('--best-metric', type=str, default='val_syl_loss', choices=['val_loss', 'val_syl_loss'],
                            help='CosFace best-checkpoint criterion (minimised): frame or per-syllable val loss.')
    task_group.add_argument('--mae-mask-mode', type=str, default='patch', choices=['patch', 'time_span'],
                            help='patch: Bird-MAE random patches; time_span: whole-spectrum time spans (old).')
    task_group.add_argument('--mae-mask-ratio', type=float, default=0.75, help='patch mode: fraction of patches masked')
    task_group.add_argument('--mae-patch-freq-bins', type=int, default=32, help='patch height in linear-frequency bins')
    task_group.add_argument('--mae-patch-frames', type=int, default=80, help='patch width in frames (80 = 160 ms)')
    task_group.add_argument('--mae-span-min-frames', type=int, default=50, help='time_span mode: min span length')
    task_group.add_argument('--mae-span-max-frames', type=int, default=200,
                            help='time_span mode: max span length = period of the span grid')
    task_group.add_argument('--mae-mask-value', type=str, default='token', choices=['token', 'zero'],
                            help='masked cells: learned mask token (per bin) or 0 (old; 0 = silence after min-max)')
    task_group.add_argument('--mae-loss-on', type=str, default='masked', choices=['masked', 'all'],
                            help='reconstruction loss on masked cells only or on all cells (old)')
    task_group.add_argument('--mae-visible-loss-weight', type=float, default=0.0,
                            help='masked mode: loss = masked mean + w * visible mean')
    task_group.add_argument('--mae-norm-target', action='store_true',
                            help='per-patch normalised reconstruction targets (patch grid of mae_patch_*)')
    task_group.add_argument('--confidence-margin', type=float, default=0.95)
    task_group.add_argument('--consistency-loss-weight', type=float, default=1.0)
    task_group.add_argument('--ema-decay-start', type=float, default=0.995)
    task_group.add_argument('--ema-decay-end', type=float, default=0.99998)
    task_group.add_argument('--ema-warmup-steps', type=int, default=5000)

    # we parse config file first, then command line overrides it
    args, _ = parser.parse_known_args()
    dataset_cfg = None
    if args.config:
        with open(args.config, 'r') as f:
            if args.config.endswith('.json'):
                file_config, dataset_cfg = _flatten_json_config(json.load(f))
            else:
                import yaml  # only YAML configs need PyYAML
                file_config = yaml.safe_load(f) or {}
        safe_config = {k.replace('-', '_'): v for k, v in file_config.items()}
        known = {a.dest for a in parser._actions}
        unknown = sorted(set(safe_config) - known)
        if unknown:
            raise ValueError(f"Unknown keys in config {args.config}: {unknown}")
        parser.set_defaults(**safe_config)

    args = parser.parse_args()
    args.dataset = dataset_cfg
    return _validate_and_format_args(args)


def _flatten_json_config(cfg: dict):
    """
    A JSON run file groups options into sections ("system", "model", "training", ...). Sections are
    flattened into argparse keys; keys starting with '_' are comments. The "dataset" section is kept
    as a dict and used to build the SSL manifest (see ssl_manifest.py).
    """
    flat, dataset_cfg = {}, None
    for key, val in cfg.items():
        if key.startswith('_'):
            continue
        if key == 'dataset':
            dataset_cfg = val
        elif isinstance(val, dict):
            flat.update({k: v for k, v in val.items() if not k.startswith('_')})
        else:
            flat[key] = val
    return flat, dataset_cfg


def _validate_and_format_args(args: argparse.Namespace) -> argparse.Namespace:
    from device_utils import pick_device
    args.device = pick_device(args.device)  # the configs say "cuda": on a Mac this becomes mps (or cpu)
    assert args.task in ['ssl_mae', 'ssl_osc', 'supervised', 'semi-supervised', 'cosface'], args.task
    if args.task == 'cosface' and not (args.dataset or args.manifest_path):
        raise ValueError("Task 'cosface' needs a 'dataset' section with annotations (or --manifest-path segments.csv).")
    if args.task in ['ssl_mae', 'ssl_osc', 'cosface'] and (args.dataset or args.manifest_path):
        args.species = 'custom'  # the run's own manifest replaces the public datasets
    assert args.species in ['canary', 'bengalese_finch', 'custom', 'mixed'], args.species

    if args.task in ['supervised', 'semi-supervised']:
        if not args.bird:
            raise ValueError(f"Task '{args.task}' requires the '--bird' argument to target a specific individual.")

    if args.use_gain_db and (not args.use_color_noise or args.color_noise_chance <= 0):
        print("[WARN] use_gain_db is on but coloured noise is off (use_color_noise false or color_noise_chance 0): "
              "the gain only acts through the noise SNR, so it has no effect.")

    return args
