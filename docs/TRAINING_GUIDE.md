# Training guide: pipeline update of 2026-12-06

This guide summarises the pipeline changes and shows how to run every training and evaluation step.
The pipeline has two stages:

1. **Self-supervised pretraining (stage 1)** on unlabelled song: MAE or OSC.
2. **CosFace fine-tuning (stage 2)** of the whole encoder on the labelled birds.

The **encoder output** is the foundation embedding. The CosFace projector output is a separate,
syllable-categorical view.

All commands run from the repo root with the `birdsong_ssl` conda env
(`conda activate /home/labs/yardenc/karby/.conda/envs/birdsong_ssl`).

---

## 1. What changed

| # | Change | Where | Config keys (defaults) |
|---|---|---|---|
| 2a | **CosFace negatives only within the same bird.** A frame competes only against its own bird's syllable types. Bird A's syllable 1 and bird B's syllable 4 are no longer pushed apart, so cross-bird look-alikes may share a location. | `models/cosface.py`, `engine/cosface_trainer.py` | `cosface_within_bird` (true) |
| 3a | **Channel augmentations** for all three trainers (CosFace, MAE input, both OSC views), in this order: reverb → coloured noise → STFT → random EQ → dB → min-max. Noise has probability 0.2. The ±12 dB gain widens the noise SNR (see §3). | `data/augmentations.py`, `data/birdsong_datasets.py` | `use_color_noise`, `color_noise_chance` (0.2 in the new configs), `color_noise_snr_min/max` (5/25), `use_gain_db`, `gain_db_max` (12), `use_random_eq`, `eq_chance` (0.5), `eq_max_db` (6), `use_reverb`, `reverb_chance` (0.3), `reverb_rt60_min/max` (0.05/0.3 s) |
| 4 | **CosFace on a projector head**: LayerNorm → Linear 1024 → GELU → Linear 256. The encoder output stays the foundation embedding. The eval scripts take `--features encoder` (default) or `--features projector`. | `models/cosface.py`, `embed.py` | `projector_hidden_dim` (1024; 0 = old architecture), `projector_dim` (256) |
| 5 | **Bird-MAE masking**: 75 % of 160 ms × 2 kHz patches are masked, filled with a learned mask token, and the loss covers masked cells only. A long-span alternative (160–600 ms time spans) is also available. **OSC** is now a full competing stage 1, with run_dir logging, validation and an EMA-teacher checkpoint. | `data/birdsong_datasets.py`, `models/ssl.py`, `engine/ssl_trainer.py` | `mae_mask_mode` (patch / time_span), `mae_mask_ratio` (0.75), `mae_patch_freq_bins` (32), `mae_patch_frames` (80), `mae_span_min/max_frames` (50/200; 80/300 in the span config), `mae_mask_value` (token / zero), `mae_loss_on` (masked / all), `mae_visible_loss_weight` (0), `mae_norm_target` (false) |
| 6 | **Per-syllable validation loss.** Each syllable counts once, whatever its length: frames are pooled per annotated segment, then scored. The best checkpoint is selected by it. Training loss stays frame-level. | `engine/cosface_trainer.py` | `best_metric` (val_syl_loss / val_loss) |
| 6b | **1.5 s context.** Training crops are 1.5 s. Validation, `embed.py`, `zero_shot_label.py` and `visualize_results.py` see 1.5 s windows: 1.0 s core plus 0.25 s context on each side, min-max normalised per window like a training crop. All four share one windowing function. | `data/windowing.py` | `sample_dur: 1.5` in the new configs; scripts: `--context-s`, `--legacy-window` |
| 7 | **Silence-aware background class** (on by default). CosFace also learns a background prototype, but only from unannotated frames with no energy above 2 kHz, at least 10 ms from any annotated or loud frame. Other unannotated frames (possibly unlabelled syllables) are ignored. In training, background frames are capped at 1 per syllable frame. New validation metrics: `val_frame_acc_syllables`, `val_bg_recall`, `val_syl_as_bg`. `head_label.py` uses the same rule for its background class. | `data/silence.py`, `data/birdsong_datasets.py`, `engine/cosface_trainer.py` | `cosface_background` (true), `cosface_bg_mode` (quiet / all), `cosface_bg_min_hz` (2000), `cosface_bg_alpha` (0.15), `cosface_bg_margin_ms` (10), `cosface_bg_max_ratio` (1.0) |
| 8 | **Device fallback**: `device` cuda → mps → cpu. A config that says `"cuda"` runs on a Mac's GPU (mps, float32). | `device_utils.py`, `config.py`, scripts | `device` (auto) |

New CosFace validation metrics in `history.csv` and the learning curves:

| Metric | Meaning |
|---|---|
| `val_syl_loss` / `val_syl_acc` / `val_syl_macro_f1` / `val_syl_n` | per-syllable loss, accuracy, macro-F1 and syllable count |
| `val_loss` / `val_frame_acc` | within-bird frame metrics |
| `val_loss_global` / `val_frame_acc_global` | the old global definition, kept for comparison with earlier runs |
| `proto_xbird_nn_angle_deg` | angle from each prototype to the nearest prototype of another bird: shows whether look-alikes from different birds come together |

New MAE/OSC metrics:

| Metric | Meaning |
|---|---|
| `mask_frac` | realised mask fraction (MAE) |
| `val_clusters_used`, `val_assign_entropy` | cluster usage (OSC) |

## 2. New run configs (`configs/runs/`)

| Config | Stage | What |
|---|---|---|
| `ssl_mae_patch_8birds.json` | 1 | MAE, Bird-MAE patch masking (main candidate) |
| `ssl_mae_span_8birds.json` | 1 | MAE, long time-span masking 160–600 ms (the "longer spans" variant) |
| `ssl_osc_8birds.json` | 1 | OSC (online syllable clustering), competing stage 1 |
| `cosface_8birds_proj.json` | 2 | CosFace with projector, within-bird negatives, per-syllable checkpoint selection; pass the stage-1 checkpoint on the command line |
| `*_tiny_*.json` | 1/2 | 2-bird smoke tests (minutes on a GPU; tens of minutes on CPU) |

The three stage-1 configs share the same data, steps (10k), crops (1.5 s) and augmentations, so their results
can be compared directly. Earlier configs (`ssl_mae_8birds.json`, `cosface_*birds.json`, ...) were not
edited. See §3 for what changes if you re-run them with the new code.

## 3. Things to know before launching

- **±12 dB gain only acts through the noise.** Inputs are per-recording min-max-normalised dB spectrograms,
  so a waveform gain on its own is removed by the normalisation.
  - The gain is therefore implemented as signal gain against a fixed noise floor: when noise is added, the
    SNR is drawn from 5–25 dB and shifted by ±12 dB, giving roughly −7 to 37 dB in total.
  - The 80 % of examples without noise are unaffected by the gain.
  - OSC configs also turn on the legacy spectrogram gain (`use_random_gain`), so that its two views differ
    enough.
- **MAE**: reverb and EQ are applied identically to input and target. Noise is applied to the input only, so
  the model is not asked to undo random channel effects it cannot see.
- **Held-out bird**: the 8-bird configs train on llb11 (and llb3, llb16) in both stages. The earlier llb11
  zero-shot numbers were measured on a bird neither stage had seen, so new llb11 results are not comparable
  with them. To keep a truly held-out bird, remove it from the `dataset.birds` section of **both** the
  stage-1 and stage-2 configs (in copies).
- **`ssl_mae_8birds.json` (your file) cannot build its manifest.** LSF job 202797 failed with
  `No wav files for bird rb4459`. rb4459, llb11 and llb16 keep their wavs directly in the bird folder, not
  under `chop_data/wav/`. The new 8-bird configs set `"include_glob": "*.wav"` for these birds. Add the same
  to `ssl_mae_8birds.json` if you still want to run it.
- **Changed defaults** (only matter if you re-run older configs):

  | Stage | New defaults | Settings that restore the old behaviour |
  |---|---|---|
  | CosFace | within-bird negatives, projector, silence-aware background, checkpoint by `val_syl_loss`, windowed validation | `"cosface_within_bird": false, "projector_hidden_dim": 0, "best_metric": "val_loss", "cosface_background": false` (windowed validation has no switch) |
  | MAE | patch masking, mask token, masked-only loss | `"mae_mask_mode": "time_span", "mae_mask_value": "zero", "mae_loss_on": "all"` |

  MAE `val_loss` is now masked-only and CosFace `val_loss` is within-bird, so neither is comparable with old
  histories. Compare CosFace runs with `val_loss_global`.
- **OSC checkpoints**: `state_dict` holds the EMA teacher and `student_state_dict` holds the student. OSC has
  no reliable validation criterion, so `best_OSC_state_*.pt` is simply the final teacher. Periodic `step(N)_*`
  checkpoints are also saved.
- **Old outputs are safe.** The eval scripts' default output folders now end in `_win1.5s` (or the run's
  sample_dur), plus `_projector` when `--features projector` is used. `--legacy-window` reproduces old
  embeddings exactly (checked: max |diff| = 0).
- **Untested on GPU.** All changes were smoke-tested on CPU only, with tiny configs and 2–6 steps. Watch
  the first full runs (loss, `mask_frac`, cluster usage, `val_syl_*`).

## 4. How to run each training task

On a GPU node through LSF, `lsf/train.lsf` takes the run file in `RUN`. Extra `main.py` arguments go in
`EXTRA_ARGS`, which is new. Jobs write to `logs/<task>/<run_name>_<timestamp>/`, with `train.log`,
`history.csv`, `learning_curves.png`, `progress.json`, checkpoints and `config.json`. LSF stdout/stderr go to
`logs/lsf/<jobid>.*`.

```bash
mkdir -p logs/lsf
```

### 4.1 Stage 1: self-supervised pretraining (three competing runs)

```bash
# MAE, Bird-MAE patch masking
RUN=configs/runs/ssl_mae_patch_8birds.json bsub -env "all" < lsf/train.lsf
# MAE, long time-span masking
RUN=configs/runs/ssl_mae_span_8birds.json  bsub -env "all" < lsf/train.lsf
# OSC
RUN=configs/runs/ssl_osc_8birds.json       bsub -env "all" < lsf/train.lsf
```

Interactively on a GPU node: `python main.py -c configs/runs/ssl_mae_patch_8birds.json`. Any key can be
overridden on the command line, e.g. `--optimization-steps 20000 --run-name mae_patch_20k`.

The first run of each config builds `manifest.csv` by reading every file's duration, which takes about 25 min
for ~60k files. To reuse a manifest from an earlier run with the same dataset section, pass
`EXTRA_ARGS="--manifest-path logs/ssl_mae/<run>/manifest.csv"`.

Outputs:
- `logs/ssl_mae/mae_patch_8birds_<ts>/best_MAE_state_custom_<ts>.pt`, selected by masked val loss.
- `logs/ssl_osc/osc_8birds_<ts>/best_OSC_state_custom_<ts>.pt`, the final EMA teacher.

Check before using a checkpoint:
- MAE: the val loss is still falling or has plateaued, and `mask_frac` is ≈ 0.75 (patch) or ≈ 0.5 (span).
- OSC: `val_clusters_used` stays well above a handful, i.e. the clusters have not collapsed.

### 4.2 Stage 2: CosFace fine-tuning from each stage-1 checkpoint

Use the same config and seed for every stage-1 encoder. Only `--pretrained-path` and `--run-name` change:

```bash
RUN=configs/runs/cosface_8birds_proj.json \
EXTRA_ARGS="--pretrained-path logs/ssl_mae/mae_patch_8birds_<ts>/best_MAE_state_custom_<ts>.pt --run-name cosface_8birds_proj_from_mae_patch" \
bsub -env "all" < lsf/train.lsf

RUN=configs/runs/cosface_8birds_proj.json \
EXTRA_ARGS="--pretrained-path logs/ssl_mae/mae_span_8birds_<ts>/best_MAE_state_custom_<ts>.pt --run-name cosface_8birds_proj_from_mae_span" \
bsub -env "all" < lsf/train.lsf

RUN=configs/runs/cosface_8birds_proj.json \
EXTRA_ARGS="--pretrained-path logs/ssl_osc/osc_8birds_<ts>/best_OSC_state_custom_<ts>.pt --run-name cosface_8birds_proj_from_osc" \
bsub -env "all" < lsf/train.lsf
```

- Only `encoder.*` weights are transferred. The projector and prototypes start fresh.
- `run_cosface` raises an error if `--pretrained-path` loads no encoder weights.
- A baseline without stage 1: leave out `--pretrained-path`, e.g. `--run-name cosface_8birds_proj_scratch`.
  This shows how much stage 1 contributes.

Outputs: `logs/cosface/<run_name>_<ts>/` with `best_CosFace_state_custom_<ts>.pt` (selected by
`val_syl_loss`), `classes.json`, `segments.csv`, `manifest.csv` and `history.csv`.

Things to watch:
- `val_syl_acc` and `val_syl_macro_f1`.
- `val_acc_<bird>`, the per-bird accuracy.
- `proto_xbird_nn_angle_deg`: whether syllable types of different birds come together.

### 4.3 Evaluation (same commands for every run)

```bash
# Embeddings: per file and per annotated syllable. Encoder by default; add --features projector for CosFace runs.
python embed.py --run-dir logs/cosface/<run> --birds RO \
    --annotations /home/labs/yardenc/vak/data/RO/RO_annotation_RO_merged_2310.json

# UMAP plots + kNN / linear-probe accuracy of syllable labels for one bird
python visualize_results.py --run-dir logs/cosface/<run> --bird LR06 \
    --annotations /home/labs/yardenc/vak/data/LR06/LR06_annotation_LR06_Ofek_oct26.json

# Zero-shot labelling of a bird (segment -> embed -> cluster), scored on a few annotated songs (GPU via LSF)
ARGS="--run-dir logs/cosface/<run> --bird llb11 --audio-glob '/home/labs/yardenc/vak/data/llb11/*.wav' \
  --eval-annotations annotations/llb11_annotation.json" bsub -env "all" < lsf/zero_shot.lsf
```

Shared options of the three scripts:

| Option | Effect |
|---|---|
| `--features encoder\|projector` | which output is embedded |
| `--context-s` | context per window side; default 0.25 s |
| `--legacy-window` | old windowing (core = the run's sample_dur, 3 s for the old runs; 0.5 s context; per-song normalisation), to regenerate old results |

They also run on stage-1 runs (`--run-dir logs/ssl_mae/<run>` or `logs/ssl_osc/<run>`), encoder features only.

### 4.4 Smoke tests

On a GPU these take minutes. On CPU, add the flags below and expect tens of minutes:

```bash
CPU="--device cpu --train-num-workers 0 --val-num-workers 0 --optimization-steps 4 --lr-warmup-steps 2"
python main.py -c configs/runs/ssl_mae_patch_tiny_2birds.json $CPU
python main.py -c configs/runs/ssl_mae_span_tiny_2birds.json  $CPU
python main.py -c configs/runs/ssl_osc_tiny_2birds.json       $CPU --ema-warmup-steps 2
python main.py -c configs/runs/cosface_tiny_proj.json         $CPU \
    --pretrained-path logs/ssl_mae/<tiny run>/best_MAE_state_custom_<ts>.pt
```

## 5. Suggested comparison protocol

1. Train the three stage-1 configs with the same number of steps.
2. Run stage 2 (`cosface_8birds_proj.json`, same seed) from each stage-1 checkpoint and from scratch.
3. Run the same `embed.py` / `visualize_results.py` / `zero_shot_label.py` commands on every stage-1 and
   stage-2 run. For stage 2, use both `--features encoder` and `--features projector`.
4. Compare:
   - `val_syl_acc` and `val_syl_macro_f1` (stage 2);
   - zero-shot ARI and macro-F1 on a bird held out of both stages (see §3);
   - kNN and linear-probe accuracy from `visualize_results.py`.

   The encoder-vs-projector gap shows how much within-type variation the projector absorbs.

Known limitations, not changed in this update:
- In time-span masking (`ssl_mae_span_8birds.json`), frames before the first span start of a crop are never
  masked, so masking is not uniform across the crop. Patch masking has no such bias.
- Training batches are sampled by song, not bird-balanced, so the bird with the most labelled songs dominates
  the CosFace loss. In the old 4-bird manifest that was RO (882 training songs vs 40 for LR06). Check the
  per-bird counts in the `[DATA]` lines of `train.log`.
- CosFace prototypes start random, not from class means.
