# DAE stage 1: ae_pretrain's denoising autoencoder on this repo's data

This guide covers training the denoising autoencoder (DAE) from the sibling `ae_pretrain` repository on the same
8-bird data as MAE. The trained DAE is then scored with the same `head_label.py` evaluation as MAE.

## What is compared

| | MAE (`ssl_mae`, this repo) | DAE (`ssl_dae`, ae_pretrain) |
|---|---|---|
| input | 32 kHz, STFT 512/64 (2 ms frames), 256 bins 0–16 kHz, dB min-max per 1.5 s window | 44.1 kHz, STFT 256/64 (1.45 ms frames), 56 bins 689–10,164 Hz, dB re the file's in-band p99.5, clipped to [−62.5, 0], global mean/std |
| encoder | 2-layer BiLSTM (MLP-RNN), 512-D per frame, context = the whole 1.5 s window | 4 conv blocks (3×3), frequency pooled 56→7, no normalisation, **16-D per frame, receptive field 9 frames = 13 ms** |
| objective | reconstruct 75 % masked 160 ms × 2 kHz patches | denoise (coloured noise, SNR 10–35 dB) + predict the clean frames ±4, 8, 16, 24 (±35 ms) from z[t] alone |
| training | 20k steps × 64 × 1.5 s crops | 32k steps × 64 × 0.37 s chunks, lr 4e-3 cosine, 80 % song chunks |
| data | `logs/ssl_mae/mae_patch_8birds_2026_12_08_04_10_42/manifest.csv` (8 birds, its train/val split) | same manifest and split; `--frac` of every (bird, split) group |

The DAE recipe is ae_pretrain's released one (variant `C_pred_o4to24_nomask`, the encoder in
`ae_pretrain/dae_embed`). `configs/dae/dae_8birds.yaml` contains it verbatim. Only the cache path, the output
directory and the run name are filled in per run.

Evaluation is identical for both encoders: `head_label.py --train-only` on RO (in neither pretraining set) with
`RO_annotation_RO_nadave_haya_merged_07122026.json`. Both use the same seed and the same held-out songs. Segments are
mean-pooled, a logistic-regression head is fitted on them, and a learned frame segmenter is trained alongside. The
segmentation, the gold frames and the background class come from this repo's 32 kHz spectrogram in both cases. Only
the frame embeddings differ.

## How it is wired

- `ae_pretrain` code runs **unchanged** from `../ae_pretrain` (or `$AE_PRETRAIN_ROOT`). Its `data.*` and `train.*`
  modules run as subprocesses with cwd = `ae_pretrain`. Its standardizer loads TNT's `FramesStandardizer` from
  `$AE_TNT_SOURCE` (default: `/home/labs/yardenc/yaelhe/projects/TNT/train_canary_songs.py`).
- `dae/build_cache.py` writes an ae_pretrain cache (`spec.f16`, `index.csv`) from this repo's manifest, using
  ae_pretrain's own spectrogram code.
- `dae/encoder.py` is how head_label / zero_shot_label use a trained DAE. It takes the song's waveform, computes the
  DAE spectrogram, encodes it, and linearly interpolates the 16-D codes onto this repo's 2 ms frame grid.
  `embed.load_encoder` returns it for `task: ssl_dae`, and `zero_shot_label.embed_song` calls its `embed_wave`.
  `embed.py`, `visualize_results.py` and `embedding_explorer` still expect a window encoder: they do not support
  DAE runs yet.
- The cache is built on the GPU node's local `/scratch` and deleted at the end of the job. It never uses the
  lab's quota. It costs ~0.28 GB per hour of audio; all 360 h would be ~100 GB.

## Running

Smoke test (6 train + 2 val files per bird, 300 steps, RO head on 60 songs, labels 3 songs):

```bash
mkdir -p logs/lsf && DAE_ARGS="--config configs/dae/dae_tiny.yaml --max-train-files-per-bird 6 \
  --max-val-files-per-bird 2 --eval-args '--max-train-songs 60' --label-dates 2026-12-08 --label-max-songs 3" \
  bsub -env "all" -J dae_smoke -W 1:00 < lsf/dae_pipeline.lsf
```

Full run (32k steps). `--frac 0.25` takes a quarter of every bird's files: ~90 h, ~25 GB of cache, ~2.4× the
corpus the recipe was tuned on. The 32k × 64 chunks cover ~211 h of audio in total, so more data mostly goes unseen.

```bash
DAE_ARGS="--config configs/dae/dae_8birds.yaml --frac 0.25" \
  bsub -env "all" -J dae_8birds -W 6:00 < lsf/dae_pipeline.lsf
```

Interactively on a GPU node: `python -m dae.run_pipeline --config configs/dae/dae_8birds.yaml --frac 0.25
--cache-dir /scratch/$USER/dae_cache`. To resume after a kill, add `--run-dir logs/ssl_dae/<run>`. Finished steps
are skipped, training resumes from `last.pt`, and the cache is rebuilt if it is gone.

## Outputs: `logs/ssl_dae/<run_name>_<timestamp>/`

| file | what |
|---|---|
| `best.pt`, `last.pt`, `history.json` | ae_pretrain's training outputs (best = lowest fixed-seed val loss) |
| `best_DAE_state_<ts>.pt` | exported encoder: weights + standardizer + spectrogram-config hash |
| `config.json` | `task: ssl_dae` + this repo's frame grid, so head_label / zero_shot_label can use the run |
| `train_config.yaml`, `cache_info/` | the exact training config and the cache's index / provenance / activity / standardizer |
| `check_chain.csv` | DAE codes from the native 44.1 kHz WAV vs from the 32 kHz waveform head_label passes; time alignment of the codes on the 2 ms grid (best lag, ms) |
| `heads/RO_nadave_haya_07122026/` | the RO head (same files as MAE's head: metrics.json, per_class.csv, metrics_plots.png, ...) |
| `summary.json`, `pipeline.json`, `logs/*.log` | training summary + head metrics; arguments and step timings; each step's output |

The run dir works with head_label like any other run, e.g. labelling:
`python head_label.py --run-dir logs/ssl_dae/<run> --bird RO --data-dir /home/labs/yardenc/vak/data
--head logs/ssl_dae/<run>/heads/RO_nadave_haya_07122026 --dates 2026-12-08:2026-12-31`.

## Comparing DAE and MAE

Three tools, all run from the repo root:

- `lsf/ro_heads.lsf` trains the RO head for several runs with the same songs and split. `HEAD_ARGS` passes extra
  `head_label.py` options. The `--pool` option sets how a segment's frames become one vector:
  `mean` (the default and the original behaviour), `stats` (mean, std, the mean of each third, log length;
  5 D + 1 dims) or `stats_ctx` (stats plus the mean of the 50 ms before and after; 7 D + 1). The head stores its
  pooling, and labelling uses the same one.

  ```bash
  RUN_DIRS="logs/ssl_dae/<run> logs/ssl_mae/mae_patch_8birds_2026_12_08_04_10_42" \
    HEAD=RO_nadave_haya_07122026_stats HEAD_ARGS="--pool stats" bsub -env "all" -J ro_heads < lsf/ro_heads.lsf
  ```

- `compare_encoders.py` (via `lsf/compare_encoders.lsf`) embeds 150 annotated songs of each of 10 birds. It writes
  linear and kNN probes per bird (5-fold CV, grouped by song), one UMAP per bird coloured and labelled by syllable
  type, and a pooling comparison.
- `python -m dae.report` draws the DAE training curves, the RO-head metrics per pooling, per-label F1, confusion
  matrices and one annotated example song. The example song shows both heads' labels, the DAE's denoising and both
  encoders' codes.

```bash
RUNS="MAE=logs/ssl_mae/mae_patch_8birds_2026_12_08_04_10_42 DAE=logs/ssl_dae/<run>" DAE_RUN=logs/ssl_dae/<run> \
  OUT=logs/compare/dae_vs_mae REPORT_ARGS="--heads RO_nadave_haya_07122026 RO_nadave_haya_07122026_stats" \
  bsub -env "all" -J compare_enc < lsf/compare_encoders.lsf
```

### Results (2026-12-19, run `dae_8birds_2026_12_19_21_16_51`, `--frac 0.25`, 32k steps)

RO head (320 train / 80 held-out songs, the same for both encoders):

| pooling | encoder | syllable acc | macro F1 | balanced acc | end-to-end acc | learned segments 1:1 |
|---|---|---|---|---|---|---|
| mean | MAE | 0.959 | 0.948 | 0.952 | 0.963 | 0.905 |
| mean | DAE | 0.945 | 0.893 | 0.885 | 0.954 | 0.920 |
| stats | MAE | 0.959 | 0.950 | 0.950 | 0.965 | 0.905 |
| stats | DAE | 0.954 | 0.924 | 0.915 | 0.960 | 0.920 |
| stats_ctx | MAE | 0.959 | 0.947 | 0.946 | 0.964 | 0.905 |
| stats_ctx | DAE | 0.957 | 0.933 | 0.927 | 0.964 | 0.920 |

Probes on 10 birds (mean over birds, linear accuracy / macro F1): spectrogram 0.869 / 0.669; MAE mean 0.933 / 0.833;
DAE mean 0.907 / 0.740; DAE stats 0.924 / 0.806. MAE leads on every bird. The DAE gains the most from richer pooling.
Its learned segmenter cuts syllables more cleanly than MAE's. The remaining RO gap is in the 13 family
(13, 113, 131, 133).

Scaling did not help. Run `dae_8birds_f50_s64k_2026_12_20_01_02_54` used twice the data (`--frac 0.5`) and twice the
steps (64k). With mean pooling it scored slightly below the 32k run: syllable acc 0.943, macro F1 0.885, balanced acc
0.876, end-to-end 0.952. This matches ae_pretrain's own finding that encoder capacity changes did not help its head.
