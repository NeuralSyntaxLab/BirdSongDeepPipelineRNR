# SongMAE stage 1: birdsong_mae's SongMAE on this repo's data

This guide covers training SongMAE (Vengrovski & Gardner, bioRxiv 2026, "SongMAE: A bioacoustic encoder for
birdsong"), as implemented in the sibling package `../birdsong_mae`, on the same 8-bird data as MAE. The trained
encoder is scored with the same `head_label.py` evaluation as MAE and the DAE: labelling accuracy on RO, a bird that
is in no pretraining set.

## What is compared

| | MAE (`ssl_mae`, this repo) | SongMAE (`ssl_songmae`, birdsong_mae) |
|---|---|---|
| input | 32 kHz, STFT 512/64 (2 ms frames), 256 bins 0–16 kHz, dB min-max per 1.5 s window | 32 kHz, 128 log-mel 0–16 kHz, FFT 1024, 32 ms Hann, **5 ms hop**, dataset-wide z-score (the paper's recipe) |
| encoder | 2-layer BiLSTM, 512-D per 2 ms frame | patch embed → learned 2-D positions → 2 conv 3×3 layers → ViT with QK-norm (Micro 6×128, Base 6×384, Large 12×768); per 5 ms time patch the frequency tokens are concatenated (32-mel patches: 4 × width) |
| objective | reconstruct 75 % masked 160 ms × 2 kHz patches | reconstruct 75 % masked **asymmetric patches** (e.g. 32 mel × 5 ms) under one **Voronoi mask** per batch; masked tokens zeroed before the conv block, dropped before the encoder; MSE on masked patches |
| training | 20k steps × 64 × 1.5 s crops (the 8-bird reference run stopped at 13.9k) | AdamW 1e-4, wd 0.01, warmup (5k steps, ≤ 10 % of the run) + cosine to 1e-5, batch 128 × 2 s crops, bf16 |
| data | `logs/ssl_mae/mae_patch_8birds_2026_12_08_04_10_42/manifest.csv` | same manifest and train/val split; `--frac` / `--max-*-files-per-bird` of every (bird, split) group |

Sample rate: every recording (8 training birds and RO) is 44.1 kHz. The paper resamples to 32 kHz, and so do this
repo's MAE and `head_label.py`. The SongMAE cache loads each file exactly as `head_label.py` loads a song (librosa,
32 kHz, soxr_vhq), so training and evaluation see the same waveform. The log-mel is bit-identical to birdsong_mae's
`mel_spectrogram_raw` on the same waveform (checked; that function's own torchaudio resampler is the only difference,
and it is not used).

Departures from the paper, all deliberate:
- **window 2 s**, not the paper's 5 s clips: the positional table covers one window; songs are embedded in 2 s
  windows with 50 % overlap, each time patch taken from the window where it is most central (≥ 0.5 s context each side).
- **z-score statistics recomputed** on this corpus' train files (the paper's −58.69 / 20.18 belong to their corpus
  and dB scale; birdsong_mae does the same).
- **fused attention** (`songmae/fast_attn.py`): birdsong_mae's attention, run through `torch.nn.functional.
  scaled_dot_product_attention`. Same maths (strict fp32 difference ≤ 2e-6, `songmae/bench.py`), ~2× faster, 3–5×
  less memory; Large at batch 128 only fits on an A40 with it. `--train-args "--attn explicit"` restores the original.
- **steps**: far fewer than the paper's 100k (ablations) / 500k (final); see the timing table.
- birdsong_mae has no Large preset; `songmae/root.py` adds Table 1's (12 × 768, decoder 1 × 256, 4 heads).
  Parameter counts with a 2 s position table: Micro 1.70M, Base 14.7M, Large 98.3M (paper: 1.75 / 14.89 / 98.65).

## How it is wired

- `birdsong_mae` runs **unchanged** from `../birdsong_mae` (or `$SONGMAE_ROOT`); only `models/songmae.py` and
  `models/layers.py` are imported (the package's workflows need Tk). It is not a git checkout: runs record the
  sha256 of those two files.
- `songmae/build_cache.py` writes a float16 log-mel cache (`mel.f16`, `index.csv`, `stats.json`) from this repo's
  manifest, on the GPU node's local `/scratch` (deleted at the end of the job; ~0.18 GB per hour of audio, all 360 h
  would be ~66 GB).
- `songmae/train.py` is the training loop (birdsong_mae's own loop lives in its Tk workflow). The model's
  `voronoi_mask` is swapped for a seeded one at runtime (reproducible, resumable; validation uses the same masks
  every time). Random masking = Voronoi growth with seed share = mask ratio (masks exactly the seeds).
- `songmae/encoder.py` is how head_label / zero_shot_label use a trained SongMAE (`embed.load_encoder` returns it for
  `task: ssl_songmae`; `zero_shot_label.embed_song` calls its `embed_wave`). Time patches are linearly interpolated
  onto this repo's 2 ms frame grid; the pipeline's `check` step measures the alignment (energy envelopes, lag 0 ms).

## Running

Smoke test (6 train + 2 val files per bird, 300 steps, RO head on 60 songs, labels 3 songs; ~3.5 min):

```bash
mkdir -p logs/lsf && SM_ARGS="--run-name songmae_smoke --max-train-files-per-bird 6 --max-val-files-per-bird 2 \
  --steps 300 --eval-args '--max-train-songs 60' --label-dates 2026-12-08 --label-max-songs 3" \
  bsub -env "all" -J sm_smoke -W 1:00 < lsf/songmae_pipeline.lsf
```

Tiny-data sweep of patch shape and masking (the paper's Table 2 design, Micro, 100 train files per bird ≈ 6 h,
10k steps, full RO head), one job per configuration, then the table:

```bash
bash lsf/songmae_sweep.sh
python -m songmae.sweep_report --prefix smsw_      # -> logs/compare/songmae_sweep/sweep.{csv,png}
```

The long run proposed from the sweep (all files of the 8 birds ≈ 351 h, Base, 32 mel × 5 ms, Voronoi 10 %, 60k
steps ≈ 5 h of training + ~25 min cache; long-gpu because short-gpu stops at 6 h):

```bash
SM_ARGS="--run-name songmae_base_32x5_full --size base --patch-freq 32 --patch-time 1 --seed-frac 0.10 \
  --steps 60000 --keep-last" bsub -env "all" -J sm_base_full -q long-gpu -W 10:00 < lsf/songmae_pipeline.lsf
```

Resume after a kill: the same SM_ARGS plus `--run-dir logs/ssl_songmae/<run>` (finished steps are skipped, training
resumes from `last.pt`, the cache is rebuilt).

### Timing (A40, batch 128, 2 s windows, bf16, fused attention; `python -m songmae.bench`)

| size | 32 mel × 5 ms (1600 tokens) | 16 × 5 / 4 × 20 (3200) | 32 × 20 / 128 × 5 (400) |
|---|---|---|---|
| Micro | 0.10 s/step, 3.5 GB | 0.20 s, 6.7 GB | 0.03 s, 1.0 GB |
| Base | 0.29 s, 10.3 GB | 0.60 s, 20.5 GB | 0.08 s, 2.9 GB |
| Large | 1.00 s, 31.7 GB | out of memory | 0.26 s, 9.4 GB |

With birdsong_mae's explicit attention: Micro 32 × 5 0.17 s / 9.1 GB, Base 0.52 s / 27 GB, Large out of memory.

## Tiny-data sweep results (2026-12-20)

Micro unless noted, 100 train files per bird (6.2 h of the 8 birds), 10k steps × 128 × 2 s, 32 kHz; evaluated on RO
(not in training) with `head_label.py --train-only`, 400 songs (320 train / 80 test), head
`RO_nadave_haya_07122026`. Table: `logs/compare/songmae_sweep/sweep.csv`, figure `sweep.png`.

| run | dim | acc_syllables | macro_f1 | learned seg. clean 1:1 | seg. frame F1 | train (A40) |
|---|---|---|---|---|---|---|
| 32 mel × 5 ms, Voronoi 10 % | 512 | 0.961 | 0.948 | 0.898 | 0.962 | 16 min |
| same, training seed 1 | 512 | 0.970 | 0.953 | 0.899 | 0.966 | 16 min |
| 32 × 5, Voronoi 5 % | 512 | 0.965 | 0.952 | 0.893 | 0.965 | 17 min |
| 32 × 5, Voronoi 2.5 % | 512 | 0.968 | 0.948 | 0.894 | 0.962 | 17 min |
| 32 × 5, random | 512 | 0.964 | 0.948 | 0.898 | 0.965 | 17 min |
| **Base**, 32 × 5, Voronoi 10 % | 1536 | 0.968 | 0.949 | 0.900 | 0.965 | 50 min |
| 16 mel × 5 ms, Voronoi 10 % | 1024 | 0.965 | 0.947 | 0.899 | 0.964 | 31 min |
| 128 mel × 5 ms, Voronoi 10 % | 128 | 0.963 | 0.946 | 0.850 | 0.953 | 6 min |
| 32 mel × 20 ms, Voronoi 10 % | 512 | 0.965 | 0.945 | 0.786 | 0.957 | 6 min |
| 32 × 20, Voronoi 5 % | 512 | 0.961 | 0.936 | 0.783 | 0.956 | 5 min |
| 32 × 20, Voronoi 2.5 % | 512 | 0.961 | 0.940 | 0.772 | 0.955 | 5 min |
| 4 mel × 20 ms, Voronoi 10 % | 4096 | 0.963 | 0.943 | 0.823 | 0.958 | 33 min |
| MAE reference (8 birds; run stopped at step 13.9k of 20k, best 13.5k) | | 0.959 | 0.948 | 0.904 | 0.966 | |
| DAE reference (frac 0.25, 32k steps) | | 0.945 | 0.893 | 0.920 | 0.955 | |

- Run-to-run noise (two training seeds of one config): ≈ 0.009 in acc_syllables, 0.005 in macro F1, 0.002 in
  learned segmentation. Every 32 × 5 masking variant and Base vs Micro fall inside it on labels.
- Patch time matters for segmentation: 5 ms patches give 0.89-0.90 clean 1:1 segments, 20 ms patches 0.77-0.82;
  full-height 128-mel patches 0.85. Labels barely move (0.94-0.95 macro F1 throughout).
- Micro on 6 h for 16 min matches the 8-bird MAE on labels (0.948-0.953 vs 0.948 macro F1) and is slightly behind on
  learned segmentation (0.89-0.90 vs 0.904).
- Validation loss was still falling at 10k steps in every run (best at step 9.5-10k), so the models are not converged.

## Long runs: MAE-patch vs SongMAE on the 11-bird set + RO, lb9rb16 held out (submitted 2026-12-20)

Both models train on one shared manifest, `logs/manifests/ssl_11birds_RO_no_lb9rb16.csv`, built from
`configs/runs/ssl_mae_patch_11birds_RO_no_lb9rb16.json`: the 11-bird config without lb9rb16 (kept out of training and
validation for the zero-shot / n+1 analysis), with RO added, and without per-bird file caps, so 11 birds with every
file. The split is the usual per-bird 2 % validation (as for the 8-bird MAE). Because RO is in the training audio, the
RO head is a seen-bird score here (not comparable to the unseen-bird RO numbers above); lb9rb16 is the unseen bird.

| job | model | budget |
|---|---|---|
| `mae11_RO` (`lsf/train.lsf`, `--manifest-path`) | this repo's MAE, Bird-MAE patch masking (recipe of `ssl_mae_patch_11birds.json`) | 160k steps × 64 × 1.5 s |
| `sm11_RO` (`lsf/songmae_pipeline.lsf`, `--manifest`) | SongMAE-Base, 32 mel × 5 ms, Voronoi 10 % | 60k steps × 128 × 2 s |

The two budgets are the same seconds of audio (15.4 M s), so the comparison is not confounded by training length.
`cmp11_RO` (`lsf/compare_mae_songmae.lsf`) runs when both are done, on both runs and the 8-bird MAE reference: the RO
head, a head on lb9rb16, zero-shot clustering of lb9rb16 (energy segmenter and annotated segments),
`compare_encoders.py` probes on every annotated bird, and the table `python -m songmae.compare_runs`
-> `logs/compare/mae_vs_songmae_11birds_RO/summary.{md,csv,png}`.

Data note: LR06 is still uploading (0-byte wavs that fill in over time). The config sets `keep_unreadable`, so such files stay in the manifest (1,962 when it was built, empty audio_duration) and are read at training time: the MAE dataset probes them at every read and uses them once valid (a file it cannot read is replaced by another; the validation set is fixed at job start), SongMAE reads every file once when it builds its cache and keeps whatever is valid then (the rest go to `cache_info/skipped.csv`). The MAE can therefore pick up LR06 files that finish uploading after the SongMAE cache was built.

## Outputs: `logs/ssl_songmae/<run_name>_<timestamp>/`

| file | what |
|---|---|
| `best.pt`, `history.json`, `train_args.json`, `recon.png` | training outputs (best = lowest fixed-mask val loss); a reconstruction figure like the paper's Figure 2 |
| `best_SongMAE_state_<ts>.pt` | exported encoder: weights + model config + spectrogram config (z-score stats, window) |
| `config.json` | `task: ssl_songmae` + this repo's frame grid, so head_label / zero_shot_label can use the run |
| `cache_info/` | the cache's index / provenance / z-score stats |
| `check.csv` | embeddings on a few val files: frame count, dim, finiteness, time alignment on the 2 ms grid |
| `heads/RO_nadave_haya_07122026/` | the RO head (same files as MAE's head) |
| `summary.json`, `pipeline.json`, `logs/*.log` | training summary + head metrics; arguments and step timings; each step's output |

The run dir works with head_label like any other run (labelling, `lsf/ro_heads.lsf` for other poolings).
