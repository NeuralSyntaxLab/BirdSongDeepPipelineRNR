"""Denoising-AE (DAE) stage 1 from the sibling `ae_pretrain` repository, trained on this repo's data.

The DAE's code (spectrogram chain, model, corruption, trainer) is used unchanged from `../ae_pretrain`; this package
only bridges the two repositories:

  build_cache.py   this repo's SSL manifest -> an ae_pretrain spectrogram cache (spec.f16 + index.csv)
  run_pipeline.py  cache -> activity -> standardizer -> train_ae -> export -> head_label evaluation
  encoder.py       a trained DAE as a head_label / zero_shot_label encoder (waveform -> frames on this repo's grid)
  ae_root.py       where ae_pretrain is and how its modules are imported

See docs/DAE_GUIDE.md.
"""
