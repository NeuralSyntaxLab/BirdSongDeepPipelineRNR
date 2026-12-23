"""birdsong_mae's SongMAE (Vengrovski & Gardner 2026) trained and evaluated on this repo's data (docs/SONGMAE_GUIDE.md).

root.py          where ../birdsong_mae is; imports its models/songmae.py unchanged; Table 1 size presets
frontend.py      the paper's 32 kHz / 128-mel / 5 ms log-mel
build_cache.py   manifest -> log-mel cache (node-local /scratch in the LSF job) + train z-score stats
train.py         headless pretraining loop (Voronoi or random masking, masked-patch MSE)
fast_attn.py     optional runtime patch: the model's attention through torch's fused SDPA (same maths)
bench.py         GPU timing per size / patch shape, and the fused-vs-explicit attention equivalence check
encoder.py       trained SongMAE as a wave_input encoder for head_label.py / zero_shot_label.py
run_pipeline.py  cache -> train -> export -> check -> RO head -> label -> summary
sweep_report.py  table of a set of runs' RO-head metrics (+ MAE / DAE references)
"""
