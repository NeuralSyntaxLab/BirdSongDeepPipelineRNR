"""Embed a random sample of songs (total N, split evenly over the birds) with a trained encoder run.

Writes <out>/files.csv + file_emb.npy (mean frame embedding per song) and, for songs found in --annotations,
syllables.csv + syllable_emb.npy (mean embedding per annotated segment), same layout as embed.py.
  python embed_sample.py --run-dir logs/ssl_songmae/<run> --checkpoint <ckpt> --data-dir /home/labs/yardenc/vak/data \
      --birds RO LR06 lb4444 lbrk219 --n 150 --annotations a.json b.json
"""
import argparse, json, math, os, random, time
from pathlib import Path
import librosa, numpy as np, pandas as pd, torch
from torchaudio.transforms import Spectrogram, AmplitudeToDB
from data.windowing import window_frames, window_info
from embed import load_encoder, load_annotations
from zero_shot_label import embed_song

p = argparse.ArgumentParser()
p.add_argument('--run-dir', required=True); p.add_argument('--checkpoint', default=None)
p.add_argument('--data-dir', required=True); p.add_argument('--birds', nargs='+', required=True)
p.add_argument('--n', type=int, default=150); p.add_argument('--seed', type=int, default=0)
p.add_argument('--annotations', nargs='*', default=[]); p.add_argument('--out-dir', default=None)
a = p.parse_args()

run = Path(a.run_dir); cfg = json.load(open(run / 'config.json'))
ck = Path(a.checkpoint) if a.checkpoint else next(run.glob('best_*.pt'))
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
enc, info = load_encoder(ck, cfg, dev)
sr, hop = cfg['sr'], cfg['hop_length']
core, ctx = window_frames(cfg['sample_dur'], sr, hop, None, False)
spec_fn = Spectrogram(n_fft=cfg['n_fft'], hop_length=hop, power=2).to(dev)
db_fn = AmplitudeToDB('power', top_db=80).to(dev)
ann = load_annotations(a.annotations)

rng = random.Random(a.seed)
per = [a.n // len(a.birds) + (i < a.n % len(a.birds)) for i in range(len(a.birds))]
rows = []
for b, k in zip(a.birds, per):
    allw = [str(f) for f in Path(a.data_dir, b).rglob('*.wav') if f.stat().st_size > 1000 and not f.name.startswith('._') and 'no_song' not in f.parts]
    print(f'{b}: {len(allw)} wavs, sampling {k}', flush=True)
    rows += [dict(audio_file=f, bird=b) for f in rng.sample(allw, min(k, len(allw)))]
df = pd.DataFrame(rows)
out = Path(a.out_dir or run / 'embeddings' / f"sample{a.n}_{'_'.join(a.birds)}_step{info.get('step', 'NA')}")
out.mkdir(parents=True, exist_ok=True)
fe, nfr, srows, semb, keep = [], [], [], [], []
t0 = time.time()
for i, f in enumerate(df.audio_file):
    try:
        x, _ = librosa.load(f, sr=sr, mono=True, res_type='soxr_vhq')
        h, _ = embed_song(torch.from_numpy(x).to(dev), enc, spec_fn, db_fn, core, ctx)
    except Exception as e:
        print('skip', f, e, flush=True); continue
    h = h.float(); keep.append(i)
    fe.append(h.mean(0).cpu().numpy()); nfr.append(h.shape[0])
    name = os.path.basename(f)
    if name in ann:
        ver, segs = ann[name]
        for k, s in enumerate(segs):
            on, off, lab = s[:3]
            f0 = math.floor(on * sr / hop); f1 = min(math.ceil(off * sr / hop) + 1, h.shape[0])
            if f1 > f0:
                semb.append(h[f0:f1].mean(0).cpu().numpy())
                srows.append(dict(file_idx=len(keep) - 1, audio_file=f, bird=df.bird[i], seg_idx=k,
                                  onset_s=on, offset_s=off, label=lab, human_verified=ver))
    if (i + 1) % 25 == 0: print(f'{i + 1}/{len(df)} {time.time() - t0:.0f}s', flush=True)
df = df.iloc[keep].reset_index(drop=True); df['n_frames'] = nfr
df.to_csv(out / 'files.csv', index=False); np.save(out / 'file_emb.npy', np.stack(fe).astype(np.float32))
if srows:
    pd.DataFrame(srows).to_csv(out / 'syllables.csv', index=False)
    np.save(out / 'syllable_emb.npy', np.stack(semb).astype(np.float32))
json.dump(dict(checkpoint=str(ck), **info, birds=a.birds, n_files=len(df), n_syllables=len(srows), seed=a.seed,
               emb_dim=int(fe[0].shape[0]), frame_s=hop / sr, annotations=a.annotations),
          open(out / 'info.json', 'w'), indent=2)
print(f'done: {len(df)} songs ({df.bird.value_counts().to_dict()}), {len(srows)} syllables -> {out}')
