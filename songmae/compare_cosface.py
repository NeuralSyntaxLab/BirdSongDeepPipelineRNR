"""Separation of syllable types within birds: standard SongMAE vs its CosFace fine-tuned version, on unseen songs.

Per bird: a random sample of the cosface run's VAL songs (never used by the fine-tuning) gives the test syllables, a
sample of its TRAIN songs the reference set for the classifier. A syllable's embedding = mean of the L2-normalised frame
embeddings over its segment, renormalised (as the cosface validation). Three feature sets:
  songmae   standard SongMAE-Base encoder (1536)
  cf_enc    the fine-tuned encoder (1536)
  cf_proj   fine-tuned encoder + CosFace projector (256), the space the loss shaped
Scores (val syllables, classes with >= --min-val val syllables): cosine silhouette; mean within-class cosine vs mean
cosine to the nearest other class centroid; nearest-centroid and logistic-regression accuracy / macro-F1 (fit on the
train sample); t-SNE plots and row-normalised confusion matrices of the logistic regression.
"""
import argparse, json, math
from pathlib import Path
import librosa, numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, silhouette_score

from songmae.encoder import load_songmae_encoder

p = argparse.ArgumentParser()
p.add_argument('--songmae-run', required=True); p.add_argument('--songmae-ckpt', required=True)
p.add_argument('--cosface-run', required=True)
p.add_argument('--birds', nargs='+', default=['RO', 'LY10RB', 'llb11'])
p.add_argument('--n-val', type=int, default=60); p.add_argument('--n-train', type=int, default=80)
p.add_argument('--min-val', type=int, default=10); p.add_argument('--top-k', type=int, default=20)
p.add_argument('--out', default='logs/compare/cosface_vs_songmae'); p.add_argument('--seed', type=int, default=0)
a = p.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

cf = Path(a.cosface_run)
cfg0 = json.load(open(Path(a.songmae_run) / 'config.json'))
enc0, _ = load_songmae_encoder(a.songmae_ckpt, cfg0, dev)
cfg1 = json.load(open(cf / 'encoder' / 'config.json'))
enc1, _ = load_songmae_encoder(next((cf / 'encoder').glob('best_SongMAE_state_*.pt')), cfg1, dev)
sd = torch.load(next(cf.glob('best_CosFace_state_*.pt')), map_location='cpu', weights_only=False)['state_dict']
ps = {k[len('projector.'):]: v for k, v in sd.items() if k.startswith('projector.')}
proj = torch.nn.Sequential(torch.nn.LayerNorm(ps['0.weight'].shape[0]), torch.nn.Linear(ps['1.weight'].shape[1], ps['1.weight'].shape[0]),
                           torch.nn.GELU(), torch.nn.Linear(ps['3.weight'].shape[1], ps['3.weight'].shape[0])).to(dev).eval()
proj.load_state_dict(ps)
classes = {int(k): v for k, v in json.load(open(cf / 'classes.json')).items()}
seg = pd.read_csv(cf / 'segments.csv')
seg = seg[(seg.label > 0)]
sr, hop = cfg0['sr'], cfg0['hop_length']
rng = np.random.RandomState(a.seed)

def pool(h, f0, f1):
    v = torch.nn.functional.normalize(h[f0:f1].float(), dim=-1).mean(0)
    return torch.nn.functional.normalize(v, dim=-1).cpu().numpy()

@torch.no_grad()
def embed(files, df):
    rows, E = [], {'songmae': [], 'cf_enc': [], 'cf_proj': []}
    for i, f in enumerate(files):
        x, _ = librosa.load(f, sr=sr, mono=True, res_type='soxr_vhq')
        x = torch.from_numpy(x).to(dev); T = math.ceil(len(x) / hop)
        h0, h1 = enc0.embed_wave(x, T), enc1.embed_wave(x, T)
        hp = proj(h1)
        for r in df[df.audio_file == f].itertuples():
            f0 = math.floor(r.onset_s * sr / hop); f1 = min(math.ceil(r.offset_s * sr / hop) + 1, T)
            if f1 <= f0: continue
            E['songmae'].append(pool(h0, f0, f1)); E['cf_enc'].append(pool(h1, f0, f1)); E['cf_proj'].append(pool(hp, f0, f1))
            rows.append((f, r.label))
        if (i + 1) % 20 == 0: print(f'  {i + 1}/{len(files)}', flush=True)
    return {k: np.stack(v) for k, v in E.items()}, np.array([r[1] for r in rows])

FEATS = ['songmae', 'cf_enc', 'cf_proj']
NAMES = {'songmae': 'SongMAE (standard)', 'cf_enc': 'CosFace fine-tuned encoder', 'cf_proj': 'CosFace projector'}
res, data = [], {}
for b in a.birds:
    sb = seg[seg.bird == b]
    tr = rng.choice(sorted(sb[sb.split == 'train'].audio_file.unique()), a.n_train, replace=False)
    va = rng.choice(sorted(sb[sb.split == 'val'].audio_file.unique()), a.n_val, replace=False)
    print(b, 'train songs', len(tr), 'val songs', len(va), flush=True)
    Etr, ytr = embed(list(tr), sb[sb.audio_file.isin(tr)])
    Eva, yva = embed(list(va), sb[sb.audio_file.isin(va)])
    cnt = pd.Series(yva).value_counts()
    keep = set(cnt[cnt >= a.min_val].index) & set(ytr)
    mtr, mva = np.isin(ytr, list(keep)), np.isin(yva, list(keep))
    print(f'  {b}: {mva.sum()} val syllables, {len(keep)} classes (>= {a.min_val} val, in train sample)', flush=True)
    data[b] = (Eva, yva, mva)
    for fk in FEATS:
        Xtr, Xva, ytr_, yva_ = Etr[fk][mtr], Eva[fk][mva], ytr[mtr], yva[mva]
        cl = np.array(sorted(keep))
        cen = np.stack([Xtr[ytr_ == c].mean(0) for c in cl]); cen /= np.linalg.norm(cen, axis=1, keepdims=True)
        nc = cl[(Xva @ cen.T).argmax(1)]
        lr = LogisticRegression(max_iter=300, C=10.0).fit(Xtr, ytr_)
        pr = lr.predict(Xva)
        # within-class vs nearest-other-class cosine to val-set centroids
        vc = np.stack([Xva[yva_ == c].mean(0) for c in cl]); vcn = vc / np.linalg.norm(vc, axis=1, keepdims=True)
        within = np.mean([(Xva[yva_ == c] @ vcn[i]).mean() for i, c in enumerate(cl)])
        cc = vcn @ vcn.T; np.fill_diagonal(cc, -1)
        sil = silhouette_score(Xva, yva_, metric='cosine', sample_size=min(5000, len(yva_)), random_state=0)
        res.append(dict(bird=b, features=fk, n_val_syl=int(mva.sum()), n_classes=len(cl), silhouette=sil,
                        within_cos=within, nearest_other_centroid_cos=cc.max(1).mean(),
                        centroid_acc=accuracy_score(yva_, nc), centroid_f1=f1_score(yva_, nc, average='macro'),
                        lr_acc=accuracy_score(yva_, pr), lr_f1=f1_score(yva_, pr, average='macro')))
        data[b] += ((fk, yva_, pr),) if False else ()
        data.setdefault((b, fk), (Xva, yva_, pr))
df = pd.DataFrame(res); df.to_csv(out / 'separation.csv', index=False)
print(df.round(3).to_string(index=False))

name = lambda c: classes[int(c)].split(':', 1)[1]
# t-SNE
fig, ax = plt.subplots(len(a.birds), 3, figsize=(15, 4.8 * len(a.birds)))
for i, b in enumerate(a.birds):
    for j, fk in enumerate(FEATS):
        Xva, yva_, _ = data[(b, fk)]
        idx = rng.choice(len(yva_), min(3000, len(yva_)), replace=False)
        Z = TSNE(2, metric='cosine', init='pca', perplexity=30, random_state=0).fit_transform(Xva[idx])
        top = pd.Series(yva_[idx]).value_counts().index[:15]
        ax[i, j].scatter(Z[:, 0], Z[:, 1], s=2, c='#cccccc')
        for k, c in enumerate(top):
            m = yva_[idx] == c
            ax[i, j].scatter(Z[m, 0], Z[m, 1], s=4, color=plt.cm.tab20(k % 20), label=name(c))
        r = df[(df.bird == b) & (df.features == fk)].iloc[0]
        ax[i, j].set_title(f'{b} | {NAMES[fk]}\nsilhouette {r.silhouette:.2f}, LR acc {r.lr_acc:.3f}', fontsize=10)
        ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        if j == 2: ax[i, j].legend(markerscale=4, fontsize=6, loc='center left', bbox_to_anchor=(1, 0.5), title='top 15')
plt.tight_layout(); plt.savefig(out / 'tsne.png', dpi=130); plt.close()
# confusion matrices (top-k classes by val count, row-normalised)
fig, ax = plt.subplots(len(a.birds), 3, figsize=(17, 5.6 * len(a.birds)))
for i, b in enumerate(a.birds):
    for j, fk in enumerate(FEATS):
        _, yva_, pr = data[(b, fk)]
        top = list(pd.Series(yva_).value_counts().index[:a.top_k]); top = sorted(top)
        m = np.isin(yva_, top)
        cm = confusion_matrix(yva_[m], pr[m], labels=top, normalize='true')
        ax[i, j].imshow(cm, vmin=0, vmax=1, cmap='viridis')
        ax[i, j].set_xticks(range(len(top))); ax[i, j].set_yticks(range(len(top)))
        ax[i, j].set_xticklabels([name(c) for c in top], rotation=90, fontsize=6); ax[i, j].set_yticklabels([name(c) for c in top], fontsize=6)
        r = df[(df.bird == b) & (df.features == fk)].iloc[0]
        ax[i, j].set_title(f'{b} | {NAMES[fk]}\nacc {r.lr_acc:.3f}, macro-F1 {r.lr_f1:.3f} (top {len(top)} classes shown)', fontsize=10)
        ax[i, j].set_xlabel('predicted'); ax[i, j].set_ylabel('true')
plt.tight_layout(); plt.savefig(out / 'confusion.png', dpi=130); plt.close()
print('wrote', out)
