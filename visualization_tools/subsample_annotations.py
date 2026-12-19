"""Pick N random songs per bird from the annotation JSONs of a run config and write one subset JSON per bird.

python visualization_tools/subsample_annotations.py --config configs/runs/cosface_8birds_proj.json --n 30 --out-dir DIR
Prints the written paths (feed them to embedding_explorer.py build --annotations ...).
"""
import argparse, json, random
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--config', required=True)
p.add_argument('--n', type=int, default=30)
p.add_argument('--out-dir', required=True)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--verified-only', action='store_true')
a = p.parse_args()

cfg = json.load(open(a.config))
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
rng = random.Random(a.seed)
for bird, spec in cfg['dataset']['birds'].items():
    songs = {}
    for ann in spec['annotations']:
        for day, entries in json.load(open(ann)).items():
            for e in entries:
                if a.verified_only and not e.get('human_verified', False):
                    continue
                if e.get('segments'):
                    songs[e['file_name']] = (day, e)
    names = sorted(songs)
    pick = sorted(rng.sample(names, min(a.n, len(names))))
    sub = {}
    for n in pick:
        day, e = songs[n]
        sub.setdefault(day, []).append(e)
    f = out / f'{bird}_annotation_subset{a.n}.json'
    json.dump(sub, open(f, 'w'))
    print(f, len(pick), 'of', len(names), flush=True)
