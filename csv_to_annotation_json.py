"""Translate a vak-style annotation CSV (label, onset_s, offset_s, ..., notated_path) into the lab's annotation
JSON format used by embed.py, visualize_results.py and cosface_manifest.py:

    {"YYYY-MM-DD": [{"file_name": ..., "human_verified": true, "segments": [[onset_s, offset_s, label], ...]}]}

The day is parsed from a YYYY_MM_DD date in the file name ("unknown" if there is none).

Example:
  python csv_to_annotation_json.py /home/labs/yardenc/vak/data/lb4444/lb4444_annotation_June_2019_Vika.csv \
      -o annotations/lb4444_annotation_June_2019_Vika.json
"""

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

DATE = re.compile(r'(\d{4})[_-](\d{2})[_-](\d{2})')


def convert(csv_path, human_verified=True):
    df = pd.read_csv(csv_path, usecols=['label', 'onset_s', 'offset_s', 'notated_path'])
    df['file_name'] = df.notated_path.map(os.path.basename)
    out = defaultdict(list)
    for name, g in df.sort_values(['file_name', 'onset_s']).groupby('file_name', sort=True):
        m = DATE.search(name)
        day = f'{m[1]}-{m[2]}-{m[3]}' if m else 'unknown'
        segs = [[float(on), float(off), int(l) if float(l).is_integer() else l]
                for on, off, l in zip(g.onset_s, g.offset_s, g.label)]
        out[day].append(dict(file_name=name, human_verified=human_verified, segments=segs))
    return dict(sorted(out.items()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('csv')
    p.add_argument('-o', '--output', required=True)
    p.add_argument('--not-verified', action='store_true', help='mark songs human_verified=false')
    a = p.parse_args()
    ann = convert(a.csv, human_verified=not a.not_verified)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump(ann, open(a.output, 'w'))
    n_files = sum(len(v) for v in ann.values())
    n_segs = sum(len(e['segments']) for v in ann.values() for e in v)
    print(f'{n_files} songs, {n_segs} segments, {len(ann)} days -> {a.output}')


if __name__ == '__main__':
    main()
