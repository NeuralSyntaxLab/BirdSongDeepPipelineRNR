"""Translate an evsonganaly-style annotation .mat (keys, elements with segFileStartTimes / segFileEndTimes /
segType, in seconds) into the lab's annotation JSON format (same as csv_to_annotation_json.py):

    {"YYYY-MM-DD": [{"file_name": ..., "human_verified": true, "segments": [[onset_s, offset_s, label], ...]}]}

Example:
  python mat_to_annotation_json.py /home/labs/yardenc/vak/data/rb4459/rb4459_annotation_Mar_2020_Vika.mat \
      -o annotations/rb4459_annotation_Mar_2020_Vika.json
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.io as sio

DATE = re.compile(r'(\d{4})[_-](\d{2})[_-](\d{2})')


def convert(mat_path, human_verified=True):
    m = sio.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    out = defaultdict(list)
    for name, el in sorted(zip(np.atleast_1d(m['keys']), np.atleast_1d(m['elements'])), key=lambda t: str(t[0])):
        name = str(name)
        on, off, lab = (np.atleast_1d(getattr(el, f)) for f in ('segFileStartTimes', 'segFileEndTimes', 'segType'))
        order = np.argsort(on, kind='stable')
        segs = [[round(float(on[i]), 4), round(float(off[i]), 4), int(lab[i])] for i in order]
        d = DATE.search(name)
        day = f'{d[1]}-{d[2]}-{d[3]}' if d else 'unknown'
        out[day].append(dict(file_name=name, human_verified=human_verified, segments=segs))
    return dict(sorted(out.items()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mat')
    p.add_argument('-o', '--output', required=True)
    p.add_argument('--not-verified', action='store_true', help='mark songs human_verified=false')
    a = p.parse_args()
    ann = convert(a.mat, human_verified=not a.not_verified)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump(ann, open(a.output, 'w'))
    n_files = sum(len(v) for v in ann.values())
    n_segs = sum(len(e['segments']) for v in ann.values() for e in v)
    print(f'{n_files} songs, {n_segs} segments, {len(ann)} days -> {a.output}')


if __name__ == '__main__':
    main()
