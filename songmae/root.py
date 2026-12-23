"""Where the sibling `birdsong_mae` package is, and how its SongMAE model is imported from this repo.

Only `birdsong_mae.models.songmae` (and its `models.layers`) is used, unchanged: those import torch / numpy / scipy
only. The package's workflows (Tk GUI, TkAgg) are never imported. `birdsong_mae` is not a git checkout, so the
provenance of a run is the sha256 of models/songmae.py and models/layers.py.

Environment:
  SONGMAE_ROOT  the birdsong_mae package directory (default: ../birdsong_mae next to this repo)
"""

import hashlib
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SONGMAE_ROOT = Path(os.environ.get('SONGMAE_ROOT', REPO.parent / 'birdsong_mae')).resolve()
MODEL_FILES = ('models/songmae.py', 'models/layers.py')


def check() -> Path:
    missing = [SONGMAE_ROOT / f for f in MODEL_FILES if not (SONGMAE_ROOT / f).exists()]
    if missing:
        raise SystemExit(f'birdsong_mae not found at {SONGMAE_ROOT} (missing {missing[0]}): set SONGMAE_ROOT')
    return SONGMAE_ROOT


def songmae_module():
    """`birdsong_mae.models.songmae`, imported with the package's parent APPENDED to sys.path (this repo wins)."""
    check()
    parent = str(SONGMAE_ROOT.parent)
    if parent not in sys.path:
        sys.path.append(parent)
    import importlib
    mod = importlib.import_module(f'{SONGMAE_ROOT.name}.models.songmae')
    return mod


def code_state() -> dict:
    out = {'path': str(SONGMAE_ROOT)}
    for f in MODEL_FILES:
        p = SONGMAE_ROOT / f
        out[f] = hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None
    return out


# Table 1 of the paper. MICRO / BASE are birdsong_mae's own presets; it has no LARGE preset, so it is written here.
def size_cfg(size: str) -> dict:
    sm = songmae_module()
    large = dict(embed_dim=768, encoder_depth=12, encoder_heads=12, decoder_dim=256, decoder_depth=1, decoder_heads=4,
                 conv_layers=2)
    return dict({'micro': sm.MICRO_CFG, 'base': sm.BASE_CFG, 'large': large}[size])
