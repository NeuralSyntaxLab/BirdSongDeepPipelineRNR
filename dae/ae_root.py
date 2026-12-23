"""Where the sibling `ae_pretrain` repository is, and how its modules are reached from this repo.

`ae_pretrain` has top-level packages `data`, `model`, `spec` and `train`. This repo also has a `data` package, so the
two can never share one interpreter's `data`:
  * in-process (build_cache.py, encoder.py) only `spec` and `model` are imported from ae_pretrain, with its root
    APPENDED to sys.path, so this repo's own packages keep precedence;
  * ae_pretrain's `data.*` and `train.*` scripts are run as subprocesses with cwd = the ae_pretrain root
    (`subprocess_env` drops this repo from PYTHONPATH for them).

Environment:
  AE_PRETRAIN_ROOT  the ae_pretrain checkout (default: ../ae_pretrain next to this repo)
  AE_TNT_SOURCE     TNT's train_canary_songs.py, whose FramesStandardizer ae_pretrain reuses verbatim
                    (default: Yael's copy on WEXAC, below)
"""

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
AE_ROOT = Path(os.environ.get('AE_PRETRAIN_ROOT', REPO.parent / 'ae_pretrain')).resolve()
SPEC_CONFIG = AE_ROOT / 'configs' / 'a_stft256.yaml'
TNT_DEFAULT = '/home/labs/yardenc/yaelhe/projects/TNT/train_canary_songs.py'


def check() -> Path:
    missing = [p for p in (AE_ROOT / 'model' / 'ae.py', AE_ROOT / 'train' / 'train_ae.py', SPEC_CONFIG)
               if not p.exists()]
    if missing:
        raise SystemExit(f'ae_pretrain not found at {AE_ROOT} (missing {missing[0]}): set AE_PRETRAIN_ROOT')
    tnt = os.environ.get('AE_TNT_SOURCE', TNT_DEFAULT)
    if not Path(tnt).exists():
        raise SystemExit(f"TNT's train_canary_songs.py not found at {tnt}: ae_pretrain's standardizer loads its "
                         f"FramesStandardizer from there. Set AE_TNT_SOURCE")
    return AE_ROOT


def setup() -> Path:
    """Make ae_pretrain's `spec` and `model` importable in this process (appended: this repo's packages win)."""
    check()
    os.environ.setdefault('AE_TNT_SOURCE', TNT_DEFAULT)
    if str(AE_ROOT) not in sys.path:
        sys.path.append(str(AE_ROOT))
    return AE_ROOT


def subprocess_env() -> dict:
    """Environment for `python -m <ae_pretrain module>` run with cwd=AE_ROOT."""
    env = dict(os.environ)
    env.setdefault('AE_TNT_SOURCE', TNT_DEFAULT)
    env['PYTHONUNBUFFERED'] = '1'
    keep = [p for p in env.get('PYTHONPATH', '').split(os.pathsep)
            if p and Path(p).resolve() != REPO]  # this repo's `data` would shadow ae_pretrain's
    env['PYTHONPATH'] = os.pathsep.join(keep)
    return env


def git_state(root: Path = AE_ROOT) -> dict:
    """Commit and dirty flag of a checkout (provenance of the code a run used)."""
    def run(*a):
        try:
            r = subprocess.run(['git', '-C', str(root), *a], capture_output=True, text=True, timeout=20)
            return r.stdout.strip() if r.returncode == 0 else None
        except Exception:  # noqa: BLE001
            return None
    status = run('status', '--porcelain', '--untracked-files=no')
    return {'path': str(root), 'commit': run('rev-parse', '--short', 'HEAD'),
            'dirty': bool(status) if status is not None else None}
