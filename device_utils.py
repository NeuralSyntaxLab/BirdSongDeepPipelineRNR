"""One device rule for every script: cuda if there is a GPU, else Apple's mps, else cpu.

pick_device(None / 'auto') picks the best available. An explicit device that is not available here (e.g. the run
configs' "cuda" on a Mac) falls back the same way with a warning, so a config written for the cluster also runs on a
laptop. Usable as an argparse type: add_argument('--device', default='auto', type=pick_device).
"""


def available(device: str) -> bool:
    import torch
    kind = device.split(':')[0]
    if kind == 'cuda':
        return torch.cuda.is_available()
    if kind == 'mps':
        return bool(getattr(torch.backends, 'mps', None)) and torch.backends.mps.is_available()
    return kind == 'cpu'


def best_device() -> str:
    return next(d for d in ('cuda', 'mps', 'cpu') if available(d))


def pick_device(requested=None) -> str:
    if requested in (None, '', 'auto'):
        return best_device()
    requested = str(requested)
    if available(requested):
        return requested
    dev = best_device()
    print(f'[WARN] device {requested!r} is not available here: using {dev}', flush=True)
    return dev
