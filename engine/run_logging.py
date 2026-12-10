"""Run directory + logging helpers: every run gets logs/<task>/<run_name>_<timestamp>/ with
train.log, the resolved config, the history CSV and checkpoints."""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import torch


def setup_run(args: argparse.Namespace) -> Path:
    time_stamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    name = args.run_name or args.task
    run_dir = Path(args.log_dir) / args.task / f"{name}_{time_stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    args.run_dir = str(run_dir)
    args.time_stamp = time_stamp

    logger = logging.getLogger("birdsong")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "train.log")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return run_dir


def get_logger() -> logging.Logger:
    return logging.getLogger("birdsong")


def save_config(args: argparse.Namespace) -> None:
    with open(Path(args.run_dir) / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2, default=str)


def log_environment(args: argparse.Namespace) -> None:
    log = get_logger()
    log.info(f"[RUN] dir: {args.run_dir}")
    log.info(f"[ENV] torch {torch.__version__}, device={args.device}, cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log.info(f"[ENV] GPU: {torch.cuda.get_device_name(0)}")
    elif str(args.device).startswith('mps'):
        log.info("[ENV] Apple GPU (mps): float32, no bfloat16 autocast")


class Throughput:
    """Tracks steps/sec and ETA between log calls."""

    def __init__(self, total_steps: int):
        self.total = total_steps
        self.start = self.last = time.time()
        self.last_step = 0

    def update(self, step: int) -> str:
        now = time.time()
        rate = (step - self.last_step) / max(now - self.last, 1e-9)
        self.last, self.last_step = now, step
        elapsed = now - self.start
        eta = (self.total - step) / max(step / elapsed, 1e-9)
        return f"{rate:5.2f} it/s | elapsed {_fmt(elapsed)} | eta {_fmt(eta)}"


def _fmt(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def gpu_mem() -> str:
    if torch.cuda.is_available():
        return f" | gpu_mem {torch.cuda.max_memory_allocated() / 2**30:.2f}GB"
    if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
        return f" | mps_mem {torch.mps.driver_allocated_memory() / 2**30:.2f}GB"
    return ""
