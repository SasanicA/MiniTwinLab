"""One place to set every random seed so a run is reproducible.

I learned the hard way that "fixed the numpy seed" is not the same as "the run is
reproducible". Python's hash seed, numpy, and torch all need to be pinned, and on
top of that torch needs to be told to prefer deterministic kernels. This module
does all of that in one call.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch.

    Args:
        seed: the seed to use everywhere.
        deterministic: if True, also ask cuDNN to avoid non-deterministic kernels.
            This can be slightly slower but it keeps results stable, which is what
            you want for a benchmark.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Seed a DataLoader worker.

    PyTorch passes a different base seed to each worker. We derive numpy/random
    seeds from it so that even multi-worker loading stays reproducible.
    """
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
