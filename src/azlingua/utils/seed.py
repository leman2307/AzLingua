"""
Reproducibility utilities for AzLingua experiments.
"""

import random

import numpy as np


RANDOM_SEED = 42


def set_seed(seed: int = RANDOM_SEED) -> None:
    """
    Set random seeds for Python and NumPy.

    Parameters
    ----------
    seed : int
        Random seed used for reproducible experiments.

    Raises
    ------
    TypeError
        If the seed is not an integer.
    ValueError
        If the seed is outside the supported range.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("Seed must be an integer.")

    if not 0 <= seed < 2**32:
        raise ValueError("Seed must be between 0 and 2**32 - 1.")

    random.seed(seed)
    np.random.seed(seed)