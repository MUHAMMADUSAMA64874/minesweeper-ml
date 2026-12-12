"""Baseline 1: Random agent - band cells mein se koi bhi cell bina soche chunta hai."""
import numpy as np


class RandomAgent:
    name = "Random"

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.last_move_type = None

    def act(self, obs, mask):
        self.last_move_type = "guess"
        return int(self.rng.choice(np.flatnonzero(mask)))