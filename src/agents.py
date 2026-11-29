"""Baseline agents."""
import random
from environment import ACTION_NAMES


class RandomAgent:
    """Chooses each of the four actions with equal probability."""
    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def act(self, state):
        return self.rng.choice(tuple(ACTION_NAMES))

    def reset(self, seed=None):
        """Reset episode-local randomness for reproducible runs."""
        if seed is not None:
            self.rng.seed(seed)
