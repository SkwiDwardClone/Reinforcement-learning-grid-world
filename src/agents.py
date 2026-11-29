"""Baseline and tabular Q-learning agents."""
import random
from collections import defaultdict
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


class QLearningAgent:
    """Tabular Q-learning agent for states (x, y, energy)."""
    def __init__(self, alpha=0.1, gamma=0.95, epsilon=1.0,
                 min_epsilon=0.05, epsilon_decay=0.999, seed=42):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.min_epsilon = min_epsilon
        self.epsilon_decay = epsilon_decay
        self.rng = random.Random(seed)
        self.q_table = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])

    def act(self, state, explore=True):
        values = self.q_table[state]
        if explore and self.rng.random() < self.epsilon:
            return self.rng.choice(tuple(ACTION_NAMES))
        best_value = max(values)
        best_actions = [a for a, value in enumerate(values)
                        if value == best_value]
        return self.rng.choice(best_actions)

    def learn(self, state, action, reward, next_state, done):
        current = self.q_table[state][action]
        if done:
            target = reward
        else:
            target = reward + self.gamma * max(self.q_table[next_state])
        self.q_table[state][action] = current + self.alpha * (target - current)

    def finish_episode(self):
        self.epsilon = max(self.min_epsilon,
                           self.epsilon * self.epsilon_decay)

    def save(self, path):
        import json
        data = {
            ",".join(map(str, state)): values
            for state, values in self.q_table.items()
        }
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)

    def load(self, path):
        import json
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
        self.q_table.clear()
        for key, values in data.items():
            state = tuple(int(part) for part in key.split(","))
            self.q_table[state] = [float(value) for value in values]
