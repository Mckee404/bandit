import numpy as np


class EpsilonGreedy:
    def __init__(self, epsilon: float, n_arms: int) -> None:
        self.epsilon = epsilon
        self._counts = np.zeros(n_arms)
        self._values = np.zeros(n_arms)
        self.rng = np.random.default_rng()

    def select_arm(self) -> int:
        if self.rng.random() > self.epsilon:
            return int(np.argmax(self._values))
        return int(self.rng.integers(0, len(self._values)))

    def update(self, chosen_arm: int, reward: float) -> None:
        self._counts[chosen_arm] += 1
        n = self._counts[chosen_arm]
        self._values[chosen_arm] += (reward - self._values[chosen_arm]) / n
