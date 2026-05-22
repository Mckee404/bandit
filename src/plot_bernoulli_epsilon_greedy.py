from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from algorithms.epsilon_greedy.standard import EpsilonGreedy
from arms.bernoulli import BernoulliArm
from runner.runner import Runner, StepResult

if TYPE_CHECKING:
    from arms.arm import Arm


STEPS = 10_000
PROBABILITIES = [0.2, 0.3, 0.4, 0.5]
EPSILON = 0.1


def cumulative_selection_counts(results: list[StepResult], n_arms: int) -> np.ndarray:
    counts = np.zeros((len(results), n_arms), dtype=int)
    current_counts = np.zeros(n_arms, dtype=int)

    for step, result in enumerate(results):
        current_counts[result.chosen_arm] += 1
        counts[step] = current_counts

    return counts


def main() -> None:
    arms: list[Arm] = [BernoulliArm(p) for p in PROBABILITIES]
    runner = Runner(
        algorithm_factory=lambda n_arms: EpsilonGreedy(epsilon=EPSILON, n_arms=n_arms),
        arms=arms,
        steps=STEPS,
    )

    results = runner.train()
    counts = cumulative_selection_counts(results, len(arms))
    steps = np.arange(1, STEPS + 1)
    selection_rates = counts / steps[:, np.newaxis] * 100

    labels = [f"arm {arm_index} (p={p})" for arm_index, p in enumerate(PROBABILITIES)]
    plt.stackplot(steps, selection_rates.T, labels=labels, alpha=0.85)

    plt.xlabel("step")
    plt.ylabel("selection rate (%)")
    plt.title("Epsilon-greedy selection rates for Bernoulli arms")
    plt.ylim(0, 100)
    plt.legend(loc="upper left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
