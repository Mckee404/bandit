from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Callable

    from algorithms.algorithm import Algorithm
    from arms.arm import Arm


class StepResult(NamedTuple):
    chosen_arm: int
    reward: float
    cumulative_reward: float


class Runner:
    def __init__(self, algorithm_factory: Callable[[int], Algorithm], arms: list[Arm], steps: int) -> None:
        if steps < 0 or len(arms) == 0:
            raise ValueError("不正な入力です")
        self.algorithm = algorithm_factory(len(arms))
        self.arms = arms
        self.steps = steps

    def train(self) -> list[StepResult]:
        cumulative_reward: float = 0.0
        result: list[StepResult] = []
        for _ in range(self.steps):
            chosen_arm = self.algorithm.select_arm()
            reward = self.arms[chosen_arm].draw()
            self.algorithm.update(chosen_arm, reward)

            cumulative_reward += reward
            result.append(StepResult(int(chosen_arm), reward, cumulative_reward))

        return result
