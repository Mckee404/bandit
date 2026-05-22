from typing import Protocol


class Algorithm(Protocol):
    def select_arm(self) -> int: ...

    def update(self, chosen_arm: int, reward: float) -> None: ...
