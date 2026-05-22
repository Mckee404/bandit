from typing import Protocol


class Arm(Protocol):
    def draw(self) -> float: ...
