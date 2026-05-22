from numpy import random


class BernoulliArm:
    def __init__(self, p: float) -> None:
        if p < 0 or p > 1:
            raise ValueError("pは[0,1]の範囲に収まる必要があります。")
        self.p = p
        self.rng = random.default_rng()

    def draw(self) -> float:
        if self.rng.random() > self.p:
            return 0.0
        return 1.0
