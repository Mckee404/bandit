import random


class NormalArm:
    def __init__(self, mu: float, sigma: float) -> None:
        if sigma < 0:
            raise ValueError("sigma must be non-negative")
        self.mu = mu
        self.sigma = sigma

    def draw(self) -> float:
        return random.gauss(self.mu, self.sigma)
