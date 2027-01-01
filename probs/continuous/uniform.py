from dataclasses import dataclass
from typing import override

from probs.continuous.rv import ContinuousRV


@dataclass(eq=False)
class Uniform(ContinuousRV):
    a: float = 0
    b: float = 1

    @override
    def median(self) -> float:
        return 0.5 * (self.a + self.b)

    @override
    def mode(self) -> float:
        # Any value between (a, b)
        return 0.5 * (self.a + self.b)

    @override
    def expectation(self) -> float:
        return 0.5 * (self.a + self.b)

    @override
    def variance(self) -> float:
        return ((self.b - self.a) ** 2) / 12

    @override
    def pdf(self, x: float) -> float:
        if self.a <= x <= self.b:
            return 1 / (self.b - self.a)
        return 0

    @override
    def cdf(self, x: float) -> float:
        if x < self.a:
            return 0
        if x > self.b:
            return 1
        return (x - self.a) / (self.b - self.a)
