from dataclasses import dataclass
from typing import override

from probs.discrete.rv import DiscreteRV


@dataclass(eq=False)
class Bernoulli(DiscreteRV):
    p: float = 1

    def __post_init__(self) -> None:
        if not 0 <= self.p <= 1:
            raise ValueError("p must be between 0 and 1.")

    @override
    def median(self) -> float:
        if self.p == 0.5:
            return 0.5
        return 1 if self.p > 0.5 else 0

    @override
    def mode(self) -> float:
        if self.p == 0.5:
            return 0
        return 1 if self.p > 0.5 else 0

    @override
    def expectation(self) -> float:
        return self.p

    @override
    def variance(self) -> float:
        return self.p * (1 - self.p)

    @override
    def pdf(self, x: float) -> float:
        k = int(x)
        return self.p if k == 1 else 1 - self.p

    @override
    def cdf(self, x: float) -> float:
        k = int(x)
        if k < 0:
            return 0
        if k >= 1:
            return 1
        return 1 - self.p
