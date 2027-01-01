import math
from dataclasses import dataclass
from typing import override

from probs.continuous.rv import ContinuousRV
from probs.rv import RandomVariable


@dataclass(eq=False)
class Normal(ContinuousRV):
    """
    The normal distribution is a type of continuous probability distribution
    for a real-valued random variable.

    The Normal distribution has some unique properties, e.g. combining
    Normal distributions produce Normal distributions.

    https://en.wikipedia.org/wiki/Normal_distribution
    """

    mu: float = 0
    sigma: float = 1

    def __post_init__(self) -> None:
        self._sigma_sq = self.sigma**2

    @override
    def __str__(self) -> str:
        return f"Normal(μ={self.mu}, σ²={self._sigma_sq})"

    @override
    def __add__(self, other: object) -> ContinuousRV:
        if isinstance(other, Normal):
            return Normal(
                self.mu + other.mu, math.sqrt(self._sigma_sq + other._sigma_sq)
            )
        if isinstance(other, RandomVariable):
            return super().__add__(other)
        if isinstance(other, int | float):
            return Normal(self.mu + other, self.sigma)
        return NotImplemented

    @override
    def __sub__(self, other: object) -> ContinuousRV:
        if isinstance(other, Normal):
            return Normal(
                self.mu - other.mu, math.sqrt(self._sigma_sq + other._sigma_sq)
            )
        if isinstance(other, RandomVariable):
            return super().__sub__(other)
        if isinstance(other, int | float):
            return Normal(self.mu - other, self.sigma)
        return NotImplemented

    @override
    def __mul__(self, other: object) -> ContinuousRV:
        if isinstance(other, int | float):
            return Normal(self.mu * other, (self.sigma * other) ** 2)
        return super().__mul__(other)

    @override
    def __truediv__(self, other: object) -> ContinuousRV:
        if isinstance(other, int | float):
            return self * (1 / other)
        return super().__truediv__(other)

    @override
    def median(self) -> float:
        return self.mu

    @override
    def mode(self) -> float:
        return self.mu

    @override
    def expectation(self) -> float:
        return self.mu

    @override
    def variance(self) -> float:
        return self._sigma_sq

    @override
    def pdf(self, x: float) -> float:
        return (
            1
            / math.sqrt(2 * math.pi * self._sigma_sq)
            * math.exp(-((x - self.mu) ** 2) / (2 * self._sigma_sq))
        )

    @override
    def cdf(self, x: float) -> float:
        return (1 + math.erf(x / math.sqrt(2))) / 2
