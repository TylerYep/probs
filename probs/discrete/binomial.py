import math
from dataclasses import dataclass
from typing import override

from probs.counting import nCr
from probs.discrete.rv import DiscreteRV


@dataclass(eq=False)
class Binomial(DiscreteRV):
    """
    The binomial distribution with parameters n and p is the discrete
    probability distribution of the number of successes in a sequence of n
    independent experiments, each asking a yes–no question, and each with its
    own boolean-valued outcome: success/yes/true/one (with probability p) or
    failure/no/false/zero (with probability q = 1 − p)

    https://en.wikipedia.org/wiki/Binomial_distribution

    :param n: Number of trials.
    :param p: Probability of success in an individual trial.
    """

    n: int = 0
    p: float = 1

    def __post_init__(self) -> None:
        if not 0 <= self.p <= 1:
            raise ValueError("p must be between 0 and 1.")

    @override
    def median(self) -> float:
        return math.floor(self.n * self.p)

    @override
    def mode(self) -> float:
        return math.floor((self.n + 1) * self.p)

    @override
    def expectation(self) -> float:
        return self.n * self.p

    @override
    def variance(self) -> float:
        return self.n * self.p * (1 - self.p)

    @override
    def pdf(self, x: float) -> float:
        k = int(x)
        result = nCr(self.n, k) * float(self.p**k)
        # Cannot raise 0 to the negative power
        if self.p == 1:
            return result
        return result * float((1 - self.p) ** (self.n - k))
