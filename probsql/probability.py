"""Numerically stable combinations of independent event probabilities."""

from math import expm1, fsum, log1p
from typing import Iterable


def independent_union(probabilities: Iterable[float]) -> float:
    """Return ``1 - prod(1 - p)`` without losing very small probabilities."""
    log_miss = []
    for p in probabilities:
        if p == 1.0:
            return 1.0
        log_miss.append(log1p(-p))
    return -expm1(fsum(log_miss))
