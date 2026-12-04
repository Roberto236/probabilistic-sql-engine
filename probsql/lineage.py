"""Lineage (provenance) formulas and their exact probability.

The lineage of an answer tuple is a monotone DNF over row variables: one
conjunctive clause per way of deriving the answer from rows of the database.
The answer is in a random world exactly when some clause has all its rows
present.

:func:`dnf_probability` computes the exact probability of such a DNF by
recursive decomposition: independent clause groups are combined with
``1 - prod(1 - p)``, a single clause is a product, a variable shared by all
clauses is factored out, and otherwise the formula is split by Shannon
expansion on its most frequent variable. Worst-case cost is exponential.
"""

from collections import Counter
from typing import Callable, Dict, FrozenSet, Iterable, List, Tuple

from .query import ConjunctiveQuery, find_matches
from .table import Database, RowVar

Clause = FrozenSet[RowVar]
DNF = FrozenSet[Clause]


def minimize(clauses: Iterable[Clause]) -> DNF:
    """Remove duplicate and absorbed clauses (a clause absorbs any strict superset)."""
    unique = sorted(set(clauses), key=len)
    kept: List[Clause] = []
    for c in unique:
        if not any(k <= c for k in kept):
            kept.append(c)
    return frozenset(kept)


def compute_lineage(cq: ConjunctiveQuery, db: Database) -> Dict[tuple, DNF]:
    """Map each answer tuple of ``cq`` to its minimized DNF lineage.

    For a Boolean query the only possible answer is the empty tuple ``()``; it
    is absent from the result when the query has no derivation at all.
    """
    raw: Dict[tuple, List[Clause]] = {}
    for answer, rows in find_matches(cq, db):
        raw.setdefault(answer, []).append(rows)
    return {answer: minimize(clauses) for answer, clauses in raw.items()}


def format_dnf(dnf: DNF) -> str:
    """Human-readable rendering, e.g. ``R#0 & S#2 | R#1``."""
    if not dnf:
        return "false"
    clauses = sorted(" & ".join("%s#%d" % v for v in sorted(c)) or "true" for c in dnf)
    return " | ".join(clauses)


def _components(dnf: DNF) -> List[DNF]:
    """Partition clauses into groups that share no variables (union-find)."""
    clauses = list(dnf)
    parent = list(range(len(clauses)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: Dict[RowVar, int] = {}
    for i, clause in enumerate(clauses):
        for v in clause:
            if v in owner:
                parent[find(i)] = find(owner[v])
            else:
                owner[v] = i
    groups: Dict[int, List[Clause]] = {}
    for i, clause in enumerate(clauses):
        groups.setdefault(find(i), []).append(clause)
    return [frozenset(g) for g in groups.values()]


def dnf_probability(dnf: DNF, prob: Callable[[RowVar], float]) -> float:
    """Exact probability that the monotone DNF ``dnf`` is true.

    ``prob`` maps each row variable to its (independent) probability.
    """
    cache: Dict[DNF, float] = {}

    def condition(f: DNF, var: RowVar, value: bool) -> DNF:
        if value:
            return minimize(c - {var} for c in f)
        return frozenset(c for c in f if var not in c)

    def p(f: DNF) -> float:
        if not f:
            return 0.0
        if frozenset() in f:
            return 1.0
        if f in cache:
            return cache[f]
        if len(f) == 1:
            result = 1.0
            for v in next(iter(f)):
                result *= prob(v)
        else:
            parts = _components(f)
            if len(parts) > 1:
                miss = 1.0
                for part in parts:
                    miss *= 1.0 - p(part)
                result = 1.0 - miss
            else:
                common = frozenset.intersection(*f)
                if common:
                    factor = 1.0
                    for v in common:
                        factor *= prob(v)
                    result = factor * p(frozenset(c - common for c in f))
                else:
                    counts = Counter(v for c in f for v in c)
                    var = max(counts, key=lambda v: (counts[v], v))
                    pv = prob(var)
                    result = (pv * p(condition(f, var, True))
                              + (1.0 - pv) * p(condition(f, var, False)))
        cache[f] = result
        return result

    return p(dnf)


def lineage_probabilities(cq: ConjunctiveQuery, db: Database) -> Dict[tuple, float]:
    """Exact answer probabilities via lineage and :func:`dnf_probability`."""
    return {answer: dnf_probability(dnf, db.prob)
            for answer, dnf in compute_lineage(cq, db).items()}


def lineage_variables(lineage: Dict[tuple, DNF]) -> Tuple[RowVar, ...]:
    """Sorted tuple of all row variables mentioned in a lineage map."""
    return tuple(sorted({v for dnf in lineage.values() for c in dnf for v in c}))
