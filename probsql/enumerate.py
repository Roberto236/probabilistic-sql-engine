"""Reference semantics: exact probabilities by enumerating possible worlds.

Two implementations are provided:

* :func:`enumerate_worlds` evaluates the query literally in every possible
  world over the uncertain rows of the queried tables. It is the definition
  of the semantics and is meant for tiny inputs.
* :func:`enumeration_probabilities` is a vectorized version used as the
  reference oracle. Because conjunctive queries are monotone, the derivations
  in a world are exactly the derivations of the full database whose rows are
  all present, so it computes the derivations once and then tests all
  ``2**n`` worlds at once with numpy bit masks.

Both refuse inputs with more than ``max_rows`` uncertain rows.
"""

from typing import Dict, List

import numpy as np

from .errors import TooManyWorldsError
from .query import ConjunctiveQuery, find_matches
from .table import Database, RowVar

DEFAULT_MAX_ROWS = 20


def _check_size(n: int, max_rows: int) -> None:
    if n > max_rows:
        raise TooManyWorldsError(
            "possible-world enumeration needs 2**%d worlds; limit is %d uncertain rows"
            % (n, max_rows))


def _world_probabilities(probs: List[float]) -> np.ndarray:
    """Probability of each world ``w`` in ``range(2**n)``; bit i of w = row i present."""
    worlds = np.arange(1 << len(probs), dtype=np.int64)
    weights = np.ones(len(worlds))
    for i, p in enumerate(probs):
        present = ((worlds >> i) & 1).astype(bool)
        weights *= np.where(present, p, 1.0 - p)
    return weights


def enumeration_probabilities(cq: ConjunctiveQuery, db: Database,
                              max_rows: int = DEFAULT_MAX_ROWS) -> Dict[tuple, float]:
    """Exact answer probabilities by summing over all worlds of the relevant rows.

    Only uncertain rows (0 < p < 1) that occur in some derivation are
    enumerated; other rows cannot influence any answer.
    """
    derivations: Dict[tuple, List[frozenset]] = {}
    for answer, rows in find_matches(cq, db):
        derivations.setdefault(answer, []).append(rows)
    relevant = sorted({v for ds in derivations.values() for rows in ds
                       for v in rows if db.prob(v) < 1.0})
    _check_size(len(relevant), max_rows)
    bit = {v: i for i, v in enumerate(relevant)}
    weights = _world_probabilities([db.prob(v) for v in relevant])
    worlds = np.arange(len(weights), dtype=np.int64)

    result = {}
    for answer, ds in derivations.items():
        holds = np.zeros(len(worlds), dtype=bool)
        for rows in ds:
            mask = sum(1 << bit[v] for v in rows if v in bit)
            holds |= (worlds & mask) == mask
        result[answer] = float(weights[holds].sum())
    return result


def enumerate_worlds(cq: ConjunctiveQuery, db: Database,
                     max_rows: int = DEFAULT_MAX_ROWS) -> Dict[tuple, float]:
    """Literal possible-world semantics: run the query in each world and sum.

    Enumerates every uncertain row of every table referenced by the query, so
    it is much slower than :func:`enumeration_probabilities`; use it only to
    validate other evaluators on tiny databases.
    """
    relations = {a.relation for a in cq.atoms}
    rows: List[RowVar] = [v for v in db.uncertain_rows() if v[0] in relations]
    _check_size(len(rows), max_rows)
    result: Dict[tuple, float] = {}
    for w, weight in enumerate(_world_probabilities([db.prob(v) for v in rows])):
        present = frozenset(v for i, v in enumerate(rows) if (w >> i) & 1)
        answers = {answer for answer, _ in find_matches(cq, db, present)}
        for answer in answers:
            result[answer] = result.get(answer, 0.0) + float(weight)
    return result

