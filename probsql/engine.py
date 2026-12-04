"""Top-level query entry point and method selection."""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Union

from .enumerate import DEFAULT_MAX_ROWS, enumeration_probabilities
from .errors import TooManyWorldsError, UnsafeQueryError
from .lineage import lineage_probabilities
from .query import ConjunctiveQuery, compile_query
from .safe_plan import check_safe, safe_probabilities
from .sql import SelectStatement
from .table import Database

METHODS = ("auto", "safe", "lineage", "enumerate")


@dataclass
class QueryResult:
    """Answer tuples with their marginal probabilities.

    ``method`` records the evaluator that produced the numbers. For a Boolean
    query the single possible answer is ``()``; use :attr:`probability`.
    """

    query: ConjunctiveQuery
    columns: Tuple[str, ...]
    probabilities: Dict[tuple, float]
    method: str

    @property
    def probability(self) -> float:
        """Probability of a Boolean query (0.0 when it has no derivation)."""
        return self.probabilities.get((), 0.0)

    def rows(self) -> List[Tuple[tuple, float]]:
        """Answers sorted by decreasing probability, ties by answer value."""
        return sorted(self.probabilities.items(), key=lambda kv: (-kv[1], repr(kv[0])))


def evaluate(query: Union[str, SelectStatement], db: Database, method: str = "auto",
             max_enum_rows: int = DEFAULT_MAX_ROWS) -> QueryResult:
    """Evaluate ``query`` on ``db`` and return exact answer probabilities.

    Methods:

    * ``"safe"``: safe plan; raises :class:`UnsafeQueryError` if none exists.
    * ``"lineage"``: lineage DNF + Shannon expansion (exponential worst case).
    * ``"enumerate"``: possible-world enumeration over at most ``max_enum_rows``
      relevant uncertain rows; raises :class:`TooManyWorldsError` beyond that.
    * ``"auto"``: the safe plan if one exists, otherwise enumeration if the
      input is small enough, otherwise :class:`UnsafeQueryError`.
    """
    if method not in METHODS:
        raise ValueError("unknown method %r; choose from %s" % (method, ", ".join(METHODS)))
    cq = compile_query(query, db)
    if method == "auto":
        try:
            check_safe(cq)
            method = "safe"
        except UnsafeQueryError as exc:
            try:
                probs = enumeration_probabilities(cq, db, max_enum_rows)
            except TooManyWorldsError:
                raise UnsafeQueryError(
                    "%s; the input is too large for enumeration fallback "
                    "(use method='lineage' for exponential-time exact evaluation)"
                    % exc) from None
            return QueryResult(cq, cq.head_names, probs, "enumerate")
    if method == "safe":
        probs = safe_probabilities(cq, db)
    elif method == "lineage":
        probs = lineage_probabilities(cq, db)
    else:
        probs = enumeration_probabilities(cq, db, max_enum_rows)
    return QueryResult(cq, cq.head_names, probs, method)
