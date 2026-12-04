"""probsql: exact query evaluation over tuple-independent probabilistic databases."""

from .engine import QueryResult, evaluate
from .enumerate import enumerate_worlds, enumeration_probabilities
from .errors import (ParseError, ProbSQLError, SchemaError, TooManyWorldsError,
                     UnsafeQueryError)
from .lineage import compute_lineage, dnf_probability, format_dnf, lineage_probabilities
from .query import (Atom, ConjunctiveQuery, Const, Var, compile_query, find_matches,
                    hierarchy_violation, is_hierarchical)
from .safe_plan import check_safe, is_safe, safe_probabilities
from .sql import parse, tokenize
from .table import Database, RowVar, Table

__version__ = "0.1.0"

__all__ = [
    "Atom", "ConjunctiveQuery", "Const", "Database", "ParseError", "ProbSQLError",
    "QueryResult", "RowVar", "SchemaError", "Table", "TooManyWorldsError",
    "UnsafeQueryError", "Var", "check_safe", "compile_query", "compute_lineage",
    "dnf_probability", "enumerate_worlds", "enumeration_probabilities", "evaluate",
    "find_matches", "format_dnf", "hierarchy_violation", "is_hierarchical", "is_safe",
    "lineage_probabilities", "parse", "safe_probabilities", "tokenize",
]
