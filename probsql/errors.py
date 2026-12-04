"""Exception hierarchy for probsql."""


class ProbSQLError(Exception):
    """Base class for all errors raised by probsql."""


class ParseError(ProbSQLError):
    """The SQL text is not in the supported subset."""


class SchemaError(ProbSQLError):
    """A table or column reference cannot be resolved, or table data is malformed."""


class UnsafeQueryError(ProbSQLError):
    """No safe (extensional) plan exists for the query.

    Raised for non-hierarchical or self-joining queries when a safe plan is
    requested, since their probability is #P-hard in general.
    """


class TooManyWorldsError(ProbSQLError):
    """Possible-world enumeration was refused because the input is too large."""
