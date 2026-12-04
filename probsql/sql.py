"""Tokenizer, AST and recursive-descent parser for the supported SQL subset.

Grammar (keywords are case-insensitive)::

    statement   := query [';']
    query       := SELECT EXISTS '(' select ')'
                 | select
    select      := SELECT [DISTINCT] select_list
                   FROM table_ref (',' table_ref)*
                   [WHERE condition (AND condition)*]
    select_list := '*' | column (',' column)*
    table_ref   := IDENT [[AS] IDENT]
    condition   := operand '=' operand
    operand     := column | NUMBER | STRING
    column      := IDENT ['.' IDENT]

The parser only builds an AST; name resolution against a schema happens in
:mod:`probsql.query`.
"""

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

from .errors import ParseError

KEYWORDS = frozenset({"SELECT", "DISTINCT", "FROM", "AS", "WHERE", "AND", "EXISTS"})

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<number>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)
  | (?P<string>'(?:[^']|'')*')
  | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<symbol>[(),.=*;])
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class Token:
    """A lexical token. ``kind`` is KEYWORD, IDENT, NUMBER, STRING, SYMBOL or EOF."""

    kind: str
    value: Union[str, int, float]
    pos: int


def tokenize(text: str) -> List[Token]:
    """Split ``text`` into tokens, ending with a single EOF token."""
    tokens = []
    pos = 0
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if m is None:
            raise ParseError("unexpected character %r at position %d" % (text[pos], pos))
        kind, raw = m.lastgroup, m.group()
        if kind == "number":
            is_float = any(c in raw for c in ".eE")
            tokens.append(Token("NUMBER", float(raw) if is_float else int(raw), pos))
        elif kind == "string":
            tokens.append(Token("STRING", raw[1:-1].replace("''", "'"), pos))
        elif kind == "ident":
            upper = raw.upper()
            if upper in KEYWORDS:
                tokens.append(Token("KEYWORD", upper, pos))
            else:
                tokens.append(Token("IDENT", raw, pos))
        elif kind == "symbol":
            tokens.append(Token("SYMBOL", raw, pos))
        pos = m.end()
    tokens.append(Token("EOF", "", pos))
    return tokens


# --------------------------------------------------------------------------- AST


@dataclass(frozen=True)
class ColumnRef:
    """A possibly qualified column reference such as ``r.x`` or ``x``."""

    column: str
    table: Optional[str] = None

    def to_sql(self) -> str:
        return "%s.%s" % (self.table, self.column) if self.table else self.column


@dataclass(frozen=True)
class Literal:
    """A numeric or string constant."""

    value: Union[int, float, str]

    def to_sql(self) -> str:
        if isinstance(self.value, str):
            return "'%s'" % self.value.replace("'", "''")
        return repr(self.value)


Operand = Union[ColumnRef, Literal]


@dataclass(frozen=True)
class TableRef:
    """A FROM-clause item; ``alias`` defaults to the table name."""

    name: str
    alias: Optional[str] = None

    @property
    def binding(self) -> str:
        return self.alias or self.name

    def to_sql(self) -> str:
        return "%s AS %s" % (self.name, self.alias) if self.alias else self.name


@dataclass(frozen=True)
class Equality:
    """A WHERE-clause conjunct ``left = right``."""

    left: Operand
    right: Operand

    def to_sql(self) -> str:
        return "%s = %s" % (self.left.to_sql(), self.right.to_sql())


@dataclass(frozen=True)
class SelectStatement:
    """A parsed query.

    ``columns`` is ``None`` for ``SELECT *``. ``exists`` marks a boolean query
    ``SELECT EXISTS (...)``; its select list is irrelevant to the result.
    """

    columns: Optional[Tuple[ColumnRef, ...]]
    tables: Tuple[TableRef, ...]
    conditions: Tuple[Equality, ...] = ()
    distinct: bool = False
    exists: bool = False

    def to_sql(self) -> str:
        """Render the statement back to canonical SQL text."""
        cols = "*" if self.columns is None else ", ".join(c.to_sql() for c in self.columns)
        sql = "SELECT %s%s FROM %s" % (
            "DISTINCT " if self.distinct else "",
            cols,
            ", ".join(t.to_sql() for t in self.tables),
        )
        if self.conditions:
            sql += " WHERE " + " AND ".join(c.to_sql() for c in self.conditions)
        return "SELECT EXISTS (%s)" % sql if self.exists else sql


# ------------------------------------------------------------------------ parser


class _Parser:
    def __init__(self, text: str):
        self.tokens = tokenize(text)
        self.i = 0

    @property
    def tok(self) -> Token:
        return self.tokens[self.i]

    def _error(self, expected: str) -> ParseError:
        t = self.tok
        found = "end of input" if t.kind == "EOF" else repr(t.value)
        return ParseError("expected %s at position %d, found %s" % (expected, t.pos, found))

    def accept(self, kind: str, value=None) -> Optional[Token]:
        t = self.tok
        if t.kind == kind and (value is None or t.value == value):
            self.i += 1
            return t
        return None

    def expect(self, kind: str, value=None) -> Token:
        t = self.accept(kind, value)
        if t is None:
            raise self._error(value if value is not None else kind.lower())
        return t

    def statement(self) -> SelectStatement:
        self.expect("KEYWORD", "SELECT")
        if self.accept("KEYWORD", "EXISTS"):
            self.expect("SYMBOL", "(")
            self.expect("KEYWORD", "SELECT")
            inner = self.select_body()
            self.expect("SYMBOL", ")")
            stmt = SelectStatement(inner.columns, inner.tables, inner.conditions,
                                   inner.distinct, exists=True)
        else:
            stmt = self.select_body()
        self.accept("SYMBOL", ";")
        if self.tok.kind != "EOF":
            raise self._error("end of input")
        return stmt

    def select_body(self) -> SelectStatement:
        distinct = self.accept("KEYWORD", "DISTINCT") is not None
        if self.accept("SYMBOL", "*"):
            columns = None
        else:
            columns = [self.column()]
            while self.accept("SYMBOL", ","):
                columns.append(self.column())
            columns = tuple(columns)
        self.expect("KEYWORD", "FROM")
        tables = [self.table_ref()]
        while self.accept("SYMBOL", ","):
            tables.append(self.table_ref())
        conditions = []
        if self.accept("KEYWORD", "WHERE"):
            conditions.append(self.condition())
            while self.accept("KEYWORD", "AND"):
                conditions.append(self.condition())
        return SelectStatement(columns, tuple(tables), tuple(conditions), distinct)

    def column(self) -> ColumnRef:
        first = self.expect("IDENT").value
        if self.accept("SYMBOL", "."):
            return ColumnRef(self.expect("IDENT").value, table=first)
        return ColumnRef(first)

    def table_ref(self) -> TableRef:
        name = self.expect("IDENT").value
        if self.accept("KEYWORD", "AS"):
            return TableRef(name, self.expect("IDENT").value)
        alias = self.accept("IDENT")
        return TableRef(name, alias.value if alias else None)

    def operand(self) -> Operand:
        t = self.accept("NUMBER") or self.accept("STRING")
        if t is not None:
            return Literal(t.value)
        if self.tok.kind == "IDENT":
            return self.column()
        raise self._error("column or constant")

    def condition(self) -> Equality:
        left = self.operand()
        self.expect("SYMBOL", "=")
        return Equality(left, self.operand())


def parse(text: str) -> SelectStatement:
    """Parse one SQL statement of the supported subset into a :class:`SelectStatement`."""
    return _Parser(text).statement()
