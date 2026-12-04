"""In-memory tuple-independent tables.

Every row of a :class:`Table` is an independent Boolean random variable that is
true (the row exists) with the row's probability. A row is identified across
the engine by a :data:`RowVar`, the pair ``(table_name, row_index)``.
"""

import csv
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from .errors import SchemaError

RowVar = Tuple[str, int]
"""Identifier of one uncertain row: ``(table name, row index)``."""


def _parse_cell(text: str):
    """Convert a CSV cell to int or float when it looks numeric, else keep the string."""
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


class Table:
    """A named relation whose rows each carry an independent existence probability."""

    def __init__(self, name: str, columns: Sequence[str],
                 rows: Iterable[Sequence] = (), probs: Optional[Iterable[float]] = None):
        if len(set(columns)) != len(columns):
            raise SchemaError("duplicate column names in table %r" % name)
        self.name = name
        self.columns = tuple(columns)
        self.rows: List[tuple] = []
        self.probs: List[float] = []
        rows = list(rows)
        probs = [1.0] * len(rows) if probs is None else list(probs)
        if len(probs) != len(rows):
            raise SchemaError("table %r: %d rows but %d probabilities"
                              % (name, len(rows), len(probs)))
        for row, p in zip(rows, probs):
            self.add_row(row, p)

    def add_row(self, values: Sequence, prob: float = 1.0) -> int:
        """Append a row and return its index."""
        values = tuple(values)
        if len(values) != len(self.columns):
            raise SchemaError("table %r expects %d values, got %d"
                              % (self.name, len(self.columns), len(values)))
        prob = float(prob)
        if not 0.0 <= prob <= 1.0:
            raise SchemaError("table %r: probability %r outside [0, 1]" % (self.name, prob))
        self.rows.append(values)
        self.probs.append(prob)
        return len(self.rows) - 1

    def column_index(self, column: str) -> int:
        try:
            return self.columns.index(column)
        except ValueError:
            raise SchemaError("table %r has no column %r" % (self.name, column)) from None

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[Tuple[int, tuple, float]]:
        """Iterate over ``(row_index, values, probability)``."""
        for i, (row, p) in enumerate(zip(self.rows, self.probs)):
            yield i, row, p

    def __repr__(self) -> str:
        return "Table(%r, columns=%r, %d rows)" % (self.name, self.columns, len(self.rows))

    @classmethod
    def from_csv(cls, path: str, name: str, prob_column: str = "prob") -> "Table":
        """Load a table from a CSV file with a header row.

        The column named ``prob_column`` holds each row's probability; all other
        columns become data columns. Numeric-looking cells are parsed as int or
        float, everything else stays a string.
        """
        with open(path, newline="") as fh:
            reader = csv.reader(fh)
            try:
                header = [h.strip() for h in next(reader)]
            except StopIteration:
                raise SchemaError("%s: empty CSV file" % path) from None
            if len(set(header)) != len(header):
                raise SchemaError("%s: duplicate column names in CSV header" % path)
            if prob_column not in header:
                raise SchemaError("%s: missing probability column %r" % (path, prob_column))
            p_idx = header.index(prob_column)
            table = cls(name, [h for i, h in enumerate(header) if i != p_idx])
            for line_no, record in enumerate(reader, start=2):
                if not record:
                    continue
                if len(record) != len(header):
                    raise SchemaError("%s:%d: expected %d fields, got %d"
                                      % (path, line_no, len(header), len(record)))
                values = [_parse_cell(v.strip()) for i, v in enumerate(record) if i != p_idx]
                try:
                    prob = float(record[p_idx])
                except ValueError:
                    raise SchemaError("%s:%d: bad probability %r"
                                      % (path, line_no, record[p_idx])) from None
                table.add_row(values, prob)
        return table


class Database:
    """A collection of named tuple-independent tables."""

    def __init__(self, tables: Iterable[Table] = ()):
        self.tables: Dict[str, Table] = {}
        for t in tables:
            self.add_table(t)

    def add_table(self, table: Table) -> None:
        if table.name in self.tables:
            raise SchemaError("table %r already exists" % table.name)
        self.tables[table.name] = table

    def load_csv(self, path: str, name: str, prob_column: str = "prob") -> Table:
        """Load a CSV file (see :meth:`Table.from_csv`) and register it under ``name``."""
        table = Table.from_csv(path, name, prob_column)
        self.add_table(table)
        return table

    def __getitem__(self, name: str) -> Table:
        try:
            return self.tables[name]
        except KeyError:
            raise SchemaError("unknown table %r" % name) from None

    def prob(self, var: RowVar) -> float:
        """Probability of the row identified by ``var``."""
        return self.tables[var[0]].probs[var[1]]

    def uncertain_rows(self) -> List[RowVar]:
        """All rows with probability strictly between 0 and 1."""
        return [(t.name, i) for t in self.tables.values()
                for i, _, p in t if 0.0 < p < 1.0]
