"""Conjunctive-query representation, compilation from SQL, and structural analysis.

A query such as ``SELECT DISTINCT r.x FROM R r, S s WHERE r.x = s.x`` is
compiled to the conjunctive query ``Q(x) :- R(x), S(x, y)``: one atom per FROM
item, one variable per equivalence class of columns under the WHERE equalities,
and constants where a class is equated with a literal.
"""

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, FrozenSet, Iterator, List, Optional, Tuple, Union

from .errors import SchemaError
from .sql import ColumnRef, Literal, SelectStatement, parse
from .table import Database, RowVar


@dataclass(frozen=True)
class Var:
    """A query variable."""

    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Const:
    """A constant appearing in an atom or in the head."""

    value: Union[int, float, str]

    def __str__(self) -> str:
        return repr(self.value)


Term = Union[Var, Const]


@dataclass(frozen=True)
class Atom:
    """One relational atom: a FROM item with a term for each of its columns."""

    relation: str
    alias: str
    terms: Tuple[Term, ...]

    @property
    def variables(self) -> FrozenSet[Var]:
        return frozenset(t for t in self.terms if isinstance(t, Var))

    def __str__(self) -> str:
        return "%s(%s)" % (self.relation, ", ".join(str(t) for t in self.terms))


@dataclass(frozen=True)
class ConjunctiveQuery:
    """A conjunctive query with set semantics.

    ``head`` is empty for a Boolean query. ``satisfiable`` is False when the
    WHERE clause equates a column with two different constants; such a query
    has no answers.
    """

    head: Tuple[Term, ...]
    atoms: Tuple[Atom, ...]
    head_names: Tuple[str, ...] = ()
    satisfiable: bool = True

    @property
    def is_boolean(self) -> bool:
        return not self.head

    @property
    def variables(self) -> FrozenSet[Var]:
        return frozenset().union(*(a.variables for a in self.atoms))

    @property
    def head_variables(self) -> FrozenSet[Var]:
        return frozenset(t for t in self.head if isinstance(t, Var))

    @property
    def existential_variables(self) -> FrozenSet[Var]:
        return self.variables - self.head_variables

    @property
    def has_self_join(self) -> bool:
        names = [a.relation for a in self.atoms]
        return len(names) != len(set(names))

    def __str__(self) -> str:
        body = ", ".join(str(a) for a in self.atoms) if self.satisfiable else "false"
        return "Q(%s) :- %s" % (", ".join(str(t) for t in self.head), body)


# ------------------------------------------------------------------ compilation


def compile_query(query: Union[str, SelectStatement], db: Database) -> ConjunctiveQuery:
    """Resolve a parsed (or raw SQL) query against ``db``'s schema into a CQ."""
    stmt = parse(query) if isinstance(query, str) else query
    tables = []
    for ref in stmt.tables:
        if any(ref.binding == b for b, _ in tables):
            raise SchemaError("duplicate table alias %r" % ref.binding)
        tables.append((ref.binding, db[ref.name]))

    positions = [(ti, ci) for ti, (_, t) in enumerate(tables) for ci in range(len(t.columns))]
    parent = {p: p for p in positions}

    def find(p):
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    def resolve(col: ColumnRef) -> Tuple[int, int]:
        hits = [(ti, t.columns.index(col.column)) for ti, (b, t) in enumerate(tables)
                if (col.table is None or col.table == b) and col.column in t.columns]
        if not hits:
            raise SchemaError("unknown column %r" % col.to_sql())
        if len(hits) > 1:
            raise SchemaError("ambiguous column %r" % col.to_sql())
        return hits[0]

    constants: Dict[Tuple[int, int], List] = {}
    satisfiable = True
    for cond in stmt.conditions:
        left, right = cond.left, cond.right
        if isinstance(left, Literal) and isinstance(right, Literal):
            satisfiable &= left.value == right.value
            continue
        if isinstance(left, Literal):
            left, right = right, left
        a = find(resolve(left))
        if isinstance(right, Literal):
            constants.setdefault(a, []).append(right.value)
        else:
            b = find(resolve(right))
            if a != b:
                parent[b] = a
                constants.setdefault(a, []).extend(constants.pop(b, []))

    terms: Dict[Tuple[int, int], Term] = {}
    for p in positions:
        root = find(p)
        if root not in terms:
            values = constants.get(root, [])
            if any(v != values[0] for v in values):
                satisfiable = False
            ti, ci = root
            terms[root] = (Const(values[0]) if values
                           else Var("%s.%s" % (tables[ti][0], tables[ti][1].columns[ci])))
    atoms = tuple(
        Atom(t.name, b, tuple(terms[find((ti, ci))] for ci in range(len(t.columns))))
        for ti, (b, t) in enumerate(tables))

    if stmt.exists:
        head_cols: List[Tuple[str, Tuple[int, int]]] = []
    elif stmt.columns is None:
        head_cols = [("%s.%s" % (tables[ti][0], tables[ti][1].columns[ci]), (ti, ci))
                     for ti, ci in positions]
    else:
        head_cols = [(c.to_sql(), resolve(c)) for c in stmt.columns]
    return ConjunctiveQuery(
        head=tuple(terms[find(p)] for _, p in head_cols),
        atoms=atoms,
        head_names=tuple(name for name, _ in head_cols),
        satisfiable=satisfiable,
    )


# ------------------------------------------------------------------- analysis


def hierarchy_violation(cq: ConjunctiveQuery) -> Optional[Tuple[Var, Var]]:
    """Return a pair of existential variables violating the hierarchy, or None.

    Dalvi-Suciu criterion: for every pair of existential variables x, y the
    sets of atoms containing them, at(x) and at(y), must be nested or
    disjoint. Head variables are treated as constants, because each answer
    fixes their values.
    """
    at = {x: frozenset(i for i, a in enumerate(cq.atoms) if x in a.variables)
          for x in sorted(cq.existential_variables, key=lambda v: v.name)}
    for x, y in combinations(at, 2):
        ax, ay = at[x], at[y]
        if ax & ay and not (ax <= ay or ay <= ax):
            return x, y
    return None


def is_hierarchical(cq: ConjunctiveQuery) -> bool:
    """True if ``cq`` satisfies the Dalvi-Suciu hierarchy criterion."""
    return hierarchy_violation(cq) is None


def find_matches(cq: ConjunctiveQuery, db: Database,
                 present: Optional[FrozenSet[RowVar]] = None
                 ) -> Iterator[Tuple[tuple, FrozenSet[RowVar]]]:
    """Enumerate the deterministic join of ``cq`` over ``db``.

    Yields ``(answer, rows)`` for every assignment of rows to atoms that
    satisfies the query, where ``answer`` is the head tuple and ``rows`` the set
    of row variables used. Rows with probability 0 never participate. If
    ``present`` is given, only rows in that set (plus rows with probability 1)
    are considered, i.e. the query is evaluated in that possible world.
    """
    if not cq.satisfiable:
        return
    atoms = cq.atoms
    candidates = []
    for atom in atoms:
        rows = []
        for i, values, p in db[atom.relation]:
            if p == 0.0 or (present is not None and p < 1.0
                            and (atom.relation, i) not in present):
                continue
            if all(not isinstance(t, Const) or t.value == v
                   for t, v in zip(atom.terms, values)):
                rows.append(((atom.relation, i), values))
        candidates.append(rows)

    def extend(k: int, binding: Dict[Var, object], used: Tuple[RowVar, ...]):
        if k == len(atoms):
            answer = tuple(binding[t] if isinstance(t, Var) else t.value for t in cq.head)
            yield answer, frozenset(used)
            return
        for var, values in candidates[k]:
            new = dict(binding)
            for t, v in zip(atoms[k].terms, values):
                if isinstance(t, Var):
                    if new.setdefault(t, v) != v:
                        break
            else:
                yield from extend(k + 1, new, used + (var,))

    yield from extend(0, {}, ())
