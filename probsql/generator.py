"""Seeded generators for random self-join-free queries and small databases.

Hierarchical queries are built from a random forest over variables: each atom
takes the variables on the path from a root to some node, so any two
variables are either in an ancestor relation (nested atom sets) or never
share an atom (disjoint atom sets), which is exactly the hierarchy property.
"""

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

from .table import Database, Table

AtomSpec = Tuple[str, Tuple[Union[str, int], ...]]
"""``(relation, terms)``; a str term is a variable name, an int is a constant."""


@dataclass(frozen=True)
class QuerySpec:
    """A generated query: atoms over relations ``R0, R1, ...`` with columns ``c0, c1, ...``."""

    atoms: Tuple[AtomSpec, ...]
    head: Tuple[str, ...]

    @property
    def relations(self) -> Dict[str, int]:
        """Relation name to arity."""
        return {name: len(terms) for name, terms in self.atoms}

    @property
    def sql(self) -> str:
        """Render as SQL: ``SELECT DISTINCT`` for queries with a head, else ``EXISTS``."""
        occurrences: Dict[str, List[str]] = {}
        conditions = []
        for i, (_, terms) in enumerate(self.atoms):
            for j, term in enumerate(terms):
                column = "a%d.c%d" % (i, j)
                if isinstance(term, str):
                    occurrences.setdefault(term, []).append(column)
                else:
                    conditions.append("%s = %d" % (column, term))
        for cols in occurrences.values():
            conditions.extend("%s = %s" % (cols[0], c) for c in cols[1:])
        body = "FROM " + ", ".join("%s AS a%d" % (name, i)
                                   for i, (name, _) in enumerate(self.atoms))
        if conditions:
            body += " WHERE " + " AND ".join(conditions)
        if not self.head:
            return "SELECT EXISTS (SELECT * %s)" % body
        return "SELECT DISTINCT %s %s" % (", ".join(occurrences[v][0] for v in self.head), body)

    def __str__(self) -> str:
        atoms = ", ".join("%s(%s)" % (n, ", ".join(map(str, t))) for n, t in self.atoms)
        return "Q(%s) :- %s" % (", ".join(self.head), atoms)


def _finish(rng: random.Random, var_sets: List[List[str]], domain_size: int,
            p_constant: float, p_head: float) -> QuerySpec:
    atoms = []
    for i, vs in enumerate(var_sets):
        terms: List[Union[str, int]] = list(vs)
        if rng.random() < p_constant:
            terms.append(rng.randrange(domain_size))
        rng.shuffle(terms)
        atoms.append(("R%d" % i, tuple(terms)))
    used = sorted({v for vs in var_sets for v in vs})
    head = tuple(v for v in used if rng.random() < p_head)
    return QuerySpec(tuple(atoms), head)


def random_hierarchical_query(rng: random.Random, max_vars: int = 4, max_atoms: int = 4,
                              domain_size: int = 2, p_constant: float = 0.2,
                              p_head: float = 0.25) -> QuerySpec:
    """A random self-join-free query that is hierarchical by construction."""
    n_vars = rng.randint(1, max_vars)
    parent: List[Optional[int]] = [None]
    for i in range(1, n_vars):
        parent.append(rng.choice([None] + list(range(i))))

    def path(v: Optional[int]) -> List[str]:
        names = []
        while v is not None:
            names.append("x%d" % v)
            v = parent[v]
        return names

    var_sets = [path(rng.randrange(n_vars)) for _ in range(rng.randint(1, max_atoms))]
    return _finish(rng, var_sets, domain_size, p_constant, p_head)


def random_query(rng: random.Random, max_vars: int = 4, max_atoms: int = 4,
                 domain_size: int = 2, p_constant: float = 0.2,
                 p_head: float = 0.25) -> QuerySpec:
    """A random self-join-free query; it may or may not be hierarchical."""
    names = ["x%d" % i for i in range(rng.randint(2, max_vars))]
    var_sets = [rng.sample(names, rng.randint(1, 2))
                for _ in range(rng.randint(1, max_atoms))]
    return _finish(rng, var_sets, domain_size, p_constant, p_head)


def random_database(rng: random.Random, relations: Dict[str, int], rows_per_table: int = 8,
                    domain_size: int = 2, max_uncertain: int = 15,
                    p_uncertain: float = 0.8) -> Database:
    """A database with the given relations and at most ``max_uncertain`` uncertain rows.

    Each table gets 1 to ``rows_per_table`` rows drawn uniformly from
    ``range(domain_size) ** arity`` (duplicates allowed). Each row
    is uncertain with probability ``p_uncertain`` until the budget is spent;
    uncertain rows get probabilities in [0.05, 0.95], the rest probability 1.
    """
    tables = {name: Table(name, ["c%d" % j for j in range(arity)])
              for name, arity in relations.items()}
    slots = [(name, tuple(rng.randrange(domain_size) for _ in range(arity)))
             for name, arity in relations.items()
             for _ in range(rng.randint(1, rows_per_table))]
    rng.shuffle(slots)
    budget = max_uncertain
    for name, values in slots:
        if budget > 0 and rng.random() < p_uncertain:
            budget -= 1
            tables[name].add_row(values, rng.uniform(0.05, 0.95))
        else:
            tables[name].add_row(values, 1.0)
    return Database(tables.values())


def generate_case(seed: int, hierarchical: bool = True,
                  max_uncertain: int = 15) -> Tuple[QuerySpec, Database]:
    """Reproducible (query, database) pair for testing and the reference check."""
    rng = random.Random(seed)
    spec = random_hierarchical_query(rng) if hierarchical else random_query(rng)
    return spec, random_database(rng, spec.relations, max_uncertain=max_uncertain)
