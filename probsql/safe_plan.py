"""Safe-plan (extensional) evaluation for hierarchical, self-join-free queries.

For a Boolean self-join-free query q the evaluator applies two rules
recursively, both justified by tuple independence:

* **Independent join.** If q splits into sub-queries that share no
  variables, they touch disjoint sets of rows, so
  ``P(q) = prod P(q_i)``.
* **Independent project.** If q is connected and some variable x occurs in
  every atom (a root variable), then the groundings q[x := a] for different
  constants a touch disjoint sets of rows, so
  ``P(q) = 1 - prod_a (1 - P(q[x := a]))``.

A ground atom R(a, b) is the base case: ``1 - prod(1 - p)`` over the
(possibly duplicated) rows equal to (a, b). Every connected hierarchical query
has a root variable, so the recursion always succeeds on hierarchical input;
non-hierarchical or self-joining queries are refused with
:class:`UnsafeQueryError`. Non-Boolean queries are evaluated by fixing the
head variables to each candidate answer.
"""

from collections import defaultdict
from typing import Dict, List, Tuple

from .errors import UnsafeQueryError
from .probability import independent_union
from .query import ConjunctiveQuery, Const, Term, Var, find_matches, hierarchy_violation
from .table import Database

# A subgoal is an atom's terms plus the (values, probability) rows that still
# agree with every constant among those terms.
Subgoal = Tuple[Tuple[Term, ...], List[Tuple[tuple, float]]]


def check_safe(cq: ConjunctiveQuery) -> None:
    """Raise :class:`UnsafeQueryError` unless ``cq`` admits a safe plan."""
    if cq.has_self_join:
        raise UnsafeQueryError(
            "query %s has a self-join; safe plans are only supported for "
            "self-join-free queries" % cq)
    witness = hierarchy_violation(cq)
    if witness is not None:
        x, y = witness
        raise UnsafeQueryError(
            "query %s is not hierarchical: the atoms containing %s and %s overlap "
            "but neither set contains the other, so no safe plan exists "
            "(the problem is #P-hard in general)" % (cq, x, y))


def is_safe(cq: ConjunctiveQuery) -> bool:
    """True if :func:`check_safe` would accept ``cq``."""
    return not cq.has_self_join and hierarchy_violation(cq) is None


def _substitute(goal: Subgoal, var: Var, value) -> Subgoal:
    terms, rows = goal
    hits = [i for i, t in enumerate(terms) if t == var]
    if not hits:
        return goal
    new_terms = tuple(Const(value) if t == var else t for t in terms)
    return new_terms, [(vals, p) for vals, p in rows if all(vals[i] == value for i in hits)]


def _variables(goal: Subgoal) -> frozenset:
    return frozenset(t for t in goal[0] if isinstance(t, Var))


def _components(goals: List[Subgoal]) -> List[List[Subgoal]]:
    """Group subgoals into connected components of the shared-variable graph."""
    components: List[Tuple[set, List[Subgoal]]] = []
    for goal in goals:
        vs = set(_variables(goal))
        merged = [goal]
        rest = []
        for cvars, cgoals in components:
            if vs & cvars:
                vs |= cvars
                merged.extend(cgoals)
            else:
                rest.append((cvars, cgoals))
        components = rest + [(vs, merged)]
    return [goals for _, goals in components]


def _probability(goals: List[Subgoal]) -> float:
    """Probability of the Boolean conjunction of ``goals``."""
    if any(not rows for _, rows in goals):
        return 0.0
    components = _components(goals)
    if len(components) > 1:
        result = 1.0
        for component in components:
            result *= _probability(component)
        return result

    if len(goals) == 1 and not _variables(goals[0]):
        return independent_union(p for _, p in goals[0][1])

    roots = frozenset.intersection(*(_variables(g) for g in goals))
    if not roots:
        raise UnsafeQueryError("no root variable in connected sub-query; "
                               "query is not hierarchical")
    root = min(roots, key=lambda v: v.name)
    # Partition each subgoal's rows by the value they give the root variable.
    by_value: List[Dict[object, List]] = []
    for terms, rows in goals:
        first = terms.index(root)
        groups = defaultdict(list)
        for vals, p in rows:
            groups[vals[first]].append((vals, p))
        by_value.append(groups)
    domain = set(by_value[0]).intersection(*by_value[1:])
    probabilities = []
    for value in domain:
        grounded = [_substitute((terms, groups[value]), root, value)
                    for (terms, _), groups in zip(goals, by_value)]
        probabilities.append(_probability(grounded))
    return independent_union(probabilities)


def safe_probabilities(cq: ConjunctiveQuery, db: Database) -> Dict[tuple, float]:
    """Exact answer probabilities of a hierarchical self-join-free query.

    Raises :class:`UnsafeQueryError` for queries without a safe plan.
    """
    check_safe(cq)
    base: List[Subgoal] = []
    for atom in cq.atoms:
        rows = [(vals, p) for _, vals, p in db[atom.relation]
                if p > 0.0 and all(not isinstance(t, Const) or t.value == v
                                   for t, v in zip(atom.terms, vals))]
        base.append((atom.terms, rows))

    answers = {answer for answer, _ in find_matches(cq, db)}
    result = {}
    for answer in answers:
        goals = base
        for term, value in zip(cq.head, answer):
            if isinstance(term, Var):
                goals = [_substitute(g, term, value) for g in goals]
        result[answer] = _probability(goals)
    return result
