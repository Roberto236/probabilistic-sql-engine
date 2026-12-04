import pytest

from probsql import (Database, Table, UnsafeQueryError, check_safe, compile_query, evaluate,
                     is_hierarchical, is_safe)
from probsql.enumerate import enumeration_probabilities


@pytest.fixture
def db():
    """R(a), S(a, b), T(b), U(a, b, c) with a few uncertain rows."""
    return Database([
        Table("R", ["a"], [(1,), (2,)], [0.5, 0.7]),
        Table("S", ["a", "b"], [(1, 1), (1, 2), (2, 2)], [0.4, 0.6, 0.9]),
        Table("T", ["b"], [(1,), (2,)], [0.3, 0.8]),
        Table("U", ["a", "b", "c"], [(1, 1, 1), (1, 2, 1), (2, 2, 2)], [0.2, 0.5, 0.6]),
    ])


SAFE = [
    # R(x)
    "SELECT EXISTS (SELECT * FROM R)",
    # R(x), S(x,y)
    "SELECT EXISTS (SELECT * FROM R, S WHERE R.a = S.a)",
    # R(x), T(y): disconnected
    "SELECT EXISTS (SELECT * FROM R, T)",
    # R(x), S(x,y), U(x,y,z)
    "SELECT EXISTS (SELECT * FROM R, S, U WHERE R.a = S.a AND S.a = U.a AND S.b = U.b)",
    # S(x,y), T(y)
    "SELECT EXISTS (SELECT * FROM S, T WHERE S.b = T.b)",
    # R(x), S(x,y), T(y) with y in the head: hierarchical once y is fixed
    "SELECT DISTINCT T.b FROM R, S, T WHERE R.a = S.a AND S.b = T.b",
    # R(x), S(x,y), T(y) with x in the head: only y is existential
    "SELECT DISTINCT R.a FROM R, S, T WHERE R.a = S.a AND S.b = T.b",
    # R(x), S(x,y), T(y) with x and y in the head
    "SELECT DISTINCT R.a, T.b FROM R, S, T WHERE R.a = S.a AND S.b = T.b",
    # R(x), S(x,2), T(2): the constant breaks the y-link
    "SELECT EXISTS (SELECT * FROM R, S, T WHERE R.a = S.a AND S.b = 2 AND T.b = 2)",
    # S(x, x): repeated variable
    "SELECT EXISTS (SELECT * FROM S WHERE S.a = S.b)",
    # projection without join
    "SELECT DISTINCT S.a FROM S",
]

UNSAFE = [
    # the canonical #P-hard query H0 = R(x), S(x,y), T(y)
    "SELECT EXISTS (SELECT * FROM R, S, T WHERE R.a = S.a AND S.b = T.b)",
    # H0 joined with an unrelated U(u, v, c) whose c is in the head
    "SELECT DISTINCT U.c FROM R, S, T, U WHERE R.a = S.a AND S.b = T.b",
    # R(x), U(x,y,z), T(z)
    "SELECT EXISTS (SELECT * FROM R, U, T WHERE R.a = U.a AND U.c = T.b)",
    # S(x,y), U(y,z,w), T(z)
    "SELECT EXISTS (SELECT * FROM S, U, T WHERE S.b = U.a AND U.b = T.b)",
]

SELF_JOIN = [
    "SELECT EXISTS (SELECT * FROM R AS r1, R AS r2)",
    "SELECT EXISTS (SELECT * FROM S AS s1, S AS s2 WHERE s1.b = s2.a)",
]


@pytest.mark.parametrize("sql", SAFE)
def test_safe_queries_get_a_safe_plan(db, sql):
    cq = compile_query(sql, db)
    assert is_hierarchical(cq) and is_safe(cq)
    result = evaluate(sql, db, method="auto")
    assert result.method == "safe"
    reference = enumeration_probabilities(cq, db)
    assert result.probabilities.keys() == reference.keys()
    for k, p in reference.items():
        assert result.probabilities[k] == pytest.approx(p, abs=1e-12)


@pytest.mark.parametrize("sql", UNSAFE)
def test_unsafe_queries_are_refused(db, sql):
    cq = compile_query(sql, db)
    assert not is_hierarchical(cq)
    with pytest.raises(UnsafeQueryError, match="not hierarchical"):
        check_safe(cq)
    with pytest.raises(UnsafeQueryError):
        evaluate(sql, db, method="safe")


@pytest.mark.parametrize("sql", SELF_JOIN)
def test_self_joins_are_refused(db, sql):
    with pytest.raises(UnsafeQueryError, match="self-join"):
        evaluate(sql, db, method="safe")


def test_auto_falls_back_to_enumeration_for_small_unsafe_inputs(db):
    sql = UNSAFE[0]
    result = evaluate(sql, db)
    assert result.method == "enumerate"
    lineage = evaluate(sql, db, method="lineage")
    assert result.probability == pytest.approx(lineage.probability, abs=1e-12)


def test_auto_refuses_unsafe_query_on_large_input():
    n = 30
    db = Database([
        Table("R", ["a"], [(i,) for i in range(n)], [0.5] * n),
        Table("S", ["a", "b"], [(i, i) for i in range(n)], [0.5] * n),
        Table("T", ["b"], [(i,) for i in range(n)], [0.5] * n),
    ])
    with pytest.raises(UnsafeQueryError, match="too large"):
        evaluate(UNSAFE[0], db)
    # The exact lineage method still works (the lineage here is read-once).
    expected = 1 - (1 - 0.125) ** n
    assert evaluate(UNSAFE[0], db, method="lineage").probability == pytest.approx(expected)


def test_h0_hand_computed(db):
    # Brute-force semantics checked against an independent hand derivation:
    # with R={1}, S={(1,1)}, T={1} only, P = 0.5 * 0.4 * 0.3.
    small = Database([Table("R", ["a"], [(1,)], [0.5]),
                      Table("S", ["a", "b"], [(1, 1)], [0.4]),
                      Table("T", ["b"], [(1,)], [0.3])])
    assert evaluate(UNSAFE[0], small).probability == pytest.approx(0.06, abs=1e-15)
