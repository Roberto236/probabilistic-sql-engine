"""Randomized agreement tests against possible-world enumeration."""

import random

import pytest

from probsql import (Database, Table, TooManyWorldsError, compile_query, dnf_probability,
                     enumerate_worlds, enumeration_probabilities, is_hierarchical, is_safe,
                     lineage_probabilities, safe_probabilities)
from probsql.generator import generate_case, random_database, random_hierarchical_query

TOL = 1e-12


def assert_close(got, want):
    assert got.keys() == want.keys()
    for k in want:
        assert abs(got[k] - want[k]) <= TOL, (k, got[k], want[k])


@pytest.mark.parametrize("seed", range(400))
def test_safe_plan_matches_enumeration(seed):
    spec, db = generate_case(seed, hierarchical=True, max_uncertain=15)
    assert len(db.uncertain_rows()) <= 15
    cq = compile_query(spec.sql, db)
    assert is_hierarchical(cq) and is_safe(cq), spec
    assert_close(safe_probabilities(cq, db), enumeration_probabilities(cq, db))


@pytest.mark.parametrize("seed", range(400))
def test_lineage_matches_enumeration_on_arbitrary_queries(seed):
    spec, db = generate_case(10_000 + seed, hierarchical=False, max_uncertain=15)
    cq = compile_query(spec.sql, db)
    assert_close(lineage_probabilities(cq, db), enumeration_probabilities(cq, db))


@pytest.mark.parametrize("seed", range(60))
def test_vectorized_enumeration_matches_literal_world_semantics(seed):
    spec, db = generate_case(20_000 + seed, hierarchical=bool(seed % 2), max_uncertain=8)
    cq = compile_query(spec.sql, db)
    assert_close(enumeration_probabilities(cq, db), enumerate_worlds(cq, db))


def test_safe_plan_with_many_answers_and_dense_data():
    rng = random.Random(7)
    checked = 0
    for _ in range(100):
        spec = random_hierarchical_query(rng, p_head=0.6)
        db = random_database(rng, spec.relations, rows_per_table=12, domain_size=2)
        cq = compile_query(spec.sql, db)
        assert_close(safe_probabilities(cq, db), enumeration_probabilities(cq, db))
        checked += len(cq.head) > 0
    assert checked > 30


def test_generator_is_deterministic():
    a, b = generate_case(123), generate_case(123)
    assert a[0] == b[0]
    assert [t.rows for t in a[1].tables.values()] == [t.rows for t in b[1].tables.values()]
    assert [t.probs for t in a[1].tables.values()] == [t.probs for t in b[1].tables.values()]


def test_enumeration_refuses_large_inputs():
    db = Database([Table("R", ["a"], [(i,) for i in range(21)], [0.5] * 21)])
    cq = compile_query("SELECT EXISTS (SELECT * FROM R)", db)
    with pytest.raises(TooManyWorldsError):
        enumeration_probabilities(cq, db)
    assert enumeration_probabilities(cq, db, max_rows=21)[()] == pytest.approx(1 - 0.5 ** 21)


def test_dnf_probability_basic_cases():
    p = {"a": 0.5, "b": 0.25, "c": 0.1}.__getitem__
    f = frozenset
    assert dnf_probability(f(), p) == 0.0
    assert dnf_probability(f([f()]), p) == 1.0
    assert dnf_probability(f([f("ab")]), p) == pytest.approx(0.125)
    assert dnf_probability(f([f("a"), f("b")]), p) == pytest.approx(1 - 0.5 * 0.75)
    # a&b | a&c | b&c (not read-once): direct inclusion-exclusion
    pa, pb, pc = 0.5, 0.25, 0.1
    expected = pa * pb + pa * pc + pb * pc - 2 * pa * pb * pc
    assert dnf_probability(f([f("ab"), f("ac"), f("bc")]), p) == pytest.approx(expected)
