import pytest

from probsql import (Database, SchemaError, Table, compile_query, compute_lineage, evaluate,
                     format_dnf)


@pytest.fixture
def db():
    return Database([
        Table("R", ["a"], [(1,), (2,)], [0.5, 0.7]),
        Table("S", ["a", "b"], [(1, "x"), (1, "y"), (2, "y")], [0.4, 0.6, 1.0]),
    ])


def test_compile_builds_conjunctive_query(db):
    cq = compile_query("SELECT DISTINCT s.b FROM R AS r, S AS s WHERE r.a = s.a", db)
    assert str(cq) == "Q(s.b) :- R(r.a), S(r.a, s.b)"
    assert cq.head_names == ("s.b",)


def test_lineage_and_probabilities(db):
    sql = "SELECT DISTINCT s.b FROM R AS r, S AS s WHERE r.a = s.a"
    cq = compile_query(sql, db)
    lineage = compute_lineage(cq, db)
    assert format_dnf(lineage[("x",)]) == "R#0 & S#0"
    assert format_dnf(lineage[("y",)]) == "R#0 & S#1 | R#1 & S#2"
    for method in ("safe", "lineage", "enumerate"):
        probs = evaluate(sql, db, method=method).probabilities
        assert probs[("x",)] == pytest.approx(0.2, abs=1e-15)
        assert probs[("y",)] == pytest.approx(1 - (1 - 0.3) * (1 - 0.7), abs=1e-15)


def test_constants_and_contradictions(db):
    r = evaluate("SELECT r.a FROM R AS r WHERE r.a = 2", db)
    assert r.probabilities == {(2,): pytest.approx(0.7)}
    r = evaluate("SELECT r.a FROM R AS r WHERE r.a = 1 AND r.a = 2", db)
    assert r.probabilities == {}
    r = evaluate("SELECT EXISTS (SELECT * FROM S WHERE b = 'y' AND 1 = 2)", db)
    assert r.probability == 0.0


def test_select_star_head(db):
    r = evaluate("SELECT * FROM S WHERE S.a = 1", db)
    assert r.columns == ("S.a", "S.b")
    assert set(r.probabilities) == {(1, "x"), (1, "y")}


def test_duplicate_rows_are_independent_events():
    db = Database([Table("R", ["a"], [(1,), (1,)], [0.5, 0.5])])
    assert evaluate("SELECT a FROM R", db).probabilities[(1,)] == pytest.approx(0.75)


@pytest.mark.parametrize("method", ["safe", "lineage", "enumerate"])
@pytest.mark.parametrize("values", [[(1,), (2,)], [(1,), (1,)]])
def test_tiny_positive_probabilities_are_preserved(method, values):
    db = Database([Table("R", ["a"], values, [1e-20, 2e-20])])
    result = evaluate("SELECT EXISTS (SELECT * FROM R)", db, method=method)
    assert result.probability == pytest.approx(3e-20, rel=1e-14, abs=0)


def test_csv_rejects_duplicate_probability_columns(tmp_path):
    path = tmp_path / "duplicate.csv"
    path.write_text("a,prob,prob\n1,0.5,0.7\n")
    with pytest.raises(SchemaError, match="duplicate column"):
        Table.from_csv(str(path), "R")


@pytest.mark.parametrize("sql, message", [
    ("SELECT a FROM Missing", "unknown table"),
    ("SELECT z FROM R", "unknown column"),
    ("SELECT a FROM R, S", "ambiguous"),
    ("SELECT r.a FROM R AS r, S AS r", "duplicate table alias"),
])
def test_schema_errors(db, sql, message):
    with pytest.raises(SchemaError, match=message):
        compile_query(sql, db)


def test_table_validation():
    with pytest.raises(SchemaError):
        Table("R", ["a"], [(1,)], [1.5])
    with pytest.raises(SchemaError):
        Table("R", ["a"], [(1, 2)], [0.5])


def test_csv_loading(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("a,prob,b\n1,0.25,x\n2,0.5,2.5\n")
    db = Database()
    table = db.load_csv(str(path), "S")
    assert table.columns == ("a", "b")
    assert table.rows == [(1, "x"), (2, 2.5)]
    assert table.probs == [0.25, 0.5]
    r = evaluate("SELECT EXISTS (SELECT * FROM S WHERE a = 2)", db)
    assert r.probability == pytest.approx(0.5)


def test_csv_errors(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(SchemaError, match="probability column"):
        Table.from_csv(str(path), "T")
    path.write_text("a,prob\n1,high\n")
    with pytest.raises(SchemaError, match="bad probability"):
        Table.from_csv(str(path), "T")


def test_cli_reference_check(capsys):
    from probsql.cli import main
    assert main(["--reference-check", "--trials", "20"]) == 0
    assert "PASS" in capsys.readouterr().out


def test_cli_query(tmp_path, capsys):
    from probsql.cli import main
    path = tmp_path / "r.csv"
    path.write_text("a,prob\n1,0.5\n")
    assert main(["--csv", "R=%s" % path, "--query", "SELECT EXISTS (SELECT * FROM R)"]) == 0
    assert "probability = 0.5" in capsys.readouterr().out
