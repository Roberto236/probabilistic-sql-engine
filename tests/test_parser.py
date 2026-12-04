import pytest

from probsql.errors import ParseError
from probsql.sql import ColumnRef, Equality, Literal, SelectStatement, TableRef, parse, tokenize

ROUND_TRIP = [
    "SELECT * FROM R",
    "SELECT r.a FROM R AS r",
    "SELECT DISTINCT r.a, s.b FROM R AS r, S AS s WHERE r.a = s.a",
    "SELECT a FROM R WHERE a = 3",
    "SELECT a FROM R WHERE a = -2.5",
    "SELECT a FROM R WHERE a = 'it''s'",
    "SELECT EXISTS (SELECT * FROM R AS r, S AS s WHERE r.a = s.a AND s.b = 'x')",
    "SELECT EXISTS (SELECT DISTINCT r.a FROM R AS r)",
    "SELECT r.a FROM R AS r, S AS s, T AS t WHERE r.a = s.a AND s.b = t.b AND 1 = 1",
]


@pytest.mark.parametrize("sql", ROUND_TRIP)
def test_round_trip_is_fixed_point(sql):
    stmt = parse(sql)
    assert stmt.to_sql() == sql
    assert parse(stmt.to_sql()) == stmt


def test_case_insensitive_keywords_implicit_alias_and_semicolon():
    stmt = parse("select distinct r.a from R r, S where r.a = S.a and S.b = 7;")
    assert stmt == SelectStatement(
        columns=(ColumnRef("a", "r"),),
        tables=(TableRef("R", "r"), TableRef("S")),
        conditions=(Equality(ColumnRef("a", "r"), ColumnRef("a", "S")),
                    Equality(ColumnRef("b", "S"), Literal(7))),
        distinct=True,
    )
    assert parse(stmt.to_sql()) == stmt


def test_exists_flag():
    stmt = parse("SELECT EXISTS (SELECT * FROM R)")
    assert stmt.exists and stmt.columns is None


def test_tokenizer_values():
    kinds = [(t.kind, t.value) for t in tokenize("SELECT x FROM R WHERE x = 1.5e2")]
    assert kinds[-2] == ("NUMBER", 150.0)
    assert kinds[0] == ("KEYWORD", "SELECT")
    assert kinds[-1][0] == "EOF"


@pytest.mark.parametrize("sql", [
    "",
    "SELECT",
    "SELECT a",
    "SELECT a FROM",
    "SELECT a FROM R WHERE",
    "SELECT a FROM R WHERE a < 3",
    "SELECT a FROM R WHERE a = 1 OR a = 2",
    "SELECT a FROM R extra junk",
    "SELECT EXISTS SELECT a FROM R",
    "SELECT a FROM R WHERE a = 'unterminated",
    "SELECT a FROM R; SELECT b FROM S",
])
def test_rejects_unsupported_sql(sql):
    with pytest.raises(ParseError):
        parse(sql)


def test_error_message_has_position():
    with pytest.raises(ParseError, match="position 9"):
        parse("SELECT a WHERE")
