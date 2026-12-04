# probabilistic-sql-engine

An offline Python query engine for **tuple-independent probabilistic databases**:
every row of every table exists independently with its own probability, and a
query returns each answer tuple together with the exact probability that it is
an answer.

Status: early foundation (v0.1.0). Exact evaluation works today with three
methods: safe plans for hierarchical queries, lineage + Shannon expansion,
and possible-world enumeration for small inputs. The scalable methods for
unsafe queries (OBDDs, Monte Carlo) are not built yet; see the
[Roadmap](#roadmap).

## What is implemented

- **SQL subset** (`probsql/sql.py`): tokenizer and recursive-descent parser for
  `SELECT [DISTINCT] cols | * FROM t1 [AS a], t2 ... [WHERE c1 AND c2 ...]`,
  where each condition is `col = col` or `col = constant` (numbers or
  `'strings'`), and Boolean queries `SELECT EXISTS (SELECT ...)`. The AST
  prints back to canonical SQL.
- **Conjunctive queries** (`probsql/query.py`): SQL is compiled against the
  schema into a conjunctive query such as `Q(S.b) :- R(R.a), S(R.a, S.b)`.
  Answers use set semantics, so `DISTINCT` is always implied.
- **Tables** (`probsql/table.py`): built in Python or loaded from CSV with a
  `prob` column. Numeric-looking CSV cells become int/float.
- **Lineage** (`probsql/lineage.py`): each answer gets a minimized monotone DNF
  over row variables `(table, row_index)`. Its exact probability is computed by
  splitting into independent parts, factoring out shared variables, and
  otherwise using Shannon expansion. This is exact but exponential in the worst case.
- **Possible-world enumeration** (`probsql/enumerate.py`): the reference
  semantics. It refuses inputs with more than 20 relevant uncertain rows by default.
- **Safe plans** (`probsql/safe_plan.py`): the Dalvi-Suciu hierarchy test for
  self-join-free conjunctive queries and an evaluator built from independent
  join (product) and independent project (`1 - prod(1 - p)`). Non-hierarchical
  queries (for example `R(x), S(x,y), T(y)`) and self-joins are refused with
  `UnsafeQueryError`.
- **Synthetic data** (`probsql/generator.py`): seeded random hierarchical or
  arbitrary queries and small random databases.

## Install

Requires Python 3.9+ and numpy (pytest for the tests). Everything runs offline.

```bash
pip install -e .            # or: pip install -r requirements.txt
```

## Usage

```python
from probsql import Database, Table, evaluate

db = Database([
    Table("R", ["a"], [(1,), (2,)], probs=[0.5, 0.7]),
    Table("S", ["a", "b"], [(1, 1), (1, 2), (2, 2)], probs=[0.4, 0.6, 0.9]),
])
result = evaluate("SELECT DISTINCT S.b FROM R, S WHERE R.a = S.a", db)
print(result.method)        # 'safe'
for answer, p in result.rows():
    print(answer, p)        # (2,) 0.741, then (1,) ~0.2
```

`evaluate(..., method=...)` accepts `"safe"`, `"lineage"`, `"enumerate"` or
`"auto"`. The default, `"auto"`, uses a safe plan when one exists. Otherwise it
enumerates possible worlds if there are at most 20 relevant uncertain rows, and
raises `UnsafeQueryError` if there are more. `compute_lineage` and
`format_dnf` expose the lineage formulas.

Command line (CSV files need a `prob` column; samples are in `examples/`):

```bash
python -m probsql --csv R=examples/R.csv --csv S=examples/S.csv --csv T=examples/T.csv \
    --query "SELECT EXISTS (SELECT * FROM R, S, T WHERE R.a = S.a AND S.b = T.b)"
```

## Correctness check

```bash
python -m pytest                     # full test suite
python -m probsql --reference-check  # 200 random cases; --trials/--seed/--max-uncertain
```

The reference check generates random databases with at most 15 uncertain rows.
On hierarchical queries it checks that safe-plan and lineage probabilities
match possible-world enumeration to within 1e-12. On arbitrary queries it
checks the lineage method the same way and confirms that the planner refuses
exactly the non-hierarchical ones. The tests also check the vectorized
enumerator against literal world-by-world evaluation, classify a list of known
safe and unsafe queries, and check that parsed queries print back to the same SQL.

## Limitations

- Safe-plan evaluation runs the recursion separately for each answer, using
  plain Python loops. It is exact but not optimized for large tables.
- Only equality conjunctions. There are no inequalities, `OR`, negation,
  aggregates or nested subqueries other than the outer `EXISTS`.
- `1` and `'1'` are different constants. CSV cells that look numeric become numbers.

## Roadmap

Not implemented yet:

1. **OBDD compilation of lineage** with variable-ordering heuristics, reporting
   compile time and diagram size, for exact evaluation of unsafe queries.
2. **Karp-Luby Monte Carlo estimator** for DNF lineage, used as a fallback
   when the OBDD grows too large, with (epsilon, delta) guarantees.
3. **100,000-row synthetic benchmark** on unsafe queries, comparing OBDD
   compilation with Karp-Luby by the time each needs to reach 1% relative error.
4. **Self-joins**: safe plans currently refuse any query that uses the same
   relation twice. Lineage and enumeration already handle self-joins correctly.
