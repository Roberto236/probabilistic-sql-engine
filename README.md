# probabilistic-sql-engine

This is a small query engine for databases where each row has a probability
of existing. Rows are independent events. A query returns each answer tuple
with the probability that it appears in the result.

The current version (0.1.0) calculates exact probabilities using safe plans,
lineage with Shannon expansion, or possible-world enumeration on small
inputs. These are exact algorithms subject to floating-point rounding.
Decision diagrams and Monte Carlo are planned for larger unsafe queries.

## Getting started

You'll need Python 3.9+ and numpy. From this directory, install the package
and pytest with:

```bash
python -m pip install -e '.[test]'
```

`requirements.txt` lists the same dependencies. After installation,
everything runs offline on a CPU.

```python
from probsql import Database, Table, evaluate

db = Database([
    Table("R", ["a"], [(1,), (2,)], probs=[0.5, 0.7]),
    Table("S", ["a", "b"], [(1, 1), (1, 2), (2, 2)], probs=[0.4, 0.6, 0.9]),
])
result = evaluate("SELECT DISTINCT S.b FROM R, S WHERE R.a = S.a", db)
print(result.method)  # safe
for answer, p in result.rows():
    print(answer, p)  # (2,) 0.741, then (1,) about 0.2
```

The engine uses set semantics: `DISTINCT` is implied even when omitted. A
Boolean query uses `SELECT EXISTS (SELECT ...)`; its result is available as
`result.probability`.

## Choosing an evaluator

`evaluate(..., method=...)` accepts:

| Method | What it does |
|---|---|
| `safe` | Uses independent joins and projections for hierarchical queries without self-joins; raises `UnsafeQueryError` otherwise. |
| `lineage` | Builds a monotone DNF for each answer and evaluates it exactly by decomposition and Shannon expansion. Worst-case time is exponential. |
| `enumerate` | Sums over possible worlds, with a default limit of 20 relevant uncertain rows. |
| `auto` | Tries a safe plan, then enumeration within that limit; raises `UnsafeQueryError` if neither is available. |

`auto` does not try lineage after the enumeration limit is reached. Choose
`method="lineage"` explicitly if you want that potentially expensive calculation.
`compute_lineage` and `format_dnf` expose the formulas behind the answers.

Self-joins work with lineage and enumeration. The safe planner currently
refuses every self-join; that is a limitation of this planner rather than a
claim that every such query is hard.

## SQL and CSV input

The parser supports `SELECT [DISTINCT] columns` or `SELECT *`, comma-separated
`FROM` items with optional aliases, and `WHERE` equalities joined by `AND`.
Equality operands can be columns, numbers or quoted strings. The outer
`SELECT EXISTS (...)` form is also supported. There are no aggregates,
inequalities, `OR`, negation or other nested subqueries.

CSV files need a `prob` column, with one probability in [0, 1] per row.
Other cells that look numeric become numbers, so `1` and `'1'` are distinct
query constants. Duplicate-valued rows remain independent row events.

```bash
python -m probsql --csv R=examples/R.csv --csv S=examples/S.csv --csv T=examples/T.csv \
    --query "SELECT EXISTS (SELECT * FROM R, S, T WHERE R.a = S.a AND S.b = T.b)"
```

The main modules are `sql` (parsing), `query` (schema resolution and joins),
`table` (data and CSV), `lineage`, `safe_plan` and `enumerate` (evaluation),
and `generator` (seeded synthetic cases).

## Checking the results

```bash
python -m pytest
python -m probsql --reference-check
```

The reference command runs 200 seeded cases with at most 15 uncertain rows.
It compares lineage and, where available, safe-plan probabilities with
vectorized possible-world enumeration to an absolute tolerance of 1e-12.
Use `--trials`, `--seed` and `--max-uncertain` to change the cases.

The tests separately compare vectorized enumeration with literal evaluation
in each possible world, classify known safe and unsafe queries, check parser
round trips, and cover self-joins and tiny positive probabilities. The
command's random cases complement those tests; they do not prove correctness
for every query shape.

Safe evaluation currently finds candidate answers with a plain Python join,
then evaluates the recursion for each answer. Large joins can be expensive
even when a safe plan exists. The enumeration row limit bounds the number of
worlds; it does not bound the work needed to construct derivations first.

## Work still to do

The next exact evaluator will compile lineage into ordered binary decision
diagrams (OBDDs), with variable-ordering heuristics and measurements of time
and diagram size. Karp-Luby Monte Carlo will provide an approximate fallback
when compilation exceeds a resource budget, with stated relative-error and
failure-probability targets for positive answers.

The planned 100,000-row benchmark will compare those methods on unsafe
queries and report lineage size as well as input size. Safe-plan support for
some self-joins is another possible extension. None of these additions is
implemented yet.
