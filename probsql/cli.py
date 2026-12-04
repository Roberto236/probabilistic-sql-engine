"""Command-line interface: ``python -m probsql``."""

import argparse
import sys
import time
from typing import Dict, List, Optional

from .engine import METHODS, evaluate
from .enumerate import enumeration_probabilities
from .errors import ProbSQLError
from .generator import generate_case
from .lineage import lineage_probabilities
from .query import compile_query
from .safe_plan import is_safe, safe_probabilities
from .table import Database


def _max_error(got: Dict[tuple, float], want: Dict[tuple, float]) -> float:
    if set(got) != set(want):
        return float("inf")
    return max((abs(got[k] - want[k]) for k in want), default=0.0)


def reference_check(trials: int, seed: int, max_uncertain: int, tol: float) -> bool:
    """Compare safe-plan and lineage probabilities with enumeration on random cases.

    Half of the trials use hierarchical queries (safe plan + lineage vs.
    enumeration); the other half use arbitrary queries (lineage vs. enumeration,
    and the safe planner must refuse exactly the non-hierarchical ones).
    Prints a summary and returns True if everything agreed within ``tol``.
    """
    start = time.perf_counter()
    stats = {"safe": [0, 0.0], "lineage": [0, 0.0]}
    answers = refused = failures = 0
    for t in range(trials):
        case_seed = seed + t
        spec, db = generate_case(case_seed, hierarchical=(t % 2 == 0),
                                 max_uncertain=max_uncertain)
        cq = compile_query(spec.sql, db)
        reference = enumeration_probabilities(cq, db)
        answers += len(reference)
        methods = {"lineage": lineage_probabilities}
        if is_safe(cq):
            methods["safe"] = safe_probabilities
        else:
            refused += 1
            if t % 2 == 0:
                failures += 1
                print("FAIL seed=%d: generated hierarchical query refused: %s"
                      % (case_seed, spec))
        for name, fn in methods.items():
            err = _max_error(fn(cq, db), reference)
            stats[name][0] += 1
            stats[name][1] = max(stats[name][1], err)
            if err > tol:
                failures += 1
                print("FAIL seed=%d method=%s error=%.3g query: %s"
                      % (case_seed, name, err, spec.sql))
    elapsed = time.perf_counter() - start
    print("reference check: %d random cases (<= %d uncertain rows each), %d answers, %.2fs"
          % (trials, max_uncertain, answers, elapsed))
    for name, (count, err) in stats.items():
        print("  %-8s vs enumeration: %4d queries, max |error| = %.3g" % (name, count, err))
    print("  safe planner refused %d non-hierarchical queries" % refused)
    print("  tolerance %.0e: %s" % (tol, "PASS" if failures == 0 else "FAIL (%d)" % failures))
    return failures == 0


def _run_query(sql: str, csv_specs: List[str], method: str) -> None:
    db = Database()
    for spec in csv_specs:
        name, sep, path = spec.partition("=")
        if not sep:
            raise ProbSQLError("--csv expects NAME=PATH, got %r" % spec)
        db.load_csv(path, name)
    result = evaluate(sql, db, method=method)
    print("-- %s  [method: %s]" % (result.query, result.method))
    if result.query.is_boolean:
        print("probability = %.12g" % result.probability)
        return
    print("\t".join(result.columns + ("probability",)))
    for answer, p in result.rows():
        print("\t".join([str(v) for v in answer] + ["%.12g" % p]))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m probsql",
        description="Exact query evaluation on tuple-independent probabilistic databases.")
    parser.add_argument("--reference-check", action="store_true",
                        help="compare safe plans and lineage with possible-world enumeration")
    parser.add_argument("--trials", type=int, default=200, help="random cases to check")
    parser.add_argument("--seed", type=int, default=0, help="first random seed")
    parser.add_argument("--max-uncertain", type=int, default=15,
                        help="uncertain rows per generated database")
    parser.add_argument("--tol", type=float, default=1e-12, help="absolute tolerance")
    parser.add_argument("--query", help="SQL query to evaluate")
    parser.add_argument("--csv", action="append", default=[], metavar="NAME=PATH",
                        help="load a table from CSV (needs a 'prob' column); repeatable")
    parser.add_argument("--method", choices=METHODS, default="auto")
    args = parser.parse_args(argv)

    if args.reference_check:
        return 0 if reference_check(args.trials, args.seed, args.max_uncertain, args.tol) else 1
    if args.query:
        try:
            _run_query(args.query, args.csv, args.method)
        except (ProbSQLError, OSError) as exc:
            print("error: %s" % exc, file=sys.stderr)
            return 2
        return 0
    parser.print_help()
    return 0
