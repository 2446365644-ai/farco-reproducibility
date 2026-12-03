"""Sparse LP certificate used for the published large-menu recovery."""

from collections import defaultdict
from decimal import Decimal, localcontext
from time import perf_counter
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def sparse_rows(rows, column_count):
    row_ids, column_ids, values = [], [], []
    for i, matches in enumerate(rows):
        for j, value in matches:
            row_ids.append(i)
            column_ids.append(j)
            values.append(value)
    return coo_matrix((values, (row_ids, column_ids)), shape=(len(rows), column_count)).tocsc()


def dual_bound(columns, required, limits, selected_ids):
    """Produce a lower bound via a Decimal-feasible dual of the relaxation."""
    incidence = {token: [] for token in required}
    resources = tuple(sorted(limits))
    cols_for_resource = defaultdict(list)
    for j, col in enumerate(columns):
        assert col["tokens"] and len(col["tokens"]) == len(set(col["tokens"]))
        assert set(col["resources"]) <= set(resources)
        for token in col["tokens"]:
            incidence[token].append(j)
        for c, units in col["resources"].items():
            assert isinstance(units, int) and units >= 0
            if units:
                cols_for_resource[c].append((j, units))

    # Identical token equalities have the same effect in the LP. Keep one
    # per incidence pattern, with deterministic ordering for proof replay.
    patterns = sorted({tuple(row) for row in incidence.values()})
    assert patterns and patterns[0]
    token_matrix = sparse_rows([[(j, 1) for j in row] for row in patterns], len(columns))
    resource_matrix = sparse_rows([cols_for_resource[c] for c in resources], len(columns))
    started = perf_counter()
    lp = linprog(
        [c["cost"] for c in columns],
        A_eq=token_matrix,
        b_eq=np.ones(len(patterns)),
        A_ub=resource_matrix,
        b_ub=[limits[c] for c in resources],
        bounds=(0, None),
        method="highs",
    )
    if not lp.success:
        raise ValueError(lp.message)

    rows_for_column = [[] for _ in columns]
    for i, row in enumerate(patterns):
        for j in row:
            rows_for_column[j].append(i)
    with localcontext() as context:
        context.prec = 60
        token_duals = [Decimal(str(y)) for y in lp.eqlin.marginals.tolist()]
        resource_duals = {
            c: min(Decimal(0), Decimal(str(y)))
            for c, y in zip(resources, lp.ineqlin.marginals.tolist(), strict=True)
        }
        costs = [Decimal(str(col["cost"])) for col in columns]

        def lhs(j):
            return sum(token_duals[i] for i in rows_for_column[j]) + sum(
                resource_duals[c] * n for c, n in columns[j]["resources"].items()
            )

        corrections = []
        for j, cost in enumerate(costs):
            violation = lhs(j) - cost
            if violation > 0:
                token_duals[rows_for_column[j][0]] -= violation
                corrections.append(violation)
        assert all(y <= 0 for y in resource_duals.values())
        assert all(lhs(j) <= cost for j, cost in enumerate(costs))
        lower = sum(token_duals) + sum(resource_duals[c] * limits[c] for c in resources)
        by_id = {col["id"]: j for j, col in enumerate(columns)}
        assert len(by_id) == len(columns) and len(set(selected_ids)) == len(selected_ids)
        upper = sum(costs[by_id[k]] for k in selected_ids)
        gap = upper - lower
        if not 0 <= gap <= Decimal("0.000001"):
            raise ValueError(f"Decimal LP lower bound leaves a gap of {gap}")
        return dict(
            method="sparse_LP_with_decimal_dual_feasibility",
            upper=str(upper),
            lower=str(lower),
            gap=str(gap),
            tolerance="0.000001",
            decimal_precision=context.prec,
            token_coverage_rows=len(patterns),
            columns=len(columns),
            token_dual_row_order="each distinct incident column index tuple in lexicographic order",
            token_duals=[str(y) for y in token_duals],
            resource_duals={c: str(y) for c, y in resource_duals.items()},
            corrected_columns=len(corrections),
            correction_total=str(sum(corrections)),
            solver="scipy.optimize.linprog(method=highs)",
            elapsed_sec=perf_counter() - started,
        )
