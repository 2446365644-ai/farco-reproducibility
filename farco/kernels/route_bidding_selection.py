"""Solve the summary-based cover model and its linear relaxation."""

from __future__ import annotations

import math
from time import perf_counter
import tracemalloc
from collections.abc import Mapping
from dataclasses import dataclass
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_array
from farco.kernels.route_bidding_protocol import CarrierResourceLimit, NCarrierCentralRouteBid


@dataclass(frozen=True)
class CentralSelectionResult:
    selected_bid_ids: tuple[str, ...]
    objective_value: float
    solver_status: str
    optimal: bool
    timeout: bool
    mip_dual_bound: float | None
    mip_gap: float | None
    mip_node_count: int | None
    failure_reason: str
    checkpoint_status: str
    selection_mode: str = "min_cost"
    cost_optimum_value: float | None = None
    cost_cap_value: float | None = None
    active_carrier_count: int | None = None
    max_executor_task_count: int | None = None
    central_bid_count: int = 0
    milp_solve_runtime_sec: float = 0.0
    peak_python_memory_bytes: int = 0


@dataclass(frozen=True)
class LpPriceResult:
    """Coordinate-free prices from the continuous exact-cover master."""

    objective_value: float
    task_price_by_token: Mapping[str, float]
    resource_price_by_carrier: Mapping[str, float]
    optimal: bool
    solver_status: str
    central_bid_count: int
    central_has_coordinates: bool = False


def solve_n_carrier_bid_cover_lp_prices(
    central_bids: tuple[NCarrierCentralRouteBid, ...],
    *,
    all_task_tokens: tuple[str, ...],
    carrier_resource_limits: Mapping[str, CarrierResourceLimit],
) -> LpPriceResult:
    """Solve the LP relaxation and return token/resource dual prices only."""

    required = tuple(sorted(map(str, all_task_tokens)))
    required_set = frozenset(required)
    carriers = tuple(sorted(map(str, carrier_resource_limits)))
    bids = _valid_bids(central_bids, required_set)
    if not bids:
        raise ValueError("no valid central route bids")
    token_row = {token: index for index, token in enumerate(required)}
    carrier_row = {carrier: index for index, carrier in enumerate(carriers)}
    equality = np.zeros((len(required), len(bids)), dtype=float)
    resources = np.zeros((len(carriers), len(bids)), dtype=float)
    for column, bid in enumerate(bids):
        if bid.executor not in carrier_row:
            raise ValueError(f"missing resource limit for executor: {bid.executor}")
        for token in bid.covered_tokens:
            equality[token_row[token], column] = 1.0
        resources[carrier_row[bid.executor], column] = float(bid.courier_units)
    result = linprog(
        c=np.asarray([float(bid.quoted_cost_m) for bid in bids], dtype=float),
        A_ub=resources,
        b_ub=np.asarray(
            [float(carrier_resource_limits[carrier].max_couriers) for carrier in carriers],
            dtype=float,
        ),
        A_eq=equality,
        b_eq=np.ones(len(required), dtype=float),
        bounds=(0.0, None),
        method="highs",
    )
    if not bool(result.success):
        raise ValueError(f"LP price master failed: {result.message}")
    task_marginals = np.asarray(result.eqlin.marginals, dtype=float)
    resource_marginals = np.asarray(result.ineqlin.marginals, dtype=float)
    return LpPriceResult(
        objective_value=float(result.fun),
        task_price_by_token={
            token: float(task_marginals[index]) for token, index in token_row.items()
        },
        resource_price_by_carrier={
            carrier: float(resource_marginals[index]) for carrier, index in carrier_row.items()
        },
        optimal=True,
        solver_status=str(result.message),
        central_bid_count=len(bids),
        central_has_coordinates=False,
    )


def reduced_cost_from_lp_prices(
    bid: NCarrierCentralRouteBid,
    prices: LpPriceResult,
) -> float:
    """Return column reduced cost under SciPy/HiGHS marginal conventions."""

    missing = sorted(set(map(str, bid.covered_tokens)) - set(prices.task_price_by_token))
    if missing:
        raise ValueError(f"missing task prices for tokens: {missing}")
    if str(bid.executor) not in prices.resource_price_by_carrier:
        raise ValueError(f"missing resource price for executor: {bid.executor}")
    return float(
        float(bid.quoted_cost_m)
        - sum(float(prices.task_price_by_token[token]) for token in bid.covered_tokens)
        - float(prices.resource_price_by_carrier[str(bid.executor)]) * int(bid.courier_units)
    )


def _valid_bids(
    central_bids: tuple[NCarrierCentralRouteBid, ...],
    required: frozenset[str],
) -> tuple[NCarrierCentralRouteBid, ...]:
    return tuple(
        sorted(
            (
                bid
                for bid in central_bids
                if bid.route_feasible
                and bid.continuous_route_feasible
                and bid.covered_tokens
                and frozenset(bid.covered_tokens) <= required
            ),
            key=lambda bid: (bid.quoted_cost_m, len(bid.covered_tokens), bid.bid_id),
        )
    )


def _selection_workload(
    selected_bid_ids: tuple[str, ...],
    central_bids: tuple[NCarrierCentralRouteBid, ...],
    carriers: tuple[str, ...],
) -> tuple[int, int]:
    by_id = {bid.bid_id: bid for bid in central_bids}
    tasks = {carrier: 0 for carrier in carriers}
    for bid_id in selected_bid_ids:
        bid = by_id[bid_id]
        tasks[bid.executor] += len(bid.covered_tokens)
    return (
        sum(value > 0 for value in tasks.values()),
        max(tasks.values(), default=0),
    )


def validate_selected_bid_ids(
    selected_bid_ids: tuple[str, ...],
    central_bids: tuple[NCarrierCentralRouteBid, ...],
    all_task_tokens: tuple[str, ...],
    carrier_resource_limits: Mapping[str, CarrierResourceLimit],
) -> bool:
    by_id = {bid.bid_id: bid for bid in central_bids}
    if len(selected_bid_ids) != len(set(selected_bid_ids)):
        return False
    try:
        selected = tuple(by_id[bid_id] for bid_id in selected_bid_ids)
    except KeyError:
        return False
    counts = {token: 0 for token in all_task_tokens}
    resources = {carrier: 0 for carrier in carrier_resource_limits}
    for bid in selected:
        if not bid.route_feasible or not bid.continuous_route_feasible:
            return False
        if bid.executor not in resources:
            return False
        resources[bid.executor] += int(bid.courier_units)
        for token in bid.covered_tokens:
            if token not in counts:
                return False
            counts[token] += 1
    return all(value == 1 for value in counts.values()) and all(
        resources[carrier] <= int(limit.max_couriers)
        for carrier, limit in carrier_resource_limits.items()
    )


def solve_n_carrier_bid_cover_dfs(
    central_bids: tuple[NCarrierCentralRouteBid, ...],
    *,
    all_task_tokens: tuple[str, ...],
    carrier_resource_limits: Mapping[str, CarrierResourceLimit],
) -> CentralSelectionResult:
    required = frozenset(all_task_tokens)
    carriers = tuple(sorted(carrier_resource_limits))
    valid_bids = _valid_bids(central_bids, required)
    covered = tuple(frozenset(bid.covered_tokens) for bid in valid_bids)
    by_token: dict[str, list[int]] = {token: [] for token in required}
    for index, tokens in enumerate(covered):
        for token in tokens:
            by_token[token].append(index)
    missing = tuple(sorted(token for token, indices in by_token.items() if not indices))
    if missing:
        raise ValueError(f"no feasible bid covers tokens: {missing}")

    best_cost = math.inf
    best_ids: tuple[str, ...] | None = None
    best_seen: dict[tuple[frozenset[str], tuple[int, ...]], float] = {}

    def search(
        remaining: frozenset[str],
        selected_ids: tuple[str, ...],
        current_cost: float,
        counts: dict[str, int],
    ) -> None:
        nonlocal best_cost, best_ids
        if current_cost > best_cost + 1e-9:
            return
        state = (remaining, tuple(counts[carrier] for carrier in carriers))
        previous = best_seen.get(state)
        if previous is not None and current_cost > previous + 1e-9:
            return
        best_seen[state] = current_cost
        if not remaining:
            candidate_ids = tuple(sorted(selected_ids))
            if current_cost + 1e-9 < best_cost or (
                abs(current_cost - best_cost) <= 1e-9
                and (best_ids is None or candidate_ids < best_ids)
            ):
                best_cost = current_cost
                best_ids = candidate_ids
            return
        token = min(
            remaining,
            key=lambda item: (
                len([index for index in by_token[item] if covered[index] <= remaining]),
                item,
            ),
        )
        for index in by_token[token]:
            if not covered[index] <= remaining:
                continue
            bid = valid_bids[index]
            if bid.executor not in carrier_resource_limits:
                continue
            next_counts = dict(counts)
            next_counts[bid.executor] += int(bid.courier_units)
            if next_counts[bid.executor] > int(carrier_resource_limits[bid.executor].max_couriers):
                continue
            search(
                remaining - covered[index],
                selected_ids + (bid.bid_id,),
                current_cost + float(bid.quoted_cost_m),
                next_counts,
            )

    search(required, tuple(), 0.0, {carrier: 0 for carrier in carriers})
    if best_ids is None:
        raise ValueError("no exact-cover route-bid solution found")
    active_count, max_task_count = _selection_workload(best_ids, central_bids, carriers)
    return CentralSelectionResult(
        selected_bid_ids=best_ids,
        objective_value=float(best_cost),
        solver_status="optimal",
        optimal=True,
        timeout=False,
        mip_dual_bound=float(best_cost),
        mip_gap=0.0,
        mip_node_count=None,
        failure_reason="",
        checkpoint_status="dfs_optimal",
        cost_optimum_value=float(best_cost),
        cost_cap_value=float(best_cost),
        active_carrier_count=active_count,
        max_executor_task_count=max_task_count,
        central_bid_count=len(valid_bids),
    )


def solve_n_carrier_bid_cover_milp(
    central_bids: tuple[NCarrierCentralRouteBid, ...],
    *,
    all_task_tokens: tuple[str, ...],
    carrier_resource_limits: Mapping[str, CarrierResourceLimit],
    own_only_fallback_bid_ids: tuple[str, ...],
    time_limit_sec: float,
) -> CentralSelectionResult:
    required = tuple(sorted(all_task_tokens))
    required_set = frozenset(required)
    carriers = tuple(sorted(carrier_resource_limits))
    bids = _valid_bids(central_bids, required_set)
    if not bids:
        raise ValueError("no valid central route bids")
    for token in required:
        if not any(token in bid.covered_tokens for bid in bids):
            raise ValueError(f"no feasible bid covers token: {token}")

    row_count = len(required) + len(carriers)
    token_row = {token: index for index, token in enumerate(required)}
    carrier_row = {carrier: len(required) + index for index, carrier in enumerate(carriers)}
    # Build the sparse incidence matrix in the column order used by HiGHS.
    row_indices: list[int] = []
    column_indices: list[int] = []
    values: list[float] = []
    for column, bid in enumerate(bids):
        if bid.executor not in carrier_row:
            raise ValueError(f"missing resource limit for executor: {bid.executor}")
        for token in bid.covered_tokens:
            row_indices.append(int(token_row[token]))
            column_indices.append(int(column))
            values.append(1.0)
        row_indices.append(int(carrier_row[bid.executor]))
        column_indices.append(int(column))
        values.append(float(bid.courier_units))
    matrix = csc_array(
        (np.asarray(values, dtype=float), (row_indices, column_indices)),
        shape=(row_count, len(bids)),
    )
    lower = np.concatenate([np.ones(len(required), dtype=float), np.full(len(carriers), -np.inf)])
    upper = np.concatenate(
        [
            np.ones(len(required), dtype=float),
            np.asarray(
                [carrier_resource_limits[carrier].max_couriers for carrier in carriers],
                dtype=float,
            ),
        ]
    )
    started_trace = not tracemalloc.is_tracing()
    if started_trace:
        tracemalloc.start()
    tracemalloc.reset_peak()
    solve_started = perf_counter()
    try:
        result = milp(
            c=np.asarray([bid.quoted_cost_m for bid in bids], dtype=float),
            integrality=np.ones(len(bids), dtype=int),
            bounds=Bounds(np.zeros(len(bids)), np.ones(len(bids))),
            constraints=LinearConstraint(matrix, lower, upper),
            options={"presolve": True, "time_limit": float(time_limit_sec)},
        )
        solve_runtime = perf_counter() - solve_started
        _, peak_memory = tracemalloc.get_traced_memory()
    finally:
        if started_trace:
            tracemalloc.stop()

    selected_ids: tuple[str, ...] = tuple()
    if getattr(result, "x", None) is not None:
        selected_ids = tuple(
            sorted(bids[index].bid_id for index, value in enumerate(result.x) if value >= 0.5)
        )
    timeout = int(result.status) == 1
    if not validate_selected_bid_ids(
        selected_ids,
        central_bids,
        required,
        carrier_resource_limits,
    ):
        selected_ids = tuple(sorted(own_only_fallback_bid_ids))
        if not validate_selected_bid_ids(
            selected_ids,
            central_bids,
            required,
            carrier_resource_limits,
        ):
            raise ValueError("MILP returned no valid incumbent and own-only fallback is invalid")
        checkpoint_status = "own_only_timeout_fallback" if timeout else "own_only_solver_fallback"
    else:
        checkpoint_status = "milp_incumbent" if timeout else "milp_optimal"

    by_id = {bid.bid_id: bid for bid in central_bids}
    objective = float(sum(by_id[bid_id].quoted_cost_m for bid_id in selected_ids))
    active_count, max_task_count = _selection_workload(selected_ids, central_bids, carriers)
    return CentralSelectionResult(
        selected_bid_ids=selected_ids,
        objective_value=objective,
        solver_status=str(result.message),
        optimal=int(result.status) == 0,
        timeout=timeout,
        mip_dual_bound=(
            None
            if getattr(result, "mip_dual_bound", None) is None
            else float(result.mip_dual_bound)
        ),
        mip_gap=(None if getattr(result, "mip_gap", None) is None else float(result.mip_gap)),
        mip_node_count=(
            None if getattr(result, "mip_node_count", None) is None else int(result.mip_node_count)
        ),
        failure_reason="" if int(result.status) in (0, 1) else str(result.message),
        checkpoint_status=checkpoint_status,
        cost_optimum_value=objective,
        cost_cap_value=objective,
        active_carrier_count=active_count,
        max_executor_task_count=max_task_count,
        central_bid_count=len(bids),
        milp_solve_runtime_sec=float(solve_runtime),
        peak_python_memory_bytes=int(peak_memory),
    )
