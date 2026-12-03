"""Search over a carrier's route assignments and visit orders."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import math
import os
import random
from typing import Sequence
from concurrent.futures import ProcessPoolExecutor
from farco.kernels.coalition_runner import CoalitionScenario
from farco.kernels.route_bids import (
    AgentView,
    RouteBidRequest,
    SubmittedRouteBid,
    evaluate_route_bid_request,
)


class PersistentFlatRoutePool:
    """One non-nested route-level process pool for C3-AMRP candidate pricing."""

    def __init__(self, workers: int) -> None:
        if int(workers) <= 0:
            raise ValueError("workers must be positive")
        self.workers = int(workers)
        self.executor: ProcessPoolExecutor | None = None
        self.submitted = 0
        self.completed = 0
        self.fallback_count = 0
        self.backend = "persistent_process_pool"

    def __enter__(self) -> "PersistentFlatRoutePool":
        # Windows desktop sandboxes can deny the named-pipe handles required
        # while constructing a ProcessPoolExecutor.  Keep the same local
        # request semantics and make the already-supported serial path the
        # deterministic startup fallback instead of failing an entire run.
        try:
            self.executor = ProcessPoolExecutor(
                max_workers=self.workers, initializer=_initialize_worker
            )
        except (OSError, PermissionError, RuntimeError):
            self.executor = None
            self.backend = "serial_fallback"
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=False)
            self.executor = None

    def evaluate(self, requests: Sequence[RouteBidRequest]):
        if not requests:
            return tuple()
        self.submitted += len(requests)
        if self.executor is None:
            self.backend = "serial_fallback"
            self.fallback_count += len(requests)
            rows = tuple(evaluate_route_bid_request(request) for request in requests)
        else:
            try:
                futures = [
                    self.executor.submit(evaluate_route_bid_request, request)
                    for request in requests
                ]
                rows = tuple(future.result() for future in futures)
            except (OSError, PermissionError, RuntimeError):
                self.backend = "serial_fallback"
                self.fallback_count += len(requests)
                rows = tuple(evaluate_route_bid_request(request) for request in requests)
        self.completed += len(rows)
        return rows


def _initialize_worker() -> None:
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"


def _stable_seed(*parts: object) -> int:
    digest = sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _distance(left: tuple[float, float], right: tuple[float, float]) -> float:
    return float(math.hypot(float(left[0]) - float(right[0]), float(left[1]) - float(right[1])))


def _angular_chunks(
    view: AgentView,
    tokens: Sequence[str],
    *,
    route_count: int,
    shift_index: int,
) -> list[list[str]]:
    ordered = tuple(sorted(map(str, tokens)))
    if not ordered or route_count <= 0 or route_count > len(ordered):
        raise ValueError("invalid local multi-route partition")
    depot = tuple(map(float, view.depot_xy))
    angular = sorted(
        ordered,
        key=lambda token: (
            math.atan2(
                float(view.own_private_tasks[token].planning_xy[1]) - depot[1],
                float(view.own_private_tasks[token].planning_xy[0]) - depot[0],
            ),
            _distance(view.own_private_tasks[token].planning_xy, depot),
            token,
        ),
    )
    if shift_index:
        shift = max(1, int(round(len(angular) / float(route_count)))) % len(angular)
        angular = angular[shift:] + angular[:shift]
    quotient, remainder = divmod(len(angular), route_count)
    chunks: list[list[str]] = []
    start = 0
    for index in range(route_count):
        size = quotient + (1 if index < remainder else 0)
        chunks.append(list(angular[start : start + size]))
        start += size
    if any(not chunk for chunk in chunks):
        raise AssertionError("empty local route")
    return chunks


def _price_routes(
    view: AgentView,
    scenario: CoalitionScenario,
    routes: Sequence[Sequence[str]],
    *,
    lane: str,
    iteration: int,
    route_method: str,
    route_pool: PersistentFlatRoutePool | None = None,
) -> tuple[list[SubmittedRouteBid], int]:
    # Submit the independent route-order jobs as one flat batch.  The parent
    # keeps route membership, while workers receive only a carrier-local view.
    protocol_base = replace(
        scenario.protocol_config, local_bid_workers=1, local_route_order_method=str(route_method)
    )
    requests = []
    for index, route in enumerate(routes):
        token_tuple = tuple(sorted(map(str, route)))
        protocol = replace(
            protocol_base,
            local_alns_random_seed=_stable_seed(view.carrier, lane, index, iteration, token_tuple),
        )
        requests.append(
            RouteBidRequest(
                view=view,
                config=protocol,
                covered_tokens=token_tuple,
                column_index=700000 + 1000 * int(index) + int(iteration),
                rejection_is_error=True,
            )
        )
    evaluated = (
        route_pool.evaluate(tuple(requests))
        if route_pool is not None
        else tuple(evaluate_route_bid_request(request) for request in requests)
    )
    rows = []
    for index, result in enumerate(evaluated):
        if result.bid is None:
            raise AssertionError("multi-route local ALNS route was rejected")
        rows.append(replace(result.bid, bid_id=f"{lane}__r{index:02d}__{result.bid.bid_id}"))
    return rows, len(rows)


def _signature(routes: Sequence[Sequence[str]]) -> tuple[tuple[str, ...], ...]:
    return tuple(sorted(tuple(sorted(map(str, route))) for route in routes))


def _candidate_cost(
    view: AgentView,
    scenario: CoalitionScenario,
    routes: list[list[str]],
    current_bids: list[SubmittedRouteBid],
    changed: tuple[int, ...],
    *,
    lane: str,
    iteration: int,
    route_method: str,
    route_pool: PersistentFlatRoutePool | None = None,
) -> tuple[list[SubmittedRouteBid], int]:
    bids = list(current_bids)
    protocol_base = replace(
        scenario.protocol_config, local_bid_workers=1, local_route_order_method=str(route_method)
    )
    requests = []
    for index in changed:
        token_tuple = tuple(sorted(map(str, routes[index])))
        protocol = replace(
            protocol_base,
            local_alns_random_seed=_stable_seed(view.carrier, lane, index, iteration, token_tuple),
        )
        requests.append(
            RouteBidRequest(
                view=view,
                config=protocol,
                covered_tokens=token_tuple,
                column_index=700000 + 1000 * int(index) + int(iteration),
                rejection_is_error=True,
            )
        )
    evaluated = (
        route_pool.evaluate(tuple(requests))
        if route_pool is not None
        else tuple(evaluate_route_bid_request(request) for request in requests)
    )
    for index, result in zip(changed, evaluated):
        if result.bid is None:
            raise AssertionError("multi-route local ALNS route was rejected")
        bids[index] = replace(result.bid, bid_id=f"{lane}__r{index:02d}__{result.bid.bid_id}")
    jobs = len(evaluated)
    return bids, jobs


def _accept(delta: float, temperature: float, rng: random.Random) -> bool:
    if delta <= 1e-9:
        return True
    if temperature <= 1e-9:
        return False
    return rng.random() < math.exp(-float(delta) / float(temperature))
