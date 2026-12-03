"""Generate routes from multiple starts and retain feasible route portfolios."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
import math
import random
from typing import Callable, Mapping, Sequence
from farco.kernels.coalition_runner import CoalitionScenario
from farco.kernels.local_multiroute_alns import (
    PersistentFlatRoutePool,
    _accept,
    _angular_chunks,
    _candidate_cost,
    _price_routes,
    _signature,
    _stable_seed,
)
from farco.kernels.local_route_archive import ArchiveCandidate, CarrierLocalRouteArchive
from farco.kernels.route_bids import (
    AgentView,
    ProgressiveBiddingConfig,
    RouteBidRequest,
    SubmittedRouteBid,
    evaluate_route_bid_request_with_local_tasks,
    _view_proxy_tasks,
)

OPERATORS = (
    "relocate",
    "swap",
    "sequence_relocate",
    "cross_exchange",
    "two_opt_star",
    "ejection_chain",
)


@dataclass(frozen=True)
class QualityMultiRouteAlnsConfig:
    iterations: int = 24
    capacity: int = 60
    initial_temperature_m: float = 600.0
    cooling_rate: float = 0.94
    max_elites: int = 3
    route_method: str = "alns_over_5"
    diversity_weight: float = 0.08

    def __post_init__(self) -> None:
        if int(self.iterations) <= 0 or int(self.capacity) <= 0 or int(self.max_elites) <= 0:
            raise ValueError("quality multi-route ALNS budgets must be positive")
        if not 0.0 < float(self.cooling_rate) <= 1.0:
            raise ValueError("cooling rate must be in (0, 1]")
        if float(self.diversity_weight) < 0.0:
            raise ValueError("diversity weight cannot be negative")


@dataclass(frozen=True)
class QualityMultiRouteBundle:
    bids: tuple[SubmittedRouteBid, ...]
    planning_cost_m: float
    route_token_signature: tuple[tuple[str, ...], ...]
    local_alns_job_count: int
    start_mode: str
    operator_use_count: Mapping[str, int]
    operator_improvement_count: Mapping[str, int]


@dataclass(frozen=True)
class QualityStartModeChainRequest:
    """One independent deterministic start-mode chain for Q2-Engineering."""

    view: AgentView
    protocol_config: ProgressiveBiddingConfig
    tokens: tuple[str, ...]
    route_count: int
    lane: str
    config: QualityMultiRouteAlnsConfig
    start_mode: str


@dataclass(frozen=True)
class QualityStartModeChainResult:
    bundle: QualityMultiRouteBundle
    archive_snapshot: tuple[ArchiveCandidate, ...]
    archive_raw_count: int
    archive_invalid_count: int
    archive_deduped_count: int
    archive_dominated_count: int
    logical_route_request_count: int
    physical_route_evaluation_count: int
    cache_hit_count: int


@dataclass(frozen=True)
class _LocalPricingScenario:
    """Minimal worker-side view needed by route-pricing helpers.

    Carrying the complete CoalitionScenario would expose the hidden evaluation
    task table to a local chain worker and massively inflate IPC messages.
    Local pricing only reads ``protocol_config``.
    """

    protocol_config: ProgressiveBiddingConfig


class _ChainLocalEvaluator:
    """Exact request cache local to one worker-side ALNS chain."""

    def __init__(self, view: AgentView) -> None:
        self._cache: dict[tuple[object, ...], object] = {}
        # The proxy task map is immutable for this chain.  Materializing it
        # once removes one full dictionary/object rebuild per route request.
        self._local_tasks = _view_proxy_tasks(view)
        self.logical = 0
        self.physical = 0
        self.hits = 0

    @staticmethod
    def _key(request: RouteBidRequest) -> tuple[object, ...]:
        return (
            str(request.view.carrier),
            request.config,
            tuple(request.covered_tokens),
            int(request.column_index),
            bool(request.rejection_is_error),
            tuple(request.initial_route_tokens),
        )

    def evaluate(self, requests: Sequence[RouteBidRequest]) -> tuple[object, ...]:
        rows: list[object] = []
        for request in requests:
            self.logical += 1
            key = self._key(request)
            cached = self._cache.get(key)
            if cached is not None:
                self.hits += 1
                rows.append(cached)
                continue
            result = evaluate_route_bid_request_with_local_tasks(request, self._local_tasks)
            self._cache[key] = result
            self.physical += 1
            rows.append(result)
        return tuple(rows)


def _target_sizes(task_count: int, route_count: int) -> list[int]:
    quotient, remainder = divmod(int(task_count), int(route_count))
    return [quotient + (1 if index < remainder else 0) for index in range(route_count)]


def _radial_interleave_chunks(
    view: AgentView,
    tokens: Sequence[str],
    *,
    route_count: int,
) -> list[list[str]]:
    depot_x, depot_y = map(float, view.depot_xy)
    ordered = sorted(
        map(str, tokens),
        key=lambda token: (
            math.hypot(
                float(view.own_private_tasks[token].planning_xy[0]) - depot_x,
                float(view.own_private_tasks[token].planning_xy[1]) - depot_y,
            ),
            math.atan2(
                float(view.own_private_tasks[token].planning_xy[1]) - depot_y,
                float(view.own_private_tasks[token].planning_xy[0]) - depot_x,
            ),
            token,
        ),
    )
    sizes = _target_sizes(len(ordered), route_count)
    routes = [[] for _ in range(route_count)]
    direction = list(range(route_count)) + list(range(route_count - 1, -1, -1))
    cursor = 0
    for token in ordered:
        for _ in range(len(direction) * 2):
            target = direction[cursor % len(direction)]
            cursor += 1
            if len(routes[target]) < sizes[target]:
                routes[target].append(token)
                break
        else:
            raise AssertionError("radial interleave could not place task")
    return routes


def _balanced_barycenter_chunks(
    view: AgentView,
    tokens: Sequence[str],
    *,
    route_count: int,
) -> list[list[str]]:
    ordered = tuple(sorted(map(str, tokens)))
    sizes = _target_sizes(len(ordered), route_count)
    angular = _angular_chunks(view, ordered, route_count=route_count, shift_index=0)
    centroids = []
    for route in angular:
        centroids.append(
            (
                sum(float(view.own_private_tasks[token].planning_xy[0]) for token in route)
                / len(route),
                sum(float(view.own_private_tasks[token].planning_xy[1]) for token in route)
                / len(route),
            )
        )
    routes = [list(route) for route in angular]
    for _ in range(6):
        distances: dict[str, list[tuple[float, int]]] = {}
        for token in ordered:
            x, y = map(float, view.own_private_tasks[token].planning_xy)
            distances[token] = sorted(
                ((math.hypot(x - cx, y - cy), index) for index, (cx, cy) in enumerate(centroids)),
                key=lambda item: (item[0], item[1]),
            )
        placement_order = sorted(
            ordered,
            key=lambda token: (
                -(
                    distances[token][1][0] - distances[token][0][0]
                    if len(distances[token]) > 1
                    else distances[token][0][0]
                ),
                token,
            ),
        )
        routes = [[] for _ in range(route_count)]
        remaining = list(sizes)
        for token in placement_order:
            target = next(index for _, index in distances[token] if remaining[index] > 0)
            routes[target].append(token)
            remaining[target] -= 1
        centroids = [
            (
                sum(float(view.own_private_tasks[token].planning_xy[0]) for token in route)
                / len(route),
                sum(float(view.own_private_tasks[token].planning_xy[1]) for token in route)
                / len(route),
            )
            for route in routes
        ]
    return routes


def _initial_routes(
    view: AgentView,
    tokens: Sequence[str],
    *,
    route_count: int,
    start_mode: str,
) -> list[list[str]]:
    if start_mode == "angular":
        return _angular_chunks(view, tokens, route_count=route_count, shift_index=0)
    if start_mode == "angular_shift":
        return _angular_chunks(view, tokens, route_count=route_count, shift_index=1)
    if start_mode == "radial_interleave":
        return _radial_interleave_chunks(view, tokens, route_count=route_count)
    if start_mode == "balanced_barycenter":
        return _balanced_barycenter_chunks(view, tokens, route_count=route_count)
    raise ValueError(f"unknown start mode {start_mode}")


def _route_sequence(route: Sequence[str], bid: SubmittedRouteBid) -> list[str]:
    members = set(map(str, route))
    ordered = [str(token) for token in bid.planned_route_tokens if str(token) in members]
    ordered.extend(sorted(members - set(ordered)))
    return ordered


def _single_relocate(
    routes: list[list[str]],
    sequences: list[list[str]],
    rng: random.Random,
    capacity: int,
) -> tuple[list[list[str]], tuple[int, ...]] | None:
    sources = [index for index, route in enumerate(routes) if len(route) > 1]
    targets = [index for index, route in enumerate(routes) if len(route) < capacity]
    if not sources or not targets:
        return None
    source = rng.choice(sources)
    choices = [index for index in targets if index != source]
    if not choices:
        return None
    target = rng.choice(choices)
    token = rng.choice(sequences[source])
    proposal = [list(route) for route in routes]
    proposal[source].remove(token)
    proposal[target].append(token)
    return proposal, tuple(sorted((source, target)))


def _single_swap(
    routes: list[list[str]],
    sequences: list[list[str]],
    rng: random.Random,
) -> tuple[list[list[str]], tuple[int, ...]] | None:
    nonempty = [index for index, route in enumerate(routes) if route]
    if len(nonempty) < 2:
        return None
    source, target = rng.sample(nonempty, 2)
    token_a = rng.choice(sequences[source])
    token_b = rng.choice(sequences[target])
    proposal = [list(route) for route in routes]
    proposal[source].remove(token_a)
    proposal[target].remove(token_b)
    proposal[source].append(token_b)
    proposal[target].append(token_a)
    return proposal, tuple(sorted((source, target)))


def _sequence_relocate(
    routes: list[list[str]],
    sequences: list[list[str]],
    rng: random.Random,
    capacity: int,
) -> tuple[list[list[str]], tuple[int, ...]] | None:
    sources = [index for index, route in enumerate(routes) if len(route) >= 3]
    if not sources:
        return None
    source = rng.choice(sources)
    max_length = min(3, len(routes[source]) - 1)
    length = rng.randint(2, max_length)
    targets = [
        index
        for index, route in enumerate(routes)
        if index != source and len(route) + length <= capacity
    ]
    if not targets:
        return None
    target = rng.choice(targets)
    start = rng.randrange(0, len(sequences[source]) - length + 1)
    block = sequences[source][start : start + length]
    proposal = [list(route) for route in routes]
    for token in block:
        proposal[source].remove(token)
    proposal[target].extend(block)
    return proposal, tuple(sorted((source, target)))


def _cross_exchange(
    routes: list[list[str]],
    sequences: list[list[str]],
    rng: random.Random,
    capacity: int,
) -> tuple[list[list[str]], tuple[int, ...]] | None:
    nonempty = [index for index, route in enumerate(routes) if route]
    if len(nonempty) < 2:
        return None
    source, target = rng.sample(nonempty, 2)
    len_a = rng.randint(1, min(2, len(routes[source])))
    len_b = rng.randint(1, min(2, len(routes[target])))
    if (
        len(routes[source]) - len_a + len_b > capacity
        or len(routes[target]) - len_b + len_a > capacity
    ):
        return None
    start_a = rng.randrange(0, len(sequences[source]) - len_a + 1)
    start_b = rng.randrange(0, len(sequences[target]) - len_b + 1)
    block_a = sequences[source][start_a : start_a + len_a]
    block_b = sequences[target][start_b : start_b + len_b]
    proposal = [list(route) for route in routes]
    for token in block_a:
        proposal[source].remove(token)
    for token in block_b:
        proposal[target].remove(token)
    proposal[source].extend(block_b)
    proposal[target].extend(block_a)
    return proposal, tuple(sorted((source, target)))


def _two_opt_star(
    routes: list[list[str]],
    sequences: list[list[str]],
    rng: random.Random,
    capacity: int,
) -> tuple[list[list[str]], tuple[int, ...]] | None:
    candidates = [index for index, route in enumerate(routes) if len(route) >= 2]
    if len(candidates) < 2:
        return None
    source, target = rng.sample(candidates, 2)
    cut_a = rng.randint(1, len(sequences[source]) - 1)
    cut_b = rng.randint(1, len(sequences[target]) - 1)
    new_a = sequences[source][:cut_a] + sequences[target][cut_b:]
    new_b = sequences[target][:cut_b] + sequences[source][cut_a:]
    if not new_a or not new_b or len(new_a) > capacity or len(new_b) > capacity:
        return None
    proposal = [list(route) for route in routes]
    proposal[source] = list(new_a)
    proposal[target] = list(new_b)
    return proposal, tuple(sorted((source, target)))


def _ejection_chain(
    routes: list[list[str]],
    sequences: list[list[str]],
    rng: random.Random,
) -> tuple[list[list[str]], tuple[int, ...]] | None:
    nonempty = [index for index, route in enumerate(routes) if route]
    if len(nonempty) < 3:
        return None
    first, second, third = rng.sample(nonempty, 3)
    token_a = rng.choice(sequences[first])
    token_b = rng.choice(sequences[second])
    token_c = rng.choice(sequences[third])
    proposal = [list(route) for route in routes]
    proposal[first].remove(token_a)
    proposal[second].remove(token_b)
    proposal[third].remove(token_c)
    proposal[second].append(token_a)
    proposal[third].append(token_b)
    proposal[first].append(token_c)
    return proposal, tuple(sorted((first, second, third)))


def _candidate_move(
    routes: list[list[str]],
    bids: list[SubmittedRouteBid],
    rng: random.Random,
    *,
    capacity: int,
    operator: str,
) -> tuple[list[list[str]], tuple[int, ...]] | None:
    sequences = [_route_sequence(route, bid) for route, bid in zip(routes, bids)]
    if operator == "relocate":
        return _single_relocate(routes, sequences, rng, capacity)
    if operator == "swap":
        return _single_swap(routes, sequences, rng)
    if operator == "sequence_relocate":
        return _sequence_relocate(routes, sequences, rng, capacity)
    if operator == "cross_exchange":
        return _cross_exchange(routes, sequences, rng, capacity)
    if operator == "two_opt_star":
        return _two_opt_star(routes, sequences, rng, capacity)
    if operator == "ejection_chain":
        return _ejection_chain(routes, sequences, rng)
    raise ValueError(f"unknown operator {operator}")


def _partition_distance(
    left: tuple[tuple[str, ...], ...],
    right: tuple[tuple[str, ...], ...],
) -> float:
    if len(left) != len(right):
        return 1.0
    left_sets = [set(route) for route in left]
    right_sets = [set(route) for route in right]
    best = 0.0
    for order in permutations(range(len(right_sets))):
        similarity = 0.0
        for left_index, right_index in enumerate(order):
            union = left_sets[left_index] | right_sets[right_index]
            similarity += len(left_sets[left_index] & right_sets[right_index]) / max(len(union), 1)
        best = max(best, similarity / max(len(left_sets), 1))
    return float(1.0 - best)


def _select_diverse_elites(
    candidates: Sequence[QualityMultiRouteBundle],
    *,
    limit: int,
    diversity_weight: float,
) -> tuple[QualityMultiRouteBundle, ...]:
    unique: list[QualityMultiRouteBundle] = []
    seen: set[tuple[tuple[str, ...], ...]] = set()
    for candidate in sorted(
        candidates, key=lambda row: (row.planning_cost_m, row.route_token_signature, row.start_mode)
    ):
        if candidate.route_token_signature in seen:
            continue
        seen.add(candidate.route_token_signature)
        unique.append(candidate)
    if not unique:
        return tuple()
    selected = [unique.pop(0)]
    minimum_cost = max(float(selected[0].planning_cost_m), 1.0)
    while unique and len(selected) < int(limit):
        best = min(
            unique,
            key=lambda row: (
                (float(row.planning_cost_m) - minimum_cost) / minimum_cost
                - float(diversity_weight)
                * min(
                    _partition_distance(row.route_token_signature, item.route_token_signature)
                    for item in selected
                ),
                row.planning_cost_m,
                row.route_token_signature,
                row.start_mode,
            ),
        )
        selected.append(best)
        unique.remove(best)
    return tuple(selected)


def _run_quality_start_mode_chain(
    request: QualityStartModeChainRequest,
) -> QualityStartModeChainResult:
    """Run one route initialisation and its local search in a single worker."""

    view = request.view
    scenario = _LocalPricingScenario(protocol_config=request.protocol_config)
    config = request.config
    start_mode = str(request.start_mode)
    routes = _initial_routes(
        view,
        request.tokens,
        route_count=int(request.route_count),
        start_mode=start_mode,
    )
    if any(not route or len(route) > int(config.capacity) for route in routes):
        raise AssertionError("invalid quality multi-route initial partition")
    evaluator = _ChainLocalEvaluator(view)
    bids, jobs = _price_routes(
        view,
        scenario,
        routes,
        lane=f"{request.lane}__{start_mode}",
        iteration=0,
        route_method=str(config.route_method),
        route_pool=evaluator,
    )
    local_archive = CarrierLocalRouteArchive(per_carrier_limit=512)
    local_archive.add_many(tuple(bids), origin=f"{start_mode}:initial")
    current_cost = float(sum(row.quoted_cost_m for row in bids))
    best_routes = [list(route) for route in routes]
    best_bids = list(bids)
    best_cost = current_cost
    rng = random.Random(
        _stable_seed(view.carrier, request.lane, start_mode, tuple(sorted(request.tokens)))
    )
    temperature = float(config.initial_temperature_m)
    weights = {operator: 1.0 for operator in OPERATORS}
    uses = {operator: 0 for operator in OPERATORS}
    improvements = {operator: 0 for operator in OPERATORS}
    for iteration in range(1, int(config.iterations) + 1):
        operator = rng.choices(OPERATORS, weights=[weights[name] for name in OPERATORS], k=1)[0]
        uses[operator] += 1
        proposed = _candidate_move(
            routes, bids, rng, capacity=int(config.capacity), operator=operator
        )
        if proposed is None:
            weights[operator] = 0.85 * weights[operator] + 0.15 * 0.25
            temperature *= float(config.cooling_rate)
            continue
        proposal_routes, changed = proposed
        if any(not route or len(route) > int(config.capacity) for route in proposal_routes):
            raise AssertionError("quality operator produced invalid route membership")
        proposal_bids, used = _candidate_cost(
            view,
            scenario,
            proposal_routes,
            bids,
            changed,
            lane=f"{request.lane}__{start_mode}",
            iteration=iteration,
            route_method=str(config.route_method),
            route_pool=evaluator,
        )
        jobs += used
        local_archive.add_many(tuple(proposal_bids), origin=f"{start_mode}:iteration{iteration}")
        proposal_cost = float(sum(row.quoted_cost_m for row in proposal_bids))
        delta = proposal_cost - current_cost
        accepted = _accept(delta, temperature, rng)
        reward = 0.5
        if proposal_cost < best_cost - 1e-9:
            best_routes = [list(route) for route in proposal_routes]
            best_bids = list(proposal_bids)
            best_cost = proposal_cost
            improvements[operator] += 1
            reward = 5.0
        elif delta < -1e-9:
            improvements[operator] += 1
            reward = 3.0
        elif accepted:
            reward = 1.0
        if accepted:
            routes, bids, current_cost = proposal_routes, proposal_bids, proposal_cost
        weights[operator] = 0.85 * weights[operator] + 0.15 * reward
        temperature *= float(config.cooling_rate)

    covered = [token for route in best_routes for token in route]
    if len(covered) != len(request.tokens) or set(covered) != set(request.tokens):
        raise AssertionError("multi-route bundle is not an exact cover")
    bundle = QualityMultiRouteBundle(
        bids=tuple(best_bids),
        planning_cost_m=float(best_cost),
        route_token_signature=_signature(best_routes),
        local_alns_job_count=int(jobs),
        start_mode=start_mode,
        operator_use_count=dict(uses),
        operator_improvement_count=dict(improvements),
    )
    return QualityStartModeChainResult(
        bundle=bundle,
        archive_snapshot=local_archive.snapshot(),
        archive_raw_count=int(local_archive.raw_count),
        archive_invalid_count=int(local_archive.invalid_count),
        archive_deduped_count=int(local_archive.deduped_count),
        archive_dominated_count=int(local_archive.dominated_count),
        logical_route_request_count=int(evaluator.logical),
        physical_route_evaluation_count=int(evaluator.physical),
        cache_hit_count=int(evaluator.hits),
    )


def _compact_chain_worker_view(view: AgentView, tokens: Sequence[str]) -> AgentView:
    """Return only the locally disclosed tasks that one chain can price.

    A Q2E route chain never prices an unassigned task and does not use a
    coarse offer once that task is in its locally authorised private view.
    Sending the complete post-award view would duplicate unrelated private
    tasks and public offers to every Windows worker request.
    """

    selected = tuple(sorted(map(str, tokens)))
    if not set(selected) <= set(view.own_private_tasks):
        raise ValueError("worker-chain compaction received an unauthorized task")
    return AgentView(
        carrier=view.carrier,
        depot_xy=tuple(map(float, view.depot_xy)),
        own_private_tasks={token: view.own_private_tasks[token] for token in selected},
        foreign_public_offers={},
        visibility_audit=view.visibility_audit,
        original_owner_by_token={
            token: (view.original_owner_by_token or {}).get(token, view.carrier)
            for token in selected
        },
    )


def quality_joint_multiroute_route_bundles(
    view: AgentView,
    scenario: CoalitionScenario,
    tokens: Sequence[str],
    *,
    route_count: int,
    lane: str,
    config: QualityMultiRouteAlnsConfig,
    route_pool: PersistentFlatRoutePool | None = None,
    archive_sink: Callable[[tuple[SubmittedRouteBid, ...], str], None] | None = None,
) -> tuple[QualityMultiRouteBundle, ...]:
    """Generate cost-effective and partition-diverse complete local bundles."""

    token_set = set(map(str, tokens))
    if not token_set <= set(view.own_private_tasks):
        raise ValueError("quality multi-route bundle contains unauthorized task")
    if route_count <= 0 or route_count > len(token_set):
        raise ValueError("invalid route count")
    if len(token_set) > int(route_count) * int(config.capacity):
        raise ValueError("task set exceeds route capacity")

    start_modes = ("angular", "angular_shift", "radial_interleave", "balanced_barycenter")
    candidates: list[QualityMultiRouteBundle] = []
    # Each start mode has a separate search state. Merge the route offers in the order of the starts.
    if route_pool is not None and hasattr(route_pool, "evaluate_quality_chains"):
        worker_view = _compact_chain_worker_view(view, token_set)
        requests = tuple(
            QualityStartModeChainRequest(
                view=worker_view,
                protocol_config=scenario.protocol_config,
                tokens=tuple(sorted(token_set)),
                route_count=int(route_count),
                lane=str(lane),
                config=config,
                start_mode=start_mode,
            )
            for start_mode in start_modes
        )
        results = route_pool.evaluate_quality_chains(requests)
        if len(results) != len(start_modes):
            raise AssertionError("engineering chain scheduler returned an incomplete result")
        for expected_mode, result in zip(start_modes, results):
            if str(result.bundle.start_mode) != expected_mode:
                raise AssertionError("engineering chain scheduler changed start-mode order")
            if archive_sink is not None:
                for item in result.archive_snapshot:
                    archive_sink((item.bid,), str(item.origin))
            candidates.append(result.bundle)
        selected = _select_diverse_elites(
            candidates,
            limit=int(config.max_elites),
            diversity_weight=float(config.diversity_weight),
        )
        if not selected:
            raise AssertionError("no quality multi-route elite bundle")
        return selected
    for start_index, start_mode in enumerate(start_modes):
        routes = _initial_routes(
            view,
            tuple(sorted(token_set)),
            route_count=int(route_count),
            start_mode=start_mode,
        )
        if any(not route or len(route) > int(config.capacity) for route in routes):
            raise AssertionError("invalid quality multi-route initial partition")
        bids, jobs = _price_routes(
            view,
            scenario,
            routes,
            lane=f"{lane}__{start_mode}",
            iteration=0,
            route_method=str(config.route_method),
            route_pool=route_pool,
        )
        if archive_sink is not None:
            archive_sink(tuple(bids), f"{start_mode}:initial")
        current_cost = float(sum(row.quoted_cost_m for row in bids))
        best_routes = [list(route) for route in routes]
        best_bids = list(bids)
        best_cost = current_cost
        rng = random.Random(_stable_seed(view.carrier, lane, start_mode, tuple(sorted(token_set))))
        temperature = float(config.initial_temperature_m)
        weights = {operator: 1.0 for operator in OPERATORS}
        uses = {operator: 0 for operator in OPERATORS}
        improvements = {operator: 0 for operator in OPERATORS}
        for iteration in range(1, int(config.iterations) + 1):
            operator = rng.choices(
                OPERATORS,
                weights=[weights[name] for name in OPERATORS],
                k=1,
            )[0]
            uses[operator] += 1
            proposed = _candidate_move(
                routes,
                bids,
                rng,
                capacity=int(config.capacity),
                operator=operator,
            )
            if proposed is None:
                weights[operator] = 0.85 * weights[operator] + 0.15 * 0.25
                temperature *= float(config.cooling_rate)
                continue
            proposal_routes, changed = proposed
            if any(not route or len(route) > int(config.capacity) for route in proposal_routes):
                raise AssertionError("quality operator produced invalid route membership")
            proposal_bids, used = _candidate_cost(
                view,
                scenario,
                proposal_routes,
                bids,
                changed,
                lane=f"{lane}__{start_mode}",
                iteration=iteration,
                route_method=str(config.route_method),
                route_pool=route_pool,
            )
            jobs += used
            if archive_sink is not None:
                archive_sink(tuple(proposal_bids), f"{start_mode}:iteration{iteration}")
            proposal_cost = float(sum(row.quoted_cost_m for row in proposal_bids))
            delta = proposal_cost - current_cost
            accepted = _accept(delta, temperature, rng)
            reward = 0.5
            if proposal_cost < best_cost - 1e-9:
                best_routes = [list(route) for route in proposal_routes]
                best_bids = list(proposal_bids)
                best_cost = proposal_cost
                improvements[operator] += 1
                reward = 5.0
            elif delta < -1e-9:
                improvements[operator] += 1
                reward = 3.0
            elif accepted:
                reward = 1.0
            if accepted:
                routes, bids, current_cost = proposal_routes, proposal_bids, proposal_cost
            weights[operator] = 0.85 * weights[operator] + 0.15 * reward
            temperature *= float(config.cooling_rate)

        covered = [token for route in best_routes for token in route]
        if len(covered) != len(token_set) or set(covered) != token_set:
            raise AssertionError("quality multi-route bundle is not an exact cover")
        candidates.append(
            QualityMultiRouteBundle(
                bids=tuple(best_bids),
                planning_cost_m=float(best_cost),
                route_token_signature=_signature(best_routes),
                local_alns_job_count=int(jobs),
                start_mode=start_mode,
                operator_use_count=dict(uses),
                operator_improvement_count=dict(improvements),
            )
        )

    selected = _select_diverse_elites(
        candidates,
        limit=int(config.max_elites),
        diversity_weight=float(config.diversity_weight),
    )
    if not selected:
        raise AssertionError("no quality multi-route elite bundle")
    return selected
