"""Identify conflicting route packages and materialise their joint selection."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from typing import Mapping, Sequence
from farco.kernels.adapted_baselines import _assignment_views
from farco.kernels.atomic_route_bundle_master import (
    AtomicRouteBundle,
    build_atomic_route_bundle,
    validate_atomic_bundle,
)
from farco.kernels.coalition_runner import CoalitionScenario
from farco.kernels.local_multiroute_alns import PersistentFlatRoutePool
from farco.kernels.local_multiroute_alns import _price_routes
from farco.kernels.multiroute_search import (
    QualityMultiRouteAlnsConfig,
    QualityMultiRouteBundle,
    quality_joint_multiroute_route_bundles,
)
from farco.kernels.multi_manager_contract_net import _assignment_from_plan
from farco.kernels.route_bidding_protocol import to_n_carrier_central_bids
from farco.kernels.route_bidding_selection import validate_selected_bid_ids
from farco.kernels.route_bids import SubmittedRouteBid

AMRP_Q3_METHOD_ID = "n_carrier_amrp_q3_bundle_conflict_relink_20260726"


@dataclass(frozen=True)
class AmrpQ3Config:
    method_id: str = AMRP_Q3_METHOD_ID
    max_regions: int = 2
    min_region_routes: int = 2
    max_region_routes: int = 6
    max_region_tasks: int = 300
    max_region_executors: int = 3
    local_options_per_executor: int = 3
    alns_iterations: int = 32
    relink_iterations: int = 12
    max_packages_per_region: int = 4
    global_package_limit: int = 8
    fresh_regions: int = 1
    fresh_alns_iterations: int = 48
    fresh_max_packages: int = 2
    planning_tolerance_m: float = 1e-8
    pool_workers: int = 4
    master_time_limit_sec: float = 120.0


def _selected_by_id(plan) -> dict[str, SubmittedRouteBid]:
    by_id = {str(bid.bid_id): bid for bid in plan.submitted_bids}
    return {bid_id: by_id[bid_id] for bid_id in map(str, plan.selected_bid_ids)}


def _conflict_regions(plan, config: AmrpQ3Config) -> tuple[tuple[SubmittedRouteBid, ...], ...]:
    """Create abstract conflict components from route-token overlap only."""
    selected = tuple(_selected_by_id(plan).values())
    candidates = tuple(plan.submitted_bids)
    selected_tokens = [set(map(str, bid.covered_tokens)) for bid in selected]
    adjacency = [[0.0 for _ in selected] for _ in selected]
    for candidate in candidates:
        hit = [
            i
            for i, covered in enumerate(selected_tokens)
            if covered & set(map(str, candidate.covered_tokens))
        ]
        if len(hit) > 1:
            for i in hit:
                for j in hit:
                    if i != j:
                        adjacency[i][j] += 1.0
    scores = [sum(row) for row in adjacency]
    regions: list[tuple[SubmittedRouteBid, ...]] = []
    used: set[int] = set()
    for seed in sorted(range(len(selected)), key=lambda i: (-scores[i], str(selected[i].bid_id))):
        if len(regions) >= int(config.max_regions) or seed in used:
            continue
        chosen = [seed]
        executors = {str(selected[seed].carrier)}
        task_count = len(selected_tokens[seed])
        for index in sorted(
            range(len(selected)), key=lambda j: (-adjacency[seed][j], str(selected[j].bid_id))
        ):
            if index == seed or adjacency[seed][index] <= 0.0 or index in used:
                continue
            candidate_executors = executors | {str(selected[index].carrier)}
            candidate_tasks = task_count + len(selected_tokens[index])
            if (
                len(chosen) >= int(config.max_region_routes)
                or len(candidate_executors) > int(config.max_region_executors)
                or candidate_tasks > int(config.max_region_tasks)
            ):
                continue
            chosen.append(index)
            executors = candidate_executors
            task_count = candidate_tasks
        if len(chosen) >= int(config.min_region_routes):
            used.update(chosen)
            regions.append(tuple(selected[i] for i in chosen))
    return tuple(regions)


def _prefix_bundle(
    bundle: QualityMultiRouteBundle, *, prefix: str
) -> tuple[SubmittedRouteBid, ...]:
    return tuple(
        replace(bid, bid_id=f"{prefix}__{index:02d}__{bid.bid_id}")
        for index, bid in enumerate(bundle.bids)
    )


def _path_relink_bundle(
    view,
    scenario: CoalitionScenario,
    left: QualityMultiRouteBundle,
    right: QualityMultiRouteBundle,
    *,
    lane: str,
    config: AmrpQ3Config,
    route_pool: PersistentFlatRoutePool,
) -> QualityMultiRouteBundle | None:
    """Locally move a bounded number of task memberships from one elite to another."""
    current = [set(map(str, bid.covered_tokens)) for bid in left.bids]
    targets_raw = [set(map(str, bid.covered_tokens)) for bid in right.bids]
    if len(current) != len(targets_raw):
        return None
    targets: list[set[str]] = []
    remaining = list(targets_raw)
    for source in current:
        target = max(
            remaining, key=lambda candidate: (len(source & candidate), tuple(sorted(candidate)))
        )
        targets.append(target)
        remaining.remove(target)
    moved = 0
    for _ in range(int(config.relink_iterations)):
        progressed = False
        for target_index, target in enumerate(targets):
            wanted = sorted(target - current[target_index])
            if not wanted or len(current[target_index]) >= 60:
                continue
            token = wanted[0]
            source_index = next((i for i, route in enumerate(current) if token in route), None)
            if (
                source_index is None
                or source_index == target_index
                or len(current[source_index]) <= 1
            ):
                continue
            current[source_index].remove(token)
            current[target_index].add(token)
            moved += 1
            progressed = True
            if moved >= int(config.relink_iterations):
                break
        if not progressed or moved >= int(config.relink_iterations):
            break
    if not moved:
        return None
    routes = [sorted(route) for route in current]
    bids, jobs = _price_routes(
        view,
        scenario,
        routes,
        lane=lane,
        iteration=0,
        route_method="alns_over_5",
        route_pool=route_pool,
    )
    return QualityMultiRouteBundle(
        tuple(bids),
        float(sum(b.quoted_cost_m for b in bids)),
        tuple(tuple(sorted(route)) for route in current),
        int(jobs),
        "path_relink",
        {"path_relink": int(moved)},
        {"path_relink": 0},
    )


def _local_options(
    scenario: CoalitionScenario,
    views,
    carrier: str,
    tokens: Sequence[str],
    route_count: int,
    *,
    lane: str,
    iterations: int,
    config: AmrpQ3Config,
    route_pool: PersistentFlatRoutePool,
) -> tuple[tuple[SubmittedRouteBid, ...], ...]:
    local = quality_joint_multiroute_route_bundles(
        views[carrier],
        scenario,
        tuple(sorted(tokens)),
        route_count=int(route_count),
        lane=lane,
        config=QualityMultiRouteAlnsConfig(
            iterations=int(iterations),
            max_elites=int(config.local_options_per_executor),
            route_method="alns_over_5",
        ),
        route_pool=route_pool,
    )
    choices = list(local[:2])
    if len(local) >= 2:
        relink = _path_relink_bundle(
            views[carrier],
            scenario,
            local[0],
            local[1],
            lane=f"{lane}__path_relink",
            config=config,
            route_pool=route_pool,
        )
        if relink is not None:
            choices.append(relink)
    # Bounded min-cost, diversity and path-relinked alternatives; the route
    # count remains fixed, so each local option is a complete replacement.
    return tuple(
        _prefix_bundle(item, prefix=f"{lane}_{carrier}_{index}")
        for index, item in enumerate(choices[: int(config.local_options_per_executor)])
    )


def _region_packages(
    scenario: CoalitionScenario,
    plan,
    region: Sequence[SubmittedRouteBid],
    *,
    region_index: int,
    config: AmrpQ3Config,
    route_pool: PersistentFlatRoutePool,
    iterations: int,
    package_cap: int,
) -> tuple[AtomicRouteBundle, ...]:
    assignment = _assignment_from_plan(scenario, plan)
    views = _assignment_views(scenario, assignment)
    by_carrier: dict[str, list[SubmittedRouteBid]] = {}
    for bid in region:
        by_carrier.setdefault(str(bid.carrier), []).append(bid)
    alternatives: list[tuple[tuple[SubmittedRouteBid, ...], ...]] = []
    for carrier in sorted(by_carrier):
        rows = by_carrier[carrier]
        tokens = tuple(sorted(token for row in rows for token in row.covered_tokens))
        alternatives.append(
            _local_options(
                scenario,
                views,
                carrier,
                tokens,
                len(rows),
                lane=f"amrpq3_region_{region_index:02d}",
                iterations=iterations,
                config=config,
                route_pool=route_pool,
            )
        )
    if not alternatives or any(not item for item in alternatives):
        return ()
    packages: list[AtomicRouteBundle] = []
    for combination_index, combination in enumerate(product(*alternatives)):
        package = build_atomic_route_bundle(
            f"amrpq3_pkg_r{region_index:02d}_{combination_index:02d}",
            tuple(bid for local in combination for bid in local),
        )
        validate_atomic_bundle(
            package,
            all_task_tokens=plan.all_task_tokens,
            resource_limits=plan.carrier_resource_limits,
        )
        packages.append(package)
    # Deterministic, cost-first truncation retains the bounded cross product.
    return tuple(
        sorted(packages, key=lambda item: (item.central.quoted_cost_m, item.central.bundle_id))[
            : int(package_cap)
        ]
    )


def _materialize_selection(
    base_plan,
    packages: Sequence[AtomicRouteBundle],
    selection,
    *,
    task_owner_by_token: Mapping[str, str],
) -> object:
    by_bundle = {item.central.bundle_id: item for item in packages}
    selected_components = tuple(
        bid
        for bundle_id in selection.selected_bundle_ids
        for bid in by_bundle[bundle_id].component_bids
    )
    normal_by_id = {str(bid.bid_id): bid for bid in base_plan.submitted_bids}
    selected_normal = tuple(normal_by_id[bid_id] for bid_id in selection.selected_route_bid_ids)
    all_submitted = tuple(base_plan.submitted_bids) + selected_components
    unique: dict[str, SubmittedRouteBid] = {}
    for bid in all_submitted:
        unique.setdefault(str(bid.bid_id), bid)
    selected_ids = tuple(bid.bid_id for bid in selected_normal + selected_components)
    central = to_n_carrier_central_bids(tuple(unique.values()), task_owner_by_token)
    materialized = replace(
        base_plan,
        submitted_bids=tuple(unique.values()),
        central_bids=central,
        selected_bid_ids=selected_ids,
        selection=selection,
    )
    if not validate_selected_bid_ids(
        materialized.selected_bid_ids,
        materialized.central_bids,
        materialized.all_task_tokens,
        materialized.carrier_resource_limits,
    ):
        raise AssertionError("materialized atomic selection is not an exact cover")
    return materialized


def _with_persisted_owner_fallback(plan, *, task_owner_by_token: Mapping[str, str]):
    """Make the persisted fallback available as ordinary atomic-master columns."""
    submitted: dict[str, SubmittedRouteBid] = {}
    for bid in tuple(plan.submitted_bids) + tuple(plan.own_only_fallback_submitted_bids):
        submitted.setdefault(str(bid.bid_id), bid)
    central = to_n_carrier_central_bids(tuple(submitted.values()), task_owner_by_token)
    return replace(plan, submitted_bids=tuple(submitted.values()), central_bids=central)
