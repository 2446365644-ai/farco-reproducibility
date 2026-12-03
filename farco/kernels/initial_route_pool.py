"""Size the initial route pool and share workers across its pricing stages."""

from __future__ import annotations

from dataclasses import replace
from math import ceil
from typing import Any, Mapping
from farco.kernels.preliminary_coordination import FROZEN_AMRP_Q2_CONFIG
from farco.kernels.quote_workers import EngineeringQualityChainPool
from farco.kernels.package_conflicts import (
    AmrpQ3Config,
    _conflict_regions,
    _materialize_selection,
    _region_packages,
    _with_persisted_owner_fallback,
)
from farco.kernels.atomic_route_bundle_master import solve_atomic_bundle_cover_milp
from farco.kernels.coalition_runner import CoalitionScenario
from farco.kernels.route_bids import evaluate_route_bid_request

SCALE_METHOD_IDS = {
    "scale_a": "n_carrier_amrpq2_scale_a_adapted_20260728",
    "scale_b": "n_carrier_amrpq2_scale_b_complete_bundle_20260728",
    "scale_c": "n_carrier_amrpq2_scale_c_bridge_frontier_20260728",
}


class ScaleUnifiedRoutePool(EngineeringQualityChainPool):
    """One Q2E process pool that also evaluates Q3-style relink requests.

    The frozen Q2E class intentionally only exposes quality-chain requests.
    Scale package relinking additionally needs ordinary route requests, so this
    new subclass adds that interface without changing the frozen source file or
    creating a nested executor.
    """

    def __init__(self, workers: int = 4) -> None:
        # Windows can deny multiprocessing pipe creation in restricted
        # environments.  Keep the requested worker count and record a
        # deterministic serial fallback so a platform permission failure does
        # not turn into a methodological route failure.
        super().__init__(workers, allow_serial_fallback=True)
        self.standard_route_request_count = 0
        self._route_cache: dict[str, object] = {}

    def evaluate(self, requests):
        if not requests:
            return tuple()
        requests = tuple(requests)
        keys = tuple(self._request_key(request) for request in requests)
        cached = {key: self._route_cache[key] for key in keys if key in self._route_cache}
        missing_by_key: dict[str, object] = {}
        for request, key in zip(requests, keys):
            if key not in cached:
                missing_by_key.setdefault(key, request)
        missing_keys = tuple(missing_by_key)
        missing = tuple(missing_by_key[key] for key in missing_keys)
        self.audit.route_cache_hit_count += sum(key in cached for key in keys)
        self.audit.route_cache_miss_count += len(missing)
        computed: tuple[object, ...]
        if not missing:
            computed = tuple()
        elif self.executor is None:
            self.backend = (
                "thread_fallback" if self.thread_executor is not None else "serial_fallback"
            )
            self.fallback_count += len(missing)
            if self.thread_executor is None:
                computed = tuple(evaluate_route_bid_request(request) for request in missing)
            else:
                futures = [
                    self.thread_executor.submit(evaluate_route_bid_request, request)
                    for request in missing
                ]
                computed = tuple(future.result() for future in futures)
        else:
            try:
                futures = [
                    self.executor.submit(evaluate_route_bid_request, request) for request in missing
                ]
                computed = tuple(future.result() for future in futures)
            except (OSError, PermissionError, RuntimeError) as error:
                self.fallback_count += len(missing)
                self.backend = (
                    "thread_fallback" if self.thread_executor is not None else "serial_fallback"
                )
                self.audit.fallback_reason = f"{type(error).__name__}: {error}"
                if self.thread_executor is None:
                    computed = tuple(evaluate_route_bid_request(request) for request in missing)
                else:
                    futures = [
                        self.thread_executor.submit(evaluate_route_bid_request, request)
                        for request in missing
                    ]
                    computed = tuple(future.result() for future in futures)
        for key, result in zip(missing_keys, computed):
            self._route_cache[key] = result
        rows = tuple(self._route_cache[key] for key in keys)
        self.audit.backend = self.backend
        self.standard_route_request_count += len(requests)
        self.submitted += len(missing)
        self.completed += len(computed)
        return rows


def _owner_route_lower_bound(scenario: CoalitionScenario) -> int:
    capacity = max(1, int(scenario.protocol_config.max_tasks_per_route))
    return sum(ceil(len(tasks) / capacity) for tasks in scenario.private_tasks_by_carrier.values())


def _scale_level(scenario: CoalitionScenario) -> int:
    carrier_count = max(1, len(scenario.private_tasks_by_carrier))
    return min(2, max(1, ceil(_owner_route_lower_bound(scenario) / carrier_count)))


def _config_for_variant(scenario: CoalitionScenario, variant: str):
    """Return a new config only; frozen Q2 config remains untouched."""

    if variant not in SCALE_METHOD_IDS:
        raise ValueError(f"unknown Q2E-Scale variant={variant}")
    s = _scale_level(scenario)
    values: dict[str, Any] = {
        "method_id": SCALE_METHOD_IDS[variant],
        "candidate_bundle_limit": min(16, 8 * s),
        "l1_candidate_limit": min(8, 4 * s),
        "l2_candidate_limit": min(4, 2 * s),
        "l3_candidate_limit": min(4, 2 * s),
        "candidate_route_bid_limit": min(128, 64 * s),
        "conflict_query_route_limit": min(32, 16 * s),
        "pool_workers": 4,
    }
    if variant == "scale_a":
        # Limit conflict queries to two candidates on this route-pool configuration.
        values.update({"conflict_target_limit": 2})
    elif variant == "scale_b":
        values.update({"conflict_target_limit": 2})
    else:
        # Reopen only more accepted partner frontiers.  It is bounded, uses the
        # same authorized Contract-Net views, and does not enumerate coalitions.
        values.update(
            {
                "contract_net_rounds": 3,
                "contract_net_requests_per_owner_round": 16,
                "partner_cap": 5,
                "conflict_target_limit": 2,
            }
        )
    return replace(FROZEN_AMRP_Q2_CONFIG, **values), s


def _owner_map(scenario: CoalitionScenario) -> dict[str, str]:
    return {
        str(token): str(task.owner)
        for tasks in scenario.private_tasks_by_carrier.values()
        for token, task in tasks.items()
    }


def _frontier_audit(candidate_audit: tuple[Mapping[str, object], ...]) -> dict[str, int]:
    """Audit bounded accepted-edge chain states without exposing geometry."""

    graph: dict[str, set[str]] = {}
    for row in candidate_audit:
        manager, contractor = str(row["manager"]), str(row["contractor"])
        if manager == contractor:
            continue
        graph.setdefault(manager, set()).add(contractor)
        graph.setdefault(contractor, set()).add(manager)
    states: set[tuple[str, ...]] = set()
    for root in sorted(graph):
        frontier = [(root, (root,), 0)]
        while frontier:
            node, carriers, depth = frontier.pop(0)
            states.add(tuple(sorted(carriers)))
            if depth >= 4 or len(carriers) >= 5:
                continue
            for nxt in sorted(graph.get(node, ())):
                if nxt in carriers:
                    continue
                frontier.append((nxt, tuple(sorted((*carriers, nxt))), depth + 1))
    return {
        "accepted_edge_count": int(sum(len(rows) for rows in graph.values()) // 2),
        "bridge_frontier_state_count": int(len(states)),
        "bridge_frontier_max_owner_count": int(max((len(item) for item in states), default=0)),
    }


def _package_upgrade(
    scenario: CoalitionScenario,
    protected_plan: object,
    *,
    route_pool: ScaleUnifiedRoutePool,
    variant: str,
    candidate_audit: tuple[Mapping[str, object], ...],
) -> tuple[object, float | None, dict[str, object]]:
    """Generate complete local replacement packages and protect the incumbent."""

    owner_by_token = _owner_map(scenario)
    protected = _with_persisted_owner_fallback(protected_plan, task_owner_by_token=owner_by_token)
    if variant == "scale_b":
        config = AmrpQ3Config(
            method_id=SCALE_METHOD_IDS[variant],
            max_regions=2,
            max_region_routes=4,
            max_region_tasks=240,
            max_region_executors=3,
            local_options_per_executor=3,
            alns_iterations=32,
            max_packages_per_region=4,
            global_package_limit=8,
            fresh_regions=0,
            pool_workers=4,
        )
    else:
        config = AmrpQ3Config(
            method_id=SCALE_METHOD_IDS[variant],
            max_regions=2,
            max_region_routes=6,
            max_region_tasks=240,
            max_region_executors=5,
            local_options_per_executor=3,
            alns_iterations=32,
            max_packages_per_region=4,
            global_package_limit=12,
            fresh_regions=1,
            fresh_alns_iterations=48,
            fresh_max_packages=2,
            pool_workers=4,
        )
    regions = _conflict_regions(protected, config)
    packages = []
    for index, region in enumerate(regions):
        packages.extend(
            _region_packages(
                scenario,
                protected,
                region,
                region_index=index,
                config=config,
                route_pool=route_pool,
                iterations=int(config.alns_iterations),
                package_cap=int(config.max_packages_per_region),
            )
        )
    packages = list(
        sorted(packages, key=lambda item: (item.central.quoted_cost_m, item.central.bundle_id))[
            : int(config.global_package_limit)
        ]
    )
    if not packages:
        audit = {
            "complete_bundle_region_count": len(regions),
            "complete_bundle_package_count": 0,
            "complete_bundle_selected_count": 0,
            "second_conflict_query_triggered": False,
            **(_frontier_audit(candidate_audit) if variant == "scale_c" else {}),
        }
        return protected, None, audit
    selection = solve_atomic_bundle_cover_milp(
        protected.central_bids,
        tuple(item.central for item in packages),
        all_task_tokens=protected.all_task_tokens,
        carrier_resource_limits=protected.carrier_resource_limits,
        fallback_route_bid_ids=protected.own_only_fallback_bid_ids,
        time_limit_sec=min(120.0, float(scenario.time_limit_sec)),
    )
    candidate = _materialize_selection(
        protected, packages, selection, task_owner_by_token=owner_by_token
    )
    second_triggered = False
    if (
        variant == "scale_c"
        and regions
        and float(candidate.selection.objective_value)
        >= float(protected.selection.objective_value) - 1e-8
    ):
        second_triggered = True
        fresh = _region_packages(
            scenario,
            protected,
            regions[0],
            region_index=100,
            config=config,
            route_pool=route_pool,
            iterations=int(config.fresh_alns_iterations),
            package_cap=int(config.fresh_max_packages),
        )
        packages.extend(fresh)
        selection = solve_atomic_bundle_cover_milp(
            protected.central_bids,
            tuple(item.central for item in packages),
            all_task_tokens=protected.all_task_tokens,
            carrier_resource_limits=protected.carrier_resource_limits,
            fallback_route_bid_ids=protected.own_only_fallback_bid_ids,
            time_limit_sec=min(120.0, float(scenario.time_limit_sec)),
        )
        candidate = _materialize_selection(
            protected, packages, selection, task_owner_by_token=owner_by_token
        )
    use_protected = (
        float(candidate.selection.objective_value)
        > float(protected.selection.objective_value) + 1e-8
    )
    chosen = protected if use_protected else candidate
    audit = {
        "complete_bundle_region_count": len(regions),
        "complete_bundle_package_count": len(packages),
        "complete_bundle_selected_count": 0
        if use_protected
        else len(selection.selected_bundle_ids),
        "second_conflict_query_triggered": bool(second_triggered),
        "package_planning_fallback_used": bool(use_protected),
        **(_frontier_audit(candidate_audit) if variant == "scale_c" else {}),
    }
    return chosen, float(chosen.selection.objective_value), audit
