"""Form route offers from the executing carrier's view."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping
from farco.kernels.route_columns import Agent, RouteColumn, Task, make_route_column


@dataclass(frozen=True)
class ProgressiveBiddingConfig:
    k_regions: int = 4
    max_regions_per_route: int = 2
    max_tasks_per_route: int = 60
    vehicle_fixed_cost_m: float = 500.0
    risk_weight: float = 0.10
    disclosure_per_foreign_task_m: float = 28.0
    communication_cost_m: float = 4.0
    max_couriers_per_carrier: int = 3
    offer_grid_m: float = 500.0
    public_offer_payload_per_task: float = 4.0
    route_bid_base_payload_units: float = 3.0
    route_bid_payload_per_token_units: float = 1.0
    post_award_disclosure_payload_per_task: float = 2.0
    max_mixed_bids_per_carrier: int = 12
    dual_price_rounds: int = 3
    price_signal_payload_per_token: float = 0.5
    dual_price_max_bundle_size: int = 40
    dual_price_extra_bids_per_carrier_round: int = 8
    dual_price_negative_reduced_cost_threshold_m: float = -1e-6
    contract_net_rounds: int = 2
    contract_net_max_requests_per_carrier_round: int = 12
    contract_request_base_payload_units: float = 2.0
    contract_request_payload_per_token_units: float = 1.0
    contract_bid_base_payload_units: float = 2.0
    contract_bid_payload_per_token_units: float = 1.0
    contract_award_base_payload_units: float = 1.0
    contract_award_payload_per_token_units: float = 1.0
    contract_net_request_policy: str = "single_task_current"
    contract_net_max_bundle_size: int = 4
    local_route_order_method: str = "nn_two_opt"
    local_alns_iterations: int = 16
    local_alns_random_seed: int = 20260716
    local_alns_removal_fraction: float = 0.22
    local_alns_min_removal_count: int = 1
    local_alns_max_removal_count: int = 12
    local_alns_initial_temperature_m: float = 600.0
    local_alns_cooling_rate: float = 0.94
    local_bid_workers: int = 1


@dataclass(frozen=True)
class PrivateTask:
    task_token: str
    owner: str
    planning_xy: tuple[float, float]
    uncertainty_radius_m: float
    region: int
    service_demand: float = 1.0


@dataclass(frozen=True)
class PublicOffer:
    task_token: str
    owner: str
    coarse_region: int
    coarse_xy: tuple[float, float]
    uncertainty_radius_m: float
    service_demand: float = 1.0
    delegation_allowed: bool = True
    reserve_compensation_m: float = 0.0
    pre_award_detail_level: str = "coarse_grid_offer"
    payload_units: float = 4.0


@dataclass(frozen=True)
class VisibilityAudit:
    agent_has_full_foreign_tasks: bool = False
    central_has_node_coordinates: bool = False
    central_has_full_task_table: bool = False
    central_all_node_solver_used: bool = False
    pre_award_foreign_detail_level: str = "coarse_grid_offer"
    post_award_disclosure_only: bool = True
    public_offer_payload_units: float = 0.0
    route_bid_payload_units: float = 0.0
    price_signal_payload_units: float = 0.0
    contract_message_payload_units: float = 0.0
    post_award_disclosure_payload_units: float = 0.0
    planning_leakage: int = 0


@dataclass(frozen=True)
class AgentView:
    carrier: str
    depot_xy: tuple[float, float]
    own_private_tasks: dict[str, PrivateTask]
    foreign_public_offers: dict[str, PublicOffer]
    visibility_audit: VisibilityAudit
    # Preserve original ownership after a transferred task is relabelled in
    # an executor-local view so delegation cost remains auditable in workers.
    original_owner_by_token: Mapping[str, str] | None = None


@dataclass(frozen=True)
class SubmittedRouteBid:
    bid_id: str
    carrier: str
    covered_tokens: tuple[str, ...]
    planned_route_tokens: tuple[str, ...]
    depot_xy: tuple[float, float]
    quoted_cost_m: float
    local_route_length_m: float
    risk_cost_m: float
    disclosure_cost_m: float
    communication_cost_m: float
    fixed_route_cost_m: float
    communication_payload_units: float
    route_feasible: bool = True
    continuous_route_feasible: bool = True
    local_route_solver: str = "legacy"
    local_route_solver_iterations: int = 0
    pre_award_geometry_visible_to_central: bool = False


@dataclass(frozen=True)
class RouteBidRequest:
    """One deterministic carrier-local route-pricing job.

    The request contains only the already-authorized agent view.  It is kept
    separate from route evaluation so many independent route jobs can later be
    flattened into one process pool without exposing planning geometry to the
    central exact-cover solver.
    """

    view: AgentView
    config: ProgressiveBiddingConfig
    covered_tokens: tuple[str, ...]
    column_index: int
    rejection_is_error: bool = False
    initial_route_tokens: tuple[str, ...] = tuple()


@dataclass(frozen=True)
class EvaluatedRouteBidRequest:
    request: RouteBidRequest
    bid: SubmittedRouteBid | None


@dataclass(frozen=True)
class AwardedTaskDisclosure:
    task_token: str
    owner: str
    executor: str
    disclosure_stage: str = "post_award_only"
    delivery_detail_available: bool = True
    payload_units: float = 2.0


def _view_proxy_tasks(view: AgentView) -> dict[str, Task]:
    proxy: dict[str, Task] = {}
    for token, task in view.own_private_tasks.items():
        proxy[token] = Task(
            task_id=token,
            owner=task.owner,
            planning_xy=task.planning_xy,
            true_xy=task.planning_xy,
            uncertainty_radius_m=float(task.uncertainty_radius_m),
            region=int(task.region),
        )
    for token, offer in view.foreign_public_offers.items():
        proxy[token] = Task(
            task_id=token,
            owner=offer.owner,
            planning_xy=offer.coarse_xy,
            true_xy=offer.coarse_xy,
            uncertainty_radius_m=float(offer.uncertainty_radius_m),
            region=int(offer.coarse_region),
        )
    return proxy


def _bid_payload_units(task_count: int, config: ProgressiveBiddingConfig) -> float:
    return float(config.route_bid_base_payload_units) + float(task_count) * float(
        config.route_bid_payload_per_token_units
    )


def _submitted_bid_from_column(
    column: RouteColumn,
    *,
    carrier: str,
    depot_xy: tuple[float, float],
    config: ProgressiveBiddingConfig,
    local_route_solver: str,
    local_route_solver_iterations: int,
) -> SubmittedRouteBid:
    return SubmittedRouteBid(
        bid_id=str(column.column_id),
        carrier=str(carrier),
        covered_tokens=tuple(column.covered_tasks),
        planned_route_tokens=tuple(column.planned_route),
        depot_xy=(float(depot_xy[0]), float(depot_xy[1])),
        quoted_cost_m=float(column.total_planning_cost_m),
        local_route_length_m=float(column.planned_route_length_m),
        risk_cost_m=float(column.risk_cost_m),
        disclosure_cost_m=float(column.disclosure_cost_m),
        communication_cost_m=float(column.communication_cost_m),
        fixed_route_cost_m=float(column.fixed_route_cost_m),
        communication_payload_units=_bid_payload_units(len(column.covered_tasks), config),
        local_route_solver=str(local_route_solver),
        local_route_solver_iterations=int(local_route_solver_iterations),
    )


def _make_priced_bid(
    view: AgentView,
    task_ids: tuple[str, ...],
    local_tasks: dict[str, Task],
    *,
    task_prices: dict[str, float] | None,
    column_index: int,
    config: ProgressiveBiddingConfig,
    initial_route_tokens: tuple[str, ...] = tuple(),
) -> tuple[SubmittedRouteBid, float] | None:
    ordered = tuple(sorted(set(task_ids)))
    if not ordered or len(ordered) > int(config.max_tasks_per_route):
        return None
    agent = Agent(
        agent_id=f"{view.carrier}_progressive",
        carrier=view.carrier,
        region=-1,
        depot_xy=view.depot_xy,
    )
    route_method = str(config.local_route_order_method)
    if route_method not in {
        "nn_two_opt",
        "alns_over_5",
        "alns_quality_over_5",
    }:
        raise ValueError(f"unknown local_route_order_method: {route_method}")
    planned_route_override = None
    local_route_solver = "exact" if len(ordered) <= 5 else "nn_two_opt"
    local_route_solver_iterations = 0
    if len(ordered) > 5 and route_method in {
        "alns_over_5",
        "alns_quality_over_5",
    }:
        from farco.kernels.local_alns import LocalAlnsConfig, alns_planning_order

        alns_config = LocalAlnsConfig(
            iterations=int(config.local_alns_iterations),
            random_seed=int(config.local_alns_random_seed),
            removal_fraction=float(config.local_alns_removal_fraction),
            min_removal_count=int(config.local_alns_min_removal_count),
            max_removal_count=int(config.local_alns_max_removal_count),
            initial_temperature_m=float(config.local_alns_initial_temperature_m),
            cooling_rate=float(config.local_alns_cooling_rate),
        )
        if route_method == "alns_quality_over_5":
            from n_carrier_local_alns_quality import quality_alns_planning_order

            planned_route_override = quality_alns_planning_order(
                ordered,
                {token: local_tasks[token].planning_xy for token in ordered},
                view.depot_xy,
                alns_config,
                route_seed=f"{view.carrier}|{column_index}|{'|'.join(ordered)}",
                initial_order=tuple(initial_route_tokens),
            )
            local_route_solver = "alns_quality_warm" if initial_route_tokens else "alns_quality"
        else:
            planned_route_override = alns_planning_order(
                ordered,
                {token: local_tasks[token].planning_xy for token in ordered},
                view.depot_xy,
                alns_config,
                route_seed=f"{view.carrier}|{column_index}|{'|'.join(ordered)}",
            )
            local_route_solver = "alns"
        local_route_solver_iterations = int(alns_config.iterations)
    column = make_route_column(
        agent,
        ordered,
        local_tasks,
        task_prices=task_prices,
        column_index=column_index,
        fixed_route_cost_m=float(config.vehicle_fixed_cost_m),
        risk_weight=float(config.risk_weight),
        disclosure_per_foreign_task_m=float(config.disclosure_per_foreign_task_m),
        communication_cost_m=float(config.communication_cost_m),
        planned_route_override=planned_route_override,
        original_owner_by_token=view.original_owner_by_token,
    )
    return (
        _submitted_bid_from_column(
            column,
            carrier=view.carrier,
            depot_xy=view.depot_xy,
            config=config,
            local_route_solver=local_route_solver,
            local_route_solver_iterations=local_route_solver_iterations,
        ),
        float(column.reduced_cost_m),
    )


def _make_bid(
    view: AgentView,
    task_ids: tuple[str, ...],
    local_tasks: dict[str, Task],
    *,
    column_index: int,
    config: ProgressiveBiddingConfig,
    initial_route_tokens: tuple[str, ...] = tuple(),
) -> SubmittedRouteBid | None:
    priced = _make_priced_bid(
        view,
        task_ids,
        local_tasks,
        task_prices=None,
        column_index=column_index,
        config=config,
        initial_route_tokens=tuple(initial_route_tokens),
    )
    if priced is None:
        return None
    return priced[0]


def _deduplicate_bids(bids: Iterable[SubmittedRouteBid]) -> tuple[SubmittedRouteBid, ...]:
    best_by_key: dict[tuple[str, tuple[str, ...]], SubmittedRouteBid] = {}
    for bid in bids:
        key = (bid.carrier, tuple(sorted(bid.covered_tokens)))
        previous = best_by_key.get(key)
        if previous is None or bid.quoted_cost_m < previous.quoted_cost_m:
            best_by_key[key] = bid
    return tuple(
        sorted(
            best_by_key.values(),
            key=lambda bid: (bid.carrier, bid.quoted_cost_m, len(bid.covered_tokens), bid.bid_id),
        )
    )


def evaluate_route_bid_request(request: RouteBidRequest) -> EvaluatedRouteBidRequest:
    """Evaluate one pickle-safe route request using only its carrier-local view."""

    local_tasks = _view_proxy_tasks(request.view)
    bid = _make_bid(
        request.view,
        request.covered_tokens,
        local_tasks,
        column_index=int(request.column_index),
        config=request.config,
        initial_route_tokens=tuple(request.initial_route_tokens),
    )
    return EvaluatedRouteBidRequest(request=request, bid=bid)


def evaluate_route_bid_request_with_local_tasks(
    request: RouteBidRequest,
    local_tasks: dict[str, Task],
) -> EvaluatedRouteBidRequest:
    """Evaluate a request using an already materialized local task proxy.

    The legacy entry point rebuilds the proxy task dictionary for every route
    request.  This equivalent entry point lets one carrier-local worker reuse
    that immutable planning-only view while retaining the exact bid builder,
    seed and column index semantics.
    """

    bid = _make_bid(
        request.view,
        request.covered_tokens,
        local_tasks,
        column_index=int(request.column_index),
        config=request.config,
        initial_route_tokens=tuple(request.initial_route_tokens),
    )
    return EvaluatedRouteBidRequest(request=request, bid=bid)


def deduplicate_route_bids(
    bids: Iterable[SubmittedRouteBid],
) -> tuple[SubmittedRouteBid, ...]:
    """Expose the frozen deterministic route-bid deduplication rule."""
    return _deduplicate_bids(bids)
