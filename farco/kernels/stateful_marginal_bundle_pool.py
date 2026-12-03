"""Estimate removal and insertion costs for groups of tasks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from farco.kernels.coalition_runner import CoalitionScenario
from farco.kernels.route_bids import AgentView

DIVERSE_METHOD_ID = "n_carrier_stateful_diverse_bundle_pool_20260719"
CONFLICT_METHOD_ID = "n_carrier_stateful_diverse_conflict_repair_20260719"


@dataclass(frozen=True)
class StatefulMarginalBundlePoolConfig:
    method_id: str = CONFLICT_METHOD_ID
    stateful_rounds: int = 2
    partner_cap: int = 4
    min_bundle_size: int = 2
    max_bundle_size: int = 4
    max_fragments_per_manager_round: int = 8
    max_quoted_proposals_per_round: int = 120
    max_accepted_bundles_per_round: int = 20
    maximum_managers_per_contractor: int = 4
    alternative_assignment_limit: int = 6
    minimum_diverse_assignment_count: int = 4
    complete_bundle_route_bid_limit: int = 160
    protocol_payload_multiplier_cap: float = 2.0
    minimum_marginal_gain_m: float = 1e-8
    minimum_complete_bundle_gain_m: float = 1e-8
    enable_diverse_bundle_pool: bool = True
    enable_integer_conflict_repair: bool = True
    candidate_geometry: str = "manager_private_plus_contractor_authorized_coarse"
    post_award_geometry: str = "awarded_executor_detailed_planning_only"
    central_winner_determination: str = "coordinate_free_exact_cover"
    hidden_true_coordinate_usage: str = "final_evaluation_only_after_plan_freeze"

    def __post_init__(self) -> None:
        positive = (
            self.stateful_rounds,
            self.partner_cap,
            self.min_bundle_size,
            self.max_bundle_size,
            self.max_fragments_per_manager_round,
            self.max_quoted_proposals_per_round,
            self.max_accepted_bundles_per_round,
            self.maximum_managers_per_contractor,
            self.alternative_assignment_limit,
            self.minimum_diverse_assignment_count,
            self.complete_bundle_route_bid_limit,
        )
        if any(int(value) <= 0 for value in positive):
            raise ValueError("all stateful bundle-pool budgets must be positive")
        if int(self.min_bundle_size) > int(self.max_bundle_size):
            raise ValueError("minimum bundle size exceeds maximum")
        if int(self.max_bundle_size) > 5:
            raise ValueError("stateful marginal fragments are capped at five tasks")
        if not 4 <= int(self.alternative_assignment_limit) <= 8:
            raise ValueError("the diverse full-bundle pool must target 4--8 assignments")
        if int(self.minimum_diverse_assignment_count) > int(self.alternative_assignment_limit):
            raise ValueError("minimum diverse count exceeds assignment limit")
        if not 1.0 < float(self.protocol_payload_multiplier_cap) <= 2.0:
            raise ValueError("protocol payload multiplier must be in (1, 2]")
        if self.central_winner_determination != "coordinate_free_exact_cover":
            raise ValueError("unsupported central winner determination")


DIVERSE_BUNDLE_CONFIG = StatefulMarginalBundlePoolConfig(
    method_id=DIVERSE_METHOD_ID,
    enable_diverse_bundle_pool=True,
    enable_integer_conflict_repair=False,
)


@dataclass(frozen=True)
class StatefulProposal:
    round_id: int
    manager: str
    contractor: str
    task_tokens: tuple[str, ...]
    removal_saving_m: float
    insertion_cost_m: float
    marginal_gain_m: float


def _route_length(
    order: Sequence[str],
    depot: tuple[float, float],
    xy_by_token: Mapping[str, tuple[float, float]],
) -> float:
    if not order:
        return 0.0
    total = 0.0
    previous = tuple(map(float, depot))
    for token in order:
        point = tuple(map(float, xy_by_token[str(token)]))
        total += math.hypot(point[0] - previous[0], point[1] - previous[1])
        previous = point
    total += math.hypot(previous[0] - float(depot[0]), previous[1] - float(depot[1]))
    return float(total)


def _route_state(
    views: Mapping[str, AgentView],
    plan,
) -> tuple[dict[str, list[list[str]]], dict[str, dict[str, tuple[float, float]]]]:
    by_id = {bid.bid_id: bid for bid in plan.submitted_bids}
    routes = {carrier: [] for carrier in sorted(views)}
    xy = {
        carrier: {
            token: tuple(map(float, task.planning_xy))
            for token, task in views[carrier].own_private_tasks.items()
        }
        for carrier in sorted(views)
    }
    for bid_id in plan.selected_bid_ids:
        bid = by_id[bid_id]
        order = list(map(str, bid.planned_route_tokens))
        if set(order) != set(map(str, bid.covered_tokens)):
            raise AssertionError("selected local route order is not a complete cover")
        routes[str(bid.carrier)].append(order)
    for carrier in routes:
        routes[carrier].sort(key=lambda order: (len(order), tuple(order)))
    return routes, xy


def _removal_quote(
    *,
    manager: str,
    tokens: tuple[str, ...],
    routes: Mapping[str, list[list[str]]],
    xy: Mapping[str, Mapping[str, tuple[float, float]]],
    scenario: CoalitionScenario,
) -> float | None:
    token_set = set(tokens)
    containing = [
        (index, order) for index, order in enumerate(routes[manager]) if token_set <= set(order)
    ]
    if len(containing) != 1:
        return None
    _, order = containing[0]
    reduced = [token for token in order if token not in token_set]
    depot = scenario.depot_by_carrier[manager]
    saving = _route_length(order, depot, xy[manager]) - _route_length(reduced, depot, xy[manager])
    if not reduced:
        saving += float(scenario.protocol_config.vehicle_fixed_cost_m)
        saving += float(scenario.protocol_config.communication_cost_m)
    return float(saving)


def _best_insertion(
    *,
    contractor: str,
    tokens: tuple[str, ...],
    routes: Mapping[str, list[list[str]]],
    xy: Mapping[str, Mapping[str, tuple[float, float]]],
    scenario: CoalitionScenario,
) -> tuple[float, list[list[str]], dict[str, tuple[float, float]]] | None:
    local_xy = dict(xy[contractor])
    for token in tokens:
        offer = scenario.public_offers_by_recipient[contractor].get(token)
        if offer is None:
            return None
        local_xy[token] = tuple(map(float, offer.coarse_xy))
    trial_routes = [list(order) for order in routes[contractor]]
    depot = tuple(map(float, scenario.depot_by_carrier[contractor]))
    route_cap = int(scenario.protocol_config.max_tasks_per_route)
    courier_cap = int(scenario.resource_limits_by_carrier[contractor].max_couriers)
    base_length = sum(_route_length(order, depot, local_xy) for order in trial_routes)
    base_route_count = len(trial_routes)
    # Insert the hardest token first; every tie is deterministic.
    ordered_tokens = sorted(
        tokens,
        key=lambda token: (
            -math.hypot(local_xy[token][0] - depot[0], local_xy[token][1] - depot[1]),
            token,
        ),
    )
    for token in ordered_tokens:
        best: tuple[float, int, int] | None = None
        for route_index, order in enumerate(trial_routes):
            if len(order) >= route_cap:
                continue
            old = _route_length(order, depot, local_xy)
            for position in range(len(order) + 1):
                candidate = order[:position] + [token] + order[position:]
                delta = _route_length(candidate, depot, local_xy) - old
                row = (float(delta), route_index, position)
                if best is None or row < best:
                    best = row
        if len(trial_routes) < courier_cap:
            new_delta = (
                _route_length([token], depot, local_xy)
                + float(scenario.protocol_config.vehicle_fixed_cost_m)
                + float(scenario.protocol_config.communication_cost_m)
            )
            row = (float(new_delta), len(trial_routes), 0)
            if best is None or row < best:
                best = row
        if best is None:
            return None
        _, route_index, position = best
        if route_index == len(trial_routes):
            trial_routes.append([token])
        else:
            trial_routes[route_index].insert(position, token)
    new_length = sum(_route_length(order, depot, local_xy) for order in trial_routes)
    new_route_count = len(trial_routes) - base_route_count
    incremental = new_length - base_length
    incremental += new_route_count * float(scenario.protocol_config.vehicle_fixed_cost_m)
    incremental += new_route_count * float(scenario.protocol_config.communication_cost_m)
    incremental += len(tokens) * float(scenario.protocol_config.disclosure_per_foreign_task_m)
    return float(incremental), trial_routes, local_xy


def _manager_fragments(
    *,
    manager: str,
    routes: Mapping[str, list[list[str]]],
    owners: Mapping[str, str],
    config: StatefulMarginalBundlePoolConfig,
    scenario: CoalitionScenario,
    xy: Mapping[str, Mapping[str, tuple[float, float]]],
) -> tuple[tuple[str, ...], ...]:
    candidates: dict[tuple[str, ...], float] = {}
    for order in routes[manager]:
        own_order = [token for token in order if owners[token] == manager]
        for size in range(
            int(config.min_bundle_size),
            min(int(config.max_bundle_size), len(own_order)) + 1,
        ):
            for start in range(len(own_order) - size + 1):
                tokens = tuple(sorted(own_order[start : start + size]))
                saving = _removal_quote(
                    manager=manager,
                    tokens=tokens,
                    routes=routes,
                    xy=xy,
                    scenario=scenario,
                )
                if saving is not None:
                    candidates[tokens] = max(float(saving), candidates.get(tokens, -math.inf))
    ranked = sorted(
        candidates,
        key=lambda tokens: (-candidates[tokens], -len(tokens), tokens),
    )
    return tuple(ranked[: int(config.max_fragments_per_manager_round)])
