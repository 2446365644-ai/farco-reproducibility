"""Build and evaluate route-level alternatives for carrier assignments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
from farco.kernels.adapted_baselines import _assignment_views
from farco.kernels.coalition_runner import CoalitionScenario
from farco.kernels.multi_manager_contract_net import _assignment_from_plan, _carriers, _owner_map
from farco.kernels.route_bidding_protocol import build_n_carrier_agent_views
from farco.kernels.route_bids import (
    AgentView,
    PrivateTask,
    RouteBidRequest,
    SubmittedRouteBid,
    evaluate_route_bid_request,
)

C3_RD_METHOD_ID = "n_carrier_c3_route_decomposition_scale_pilot_20260723"


@dataclass(frozen=True)
class C3RouteDecompositionConfig:
    method_id: str = C3_RD_METHOD_ID
    contract_net_rounds: int = 2
    contract_net_requests_per_owner_round: int = 12
    partner_cap: int = 4
    base_partition_count: int = 2
    local_partition_count: int = 2
    neighbor_routes_per_side: int = 1
    maximum_affected_route_count: int = 4
    maximum_local_subproblem_tasks: int = 240
    candidate_bundle_limit: int = 8
    candidate_route_bid_limit: int = 64
    minimum_bundle_gain_m: float = 1e-8
    planning_fallback_tolerance_m: float = 1e-8
    route_method: str = "alns_over_5"
    central_winner_determination: str = "coordinate_free_exact_cover"
    hidden_true_coordinate_usage: str = "final_evaluation_only_after_plan_freeze"

    def __post_init__(self) -> None:
        positive = (
            self.contract_net_rounds,
            self.contract_net_requests_per_owner_round,
            self.partner_cap,
            self.base_partition_count,
            self.local_partition_count,
            self.maximum_affected_route_count,
            self.maximum_local_subproblem_tasks,
            self.candidate_bundle_limit,
            self.candidate_route_bid_limit,
        )
        if any(int(value) <= 0 for value in positive):
            raise ValueError("all C3-RD budgets must be positive")
        if int(self.neighbor_routes_per_side) not in (0, 1):
            raise ValueError("Each side may contribute at most one neighbouring route")
        if int(self.maximum_affected_route_count) > 4:
            raise ValueError("affected-route decomposition is capped at four routes")
        if self.route_method not in {"alns_over_5", "alns_quality_over_5"}:
            raise ValueError("C3-RD requires a local ALNS route method")
        if self.central_winner_determination != "coordinate_free_exact_cover":
            raise ValueError("unsupported central winner determination")


FROZEN_C3_RD_PILOT_CONFIG = C3RouteDecompositionConfig()


def _distance(left: tuple[float, float], right: tuple[float, float]) -> float:
    return float(math.hypot(float(left[0]) - float(right[0]), float(left[1]) - float(right[1])))


def _balanced_angular_chunks(
    view: AgentView,
    tokens: Sequence[str],
    *,
    route_count: int,
    partition_index: int,
    partition_count: int,
) -> tuple[tuple[str, ...], ...]:
    ordered_tokens = tuple(sorted(map(str, tokens)))
    if not ordered_tokens:
        return tuple()
    if int(route_count) <= 0 or int(route_count) > len(ordered_tokens):
        raise ValueError("invalid local route count")
    depot = tuple(map(float, view.depot_xy))
    angular = tuple(
        sorted(
            ordered_tokens,
            key=lambda token: (
                math.atan2(
                    float(view.own_private_tasks[token].planning_xy[1]) - depot[1],
                    float(view.own_private_tasks[token].planning_xy[0]) - depot[0],
                ),
                _distance(view.own_private_tasks[token].planning_xy, depot),
                token,
            ),
        )
    )
    if int(partition_index) > 0:
        average = len(angular) / float(route_count)
        shift = max(
            1,
            int(round(average * int(partition_index) / max(int(partition_count), 1))),
        )
        shift %= len(angular)
        angular = angular[shift:] + angular[:shift]
    quotient, remainder = divmod(len(angular), int(route_count))
    chunks: list[tuple[str, ...]] = []
    start = 0
    for index in range(int(route_count)):
        size = quotient + (1 if index < remainder else 0)
        chunk = tuple(sorted(angular[start : start + size]))
        start += size
        if not chunk:
            raise AssertionError("empty local route chunk")
        chunks.append(chunk)
    if start != len(angular):
        raise AssertionError("local route partition is incomplete")
    return tuple(chunks)


def _evaluate_partition_bundle(
    view: AgentView,
    scenario: CoalitionScenario,
    tokens: Sequence[str],
    *,
    route_count: int,
    partition_count: int,
    lane: str,
    route_method: str,
    route_pool: object | None = None,
) -> tuple[tuple[SubmittedRouteBid, ...], int]:
    token_set = set(map(str, tokens))
    if not token_set:
        return tuple(), 0
    if not token_set <= set(view.own_private_tasks):
        raise ValueError("local partition contains an unauthorized task")
    capacity = int(scenario.protocol_config.max_tasks_per_route)
    if int(route_count) > int(scenario.resource_limits_by_carrier[view.carrier].max_couriers):
        raise ValueError("local partition exceeds executor courier capacity")
    seeded_config = replace(
        scenario.protocol_config,
        local_bid_workers=1,
        local_route_order_method=str(route_method),
    )
    candidates_by_partition: dict[int, list[SubmittedRouteBid]] = {}
    requests: list[RouteBidRequest] = []
    request_meta: list[tuple[int, int, tuple[str, ...]]] = []
    for partition_index in range(int(partition_count)):
        chunks = _balanced_angular_chunks(
            view,
            tuple(sorted(token_set)),
            route_count=int(route_count),
            partition_index=int(partition_index),
            partition_count=int(partition_count),
        )
        if any(len(chunk) > capacity for chunk in chunks):
            continue
        for chunk_index, chunk in enumerate(chunks):
            column_index = (
                100000 * int(partition_index) + 1000 * int(route_count) + int(chunk_index)
            )
            token_tuple = tuple(chunk)
            requests.append(
                RouteBidRequest(
                    view=view,
                    config=seeded_config,
                    covered_tokens=token_tuple,
                    column_index=int(column_index),
                    rejection_is_error=True,
                )
            )
            request_meta.append((int(partition_index), int(chunk_index), token_tuple))
    if route_pool is not None and hasattr(route_pool, "evaluate"):
        evaluated_rows = tuple(route_pool.evaluate(tuple(requests)))
    else:
        evaluated_rows = tuple(evaluate_route_bid_request(request) for request in requests)
    if len(evaluated_rows) != len(request_meta):
        raise AssertionError("partition route pool returned an incomplete result")
    for (partition_index, chunk_index, _token_tuple), evaluated in zip(
        request_meta, evaluated_rows
    ):
        if evaluated.bid is None:
            raise AssertionError("C3-RD local ALNS route was rejected")
        candidates_by_partition.setdefault(partition_index, []).append(
            replace(
                evaluated.bid,
                bid_id=(
                    f"c3rd_{lane}__p{partition_index:02d}__"
                    f"r{chunk_index:02d}__{evaluated.bid.bid_id}"
                ),
            )
        )
    candidates: list[tuple[float, tuple[SubmittedRouteBid, ...], int]] = []
    for partition_index in range(int(partition_count)):
        bids = tuple(candidates_by_partition.get(partition_index, ()))
        if not bids:
            continue
        covered = [token for bid in bids for token in bid.covered_tokens]
        if len(covered) != len(token_set) or set(covered) != token_set:
            raise AssertionError("C3-RD local bundle is not an exact cover")
        candidates.append((sum(bid.quoted_cost_m for bid in bids), bids, partition_index))
    if not candidates:
        raise ValueError("no capacity-feasible C3-RD partition bundle")
    _, selected, _ = min(candidates, key=lambda row: (row[0], row[2]))
    return selected, int(len(requests))


def _best_assignment_bundle(
    views: Mapping[str, AgentView],
    assignment: Mapping[str, set[str]],
    scenario: CoalitionScenario,
    *,
    partition_count: int,
    lane: str,
    route_method: str,
    route_pool: object | None = None,
) -> tuple[tuple[SubmittedRouteBid, ...], int]:
    capacity = int(scenario.protocol_config.max_tasks_per_route)
    rows: list[SubmittedRouteBid] = []
    jobs = 0
    for carrier in sorted(views):
        tokens = tuple(sorted(assignment[carrier]))
        route_count = int(math.ceil(len(tokens) / float(capacity))) if tokens else 0
        if not tokens:
            continue
        bundle, used = _evaluate_partition_bundle(
            views[carrier],
            scenario,
            tokens,
            route_count=route_count,
            partition_count=int(partition_count),
            lane=f"{lane}_{carrier}",
            route_method=str(route_method),
            route_pool=route_pool,
        )
        rows.extend(bundle)
        jobs += used
    covered = [token for bid in rows for token in bid.covered_tokens]
    expected = set(_owner_map(scenario))
    if len(covered) != len(expected) or set(covered) != expected:
        raise AssertionError("C3-RD assignment bundle is not an exact global cover")
    return tuple(rows), int(jobs)


def _selected_bids(plan) -> tuple[SubmittedRouteBid, ...]:
    by_id = {bid.bid_id: bid for bid in plan.submitted_bids}
    return tuple(by_id[bid_id] for bid_id in plan.selected_bid_ids)


def _route_centroid(order: Sequence[str], view: AgentView) -> tuple[float, float]:
    if not order:
        return tuple(map(float, view.depot_xy))
    points = [view.own_private_tasks[str(token)].planning_xy for token in order]
    return (
        float(sum(point[0] for point in points) / len(points)),
        float(sum(point[1] for point in points) / len(points)),
    )


def _nearest_route_ids(
    bids: Sequence[SubmittedRouteBid],
    view: AgentView,
    anchor: tuple[float, float],
    *,
    count: int,
    excluded: set[str] | None = None,
) -> tuple[str, ...]:
    excluded_ids = set() if excluded is None else set(excluded)
    ranked = sorted(
        (
            _distance(_route_centroid(bid.planned_route_tokens, view), anchor),
            str(bid.bid_id),
        )
        for bid in bids
        if bid.bid_id not in excluded_ids
    )
    return tuple(bid_id for _, bid_id in ranked[: int(count)])


def _authorized_candidate_views(
    scenario: CoalitionScenario,
    incumbent_assignment: Mapping[str, set[str]],
    candidate_assignment: Mapping[str, set[str]],
) -> Mapping[str, AgentView]:
    """Retain awarded detail and use only public coarse offers for new tasks."""

    incumbent_views = _assignment_views(scenario, incumbent_assignment)
    private: dict[str, dict[str, PrivateTask]] = {carrier: {} for carrier in _carriers(scenario)}
    for executor in _carriers(scenario):
        for token in sorted(candidate_assignment[executor]):
            if token in incumbent_assignment[executor]:
                task = incumbent_views[executor].own_private_tasks[token]
                private[executor][token] = replace(task, owner=str(executor))
                continue
            offer = scenario.public_offers_by_recipient[executor].get(token)
            if offer is None:
                raise ValueError(f"missing authorized public offer for {token}")
            private[executor][token] = PrivateTask(
                task_token=str(token),
                owner=str(executor),
                planning_xy=tuple(map(float, offer.coarse_xy)),
                uncertainty_radius_m=float(offer.uncertainty_radius_m),
                region=int(offer.coarse_region),
            )
    return build_n_carrier_agent_views(
        carrier_ids=_carriers(scenario),
        private_tasks_by_carrier=private,
        public_offers_by_recipient={carrier: {} for carrier in _carriers(scenario)},
        depot_by_carrier=scenario.depot_by_carrier,
        original_owner_by_token=_owner_map(scenario),
    )


def _build_local_replacement_bundle(
    scenario: CoalitionScenario,
    base_plan,
    incumbent_assignment: Mapping[str, set[str]],
    proposal,
    *,
    candidate_index: int,
    config: C3RouteDecompositionConfig,
    route_pool: object | None = None,
) -> tuple[tuple[SubmittedRouteBid, ...], tuple[str, ...], int, int, dict[str, object]]:
    manager = str(proposal.manager)
    contractor = str(proposal.contractor)
    transferred = set(map(str, proposal.task_tokens))
    if not transferred or not transferred <= set(incumbent_assignment[manager]):
        raise ValueError("proposal no longer belongs to its manager")
    base_selected = _selected_bids(base_plan)
    by_carrier = {
        carrier: tuple(bid for bid in base_selected if bid.carrier == carrier)
        for carrier in _carriers(scenario)
    }
    containing = [bid for bid in by_carrier[manager] if transferred <= set(bid.covered_tokens)]
    if len(containing) != 1:
        raise ValueError("proposal is not contained in exactly one manager route")
    source = containing[0]
    candidate_assignment = {
        carrier: set(tokens) for carrier, tokens in incumbent_assignment.items()
    }
    candidate_assignment[manager].difference_update(transferred)
    candidate_assignment[contractor].update(transferred)
    incumbent_views = _assignment_views(scenario, incumbent_assignment)
    views = _authorized_candidate_views(scenario, incumbent_assignment, candidate_assignment)

    source_ids = {source.bid_id}
    source_anchor = _route_centroid(source.planned_route_tokens, incumbent_views[manager])
    source_ids.update(
        _nearest_route_ids(
            by_carrier[manager],
            incumbent_views[manager],
            source_anchor,
            count=int(config.neighbor_routes_per_side),
            excluded=source_ids,
        )
    )
    transfer_anchor = (
        float(
            sum(views[contractor].own_private_tasks[token].planning_xy[0] for token in transferred)
            / len(transferred)
        ),
        float(
            sum(views[contractor].own_private_tasks[token].planning_xy[1] for token in transferred)
            / len(transferred)
        ),
    )
    target_ids = set(
        _nearest_route_ids(
            by_carrier[contractor],
            views[contractor],
            transfer_anchor,
            count=1,
        )
    )
    if not target_ids:
        raise ValueError("contractor has no incumbent route")
    target_anchor_bid = next(bid for bid in by_carrier[contractor] if bid.bid_id in target_ids)
    target_anchor = _route_centroid(target_anchor_bid.planned_route_tokens, views[contractor])
    target_ids.update(
        _nearest_route_ids(
            by_carrier[contractor],
            views[contractor],
            target_anchor,
            count=int(config.neighbor_routes_per_side),
            excluded=target_ids,
        )
    )
    affected_ids = tuple(sorted(source_ids | target_ids))
    if len(affected_ids) > int(config.maximum_affected_route_count):
        raise ValueError("candidate exceeds the affected-route cap")

    capacity = int(scenario.protocol_config.max_tasks_per_route)
    replacements: list[SubmittedRouteBid] = []
    local_jobs = 0
    local_task_total = 0
    for carrier, route_ids in ((manager, source_ids), (contractor, target_ids)):
        affected = [bid for bid in by_carrier[carrier] if bid.bid_id in route_ids]
        local_tokens = set(token for bid in affected for token in map(str, bid.covered_tokens))
        if carrier == manager:
            local_tokens.difference_update(transferred)
        else:
            local_tokens.update(transferred)
        local_task_total += len(local_tokens)
        new_route_count = int(math.ceil(len(local_tokens) / float(capacity))) if local_tokens else 0
        remaining_route_count = len(by_carrier[carrier]) - len(affected)
        if remaining_route_count + new_route_count > int(
            scenario.resource_limits_by_carrier[carrier].max_couriers
        ):
            raise ValueError("local replacement exceeds courier capacity")
        if local_tokens:
            bundle, jobs = _evaluate_partition_bundle(
                views[carrier],
                scenario,
                tuple(sorted(local_tokens)),
                route_count=new_route_count,
                partition_count=int(config.local_partition_count),
                lane=f"alt{candidate_index:02d}_{manager}_{contractor}_{carrier}",
                route_method=str(config.route_method),
                route_pool=route_pool,
            )
            replacements.extend(bundle)
            local_jobs += jobs
    if local_task_total > int(config.maximum_local_subproblem_tasks):
        raise ValueError("candidate exceeds the local subproblem task cap")
    covered_old = {
        token
        for bid in base_selected
        if bid.bid_id in set(affected_ids)
        for token in map(str, bid.covered_tokens)
    }
    covered_new = [token for bid in replacements for token in bid.covered_tokens]
    if len(covered_new) != len(covered_old) or set(covered_new) != covered_old:
        raise AssertionError("replacement bundle does not exactly replace affected routes")
    prefixed = tuple(
        replace(
            bid,
            bid_id=f"c3rd_alt{candidate_index:02d}__{index:02d}__{bid.bid_id}",
        )
        for index, bid in enumerate(replacements)
    )
    removed_cost = sum(
        bid.quoted_cost_m for bid in base_selected if bid.bid_id in set(affected_ids)
    )
    new_cost = sum(bid.quoted_cost_m for bid in prefixed)
    audit = {
        "candidate_index": int(candidate_index),
        "manager": manager,
        "contractor": contractor,
        "task_tokens": sorted(transferred),
        "affected_route_ids": list(affected_ids),
        "affected_route_count": len(affected_ids),
        "local_subproblem_task_count": int(local_task_total),
        "removed_route_cost_m": float(removed_cost),
        "replacement_route_cost_m": float(new_cost),
        "planning_gain_m": float(removed_cost - new_cost),
        "new_route_count": len(prefixed),
        "local_alns_job_count": int(local_jobs),
        "planning_geometry": "awarded_detail_plus_new_public_coarse_offer",
        "hidden_true_coordinate_used": False,
    }
    return prefixed, affected_ids, int(local_jobs), int(local_task_total), audit


def _refine_selected_candidate_routes(
    scenario: CoalitionScenario,
    preliminary_plan,
    *,
    route_method: str,
) -> tuple[tuple[SubmittedRouteBid, ...], int]:
    assignment = _assignment_from_plan(scenario, preliminary_plan)
    detailed_views = _assignment_views(scenario, assignment)
    by_id = {bid.bid_id: bid for bid in preliminary_plan.submitted_bids}
    rows: list[SubmittedRouteBid] = []
    jobs = 0
    seeded_config = replace(
        scenario.protocol_config,
        local_bid_workers=1,
        local_route_order_method=str(route_method),
    )
    for index, bid_id in enumerate(preliminary_plan.selected_bid_ids):
        bid = by_id[bid_id]
        if not str(bid.bid_id).startswith("c3rd_alt"):
            rows.append(bid)
            continue
        evaluated = evaluate_route_bid_request(
            RouteBidRequest(
                view=detailed_views[bid.carrier],
                config=seeded_config,
                covered_tokens=tuple(sorted(map(str, bid.covered_tokens))),
                column_index=900000 + int(index),
                rejection_is_error=True,
                initial_route_tokens=tuple(map(str, bid.planned_route_tokens)),
            )
        )
        jobs += 1
        if evaluated.bid is None:
            raise AssertionError("post-award C3-RD route refinement failed")
        rows.append(
            replace(
                evaluated.bid,
                bid_id=f"c3rd_post__{index:02d}__{evaluated.bid.bid_id}",
            )
        )
    return tuple(rows), int(jobs)
