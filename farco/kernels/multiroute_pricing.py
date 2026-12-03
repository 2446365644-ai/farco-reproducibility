"""Generate complete route bids for a carrier's assigned tasks."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
import math
from time import perf_counter
from farco.kernels.adapted_baselines import (
    AdaptedBaselineResult,
    _assignment_views,
    _original_views,
    _single_task_migrations,
)
from farco.kernels.delegation_semantics import (
    assert_owner_map_unchanged,
    canonical_owner_map,
    original_owner_hash,
)
from farco.kernels.route_decomposition import (
    FROZEN_C3_RD_PILOT_CONFIG,
    _authorized_candidate_views,
    _best_assignment_bundle,
    _build_local_replacement_bundle,
    _evaluate_partition_bundle,
    _nearest_route_ids,
    _refine_selected_candidate_routes,
    _route_centroid,
    _selected_bids,
)
from farco.kernels.coalition_runner import CoalitionScenario
from farco.kernels.contract_net_insertion import (
    ContractNetSafeUnionLiteFastConfig,
    _contract_net_route_state_proposals,
)
from farco.kernels.contract_net_choices import RUNTIME_REUSE_ABLATION_CONFIG
from farco.kernels.multi_manager_contract_net import _assignment_from_plan, _carriers, _owner_map
from farco.kernels.route_bidding_protocol import plan_n_carrier_from_bid_sets
from farco.kernels.route_bidding_selection import validate_selected_bid_ids
from farco.kernels.route_bids import AgentView, SubmittedRouteBid

C3_AMRP_METHOD_ID = "n_carrier_c3_adaptive_multiroute_pricing_scale_pilot_20260723"


@dataclass(frozen=True)
class C3AdaptiveMultiRoutePricingConfig:
    method_id: str = C3_AMRP_METHOD_ID
    contract_net_rounds: int = 2
    contract_net_requests_per_owner_round: int = 12
    partner_cap: int = 4
    base_partition_count: int = 2
    candidate_bundle_limit: int = 8
    l1_candidate_limit: int = 4
    l2_candidate_limit: int = 2
    l3_candidate_limit: int = 2
    l1_route_limit: int = 2
    l1_task_limit: int = 120
    l2_route_limit: int = 4
    l2_task_limit: int = 240
    l1_iterations: int = 32
    l2_iterations: int = 64
    candidate_route_bid_limit: int = 64
    conflict_query_route_limit: int = 16
    pool_workers: int = 4
    planning_fallback_tolerance_m: float = 1e-8
    route_method: str = "alns_over_5"
    post_award_route_method: str = "alns_quality_over_5"
    central_winner_determination: str = "coordinate_free_exact_cover"
    hidden_true_coordinate_usage: str = "final_evaluation_only_after_plan_freeze"

    def __post_init__(self) -> None:
        values = (
            self.contract_net_rounds,
            self.contract_net_requests_per_owner_round,
            self.partner_cap,
            self.base_partition_count,
            self.candidate_bundle_limit,
            self.l1_candidate_limit,
            self.l2_candidate_limit,
            self.l3_candidate_limit,
            self.l1_route_limit,
            self.l1_task_limit,
            self.l2_route_limit,
            self.l2_task_limit,
            self.l1_iterations,
            self.l2_iterations,
            self.candidate_route_bid_limit,
            self.conflict_query_route_limit,
            self.pool_workers,
        )
        if any(int(value) <= 0 for value in values):
            raise ValueError("C3-AMRP budgets must be positive")
        if int(self.l1_route_limit) != 2 or int(self.l2_route_limit) != 4:
            raise ValueError("L1 requires two routes and L2 requires four routes")
        if (
            self.route_method != "alns_over_5"
            or self.post_award_route_method != "alns_quality_over_5"
        ):
            raise ValueError("Unexpected local pricing method in the routing configuration")
        if self.central_winner_determination != "coordinate_free_exact_cover":
            raise ValueError("only coordinate-free exact cover is permitted")


@dataclass(frozen=True)
class _Foundation:
    owners: Mapping[str, str]
    carriers: tuple[str, ...]
    owner_views: Mapping[str, AgentView]
    owner_bids: tuple[SubmittedRouteBid, ...]
    owner_plan: object
    contract_plan: object
    protected_plan: object
    incumbent_assignment: Mapping[str, set[str]]
    accepted_proposals: tuple[object, ...]
    proposal_audit: tuple[dict[str, object], ...]
    contract_payload: float
    proposal_payload: float
    base_local_alns_jobs: int
    protected_candidate_jobs: int
    protected_post_jobs: int


@dataclass(frozen=True)
class _BundleOption:
    proposal_index: int
    level: str
    manager: str
    contractor: str
    bids: tuple[SubmittedRouteBid, ...]
    planning_gain_m: float
    affected_route_count: int
    local_task_count: int
    local_alns_job_count: int
    signature: tuple[tuple[str, ...], ...]


def _emit(
    callback: Callable[[Mapping[str, object]], None] | None,
    stage: str,
    started: float,
    **extra: object,
) -> None:
    if callback is not None:
        callback({"stage": stage, "elapsed_sec": float(perf_counter() - started), **extra})


def _build_protected_foundation(
    scenario: CoalitionScenario,
    config: C3AdaptiveMultiRoutePricingConfig,
    *,
    started: float,
    callback: Callable[[Mapping[str, object]], None] | None,
    route_pool: object | None = None,
) -> _Foundation:
    """Rebuild C3-RD planning columns without reading true coordinates."""

    owners = canonical_owner_map(_owner_map(scenario))
    owner_hash = original_owner_hash(owners)
    carriers = _carriers(scenario)
    owner_assignment = {
        carrier: set(scenario.private_tasks_by_carrier[carrier]) for carrier in carriers
    }
    owner_views = _original_views(scenario)
    for view in owner_views.values():
        assert_owner_map_unchanged(owners, view.original_owner_by_token or {})
    owner_bids, owner_jobs = _best_assignment_bundle(
        owner_views,
        owner_assignment,
        scenario,
        partition_count=int(config.base_partition_count),
        lane="amrp_owner",
        route_method=str(config.route_method),
        route_pool=route_pool,
    )
    owner_plan = plan_n_carrier_from_bid_sets(
        views=owner_views,
        task_owner_by_token=owners,
        submitted_bids=owner_bids,
        owner_only_bids=owner_bids,
        config=scenario.protocol_config,
        carrier_resource_limits=scenario.resource_limits_by_carrier,
        time_limit_sec=float(scenario.time_limit_sec),
        local_bid_parallel_backend="c3amrp_protected_owner_state",
        local_bid_parallel_worker_count=1,
    )
    _emit(callback, "owner_state_complete", started, owner_local_alns_jobs=int(owner_jobs))

    (
        tentative_assignment,
        request_count,
        bid_count,
        award_count,
        awarded_tasks,
        contract_payload,
        completed_rounds,
    ) = _single_task_migrations(
        scenario,
        rounds=int(config.contract_net_rounds),
        max_requests_per_owner_round=int(config.contract_net_requests_per_owner_round),
        partner_cap=int(config.partner_cap),
    )
    tentative_views = _assignment_views(scenario, tentative_assignment)
    for view in tentative_views.values():
        assert_owner_map_unchanged(owners, view.original_owner_by_token or {})
    contract_bids, contract_jobs = _best_assignment_bundle(
        tentative_views,
        tentative_assignment,
        scenario,
        partition_count=int(config.base_partition_count),
        lane="amrp_contract",
        route_method=str(config.route_method),
        route_pool=route_pool,
    )
    contract_plan = plan_n_carrier_from_bid_sets(
        views=tentative_views,
        task_owner_by_token=owners,
        submitted_bids=tuple(owner_bids) + tuple(contract_bids),
        owner_only_bids=owner_bids,
        config=scenario.protocol_config,
        carrier_resource_limits=scenario.resource_limits_by_carrier,
        time_limit_sec=float(scenario.time_limit_sec),
        local_bid_parallel_backend="c3amrp_contract_net_incumbent",
        local_bid_parallel_worker_count=1,
    )
    if not validate_selected_bid_ids(
        contract_plan.selected_bid_ids,
        contract_plan.central_bids,
        contract_plan.all_task_tokens,
        contract_plan.carrier_resource_limits,
    ):
        raise AssertionError("C3-AMRP contract-net incumbent is not an exact cover")
    if original_owner_hash(owners) != owner_hash:
        raise AssertionError("original owner hash changed while building foundation")
    incumbent_assignment = _assignment_from_plan(scenario, contract_plan)
    contract_net = AdaptedBaselineResult(
        method="c3amrp_route_state_contract_net",
        execution=type("PlanExecution", (), {"plan": contract_plan})(),
        runtime_sec=0.0,
        request_count=int(request_count),
        bid_count=int(bid_count),
        award_count=int(award_count),
        awarded_task_count=int(awarded_tasks),
        rounds_completed=int(completed_rounds),
        message_payload_units=float(contract_payload),
        assignment_by_executor={
            carrier: tuple(sorted(tokens)) for carrier, tokens in incumbent_assignment.items()
        },
    )
    proposal_config: ContractNetSafeUnionLiteFastConfig = replace(
        RUNTIME_REUSE_ABLATION_CONFIG,
        partner_cap=int(config.partner_cap),
        max_accepted_bundles_per_round=int(config.candidate_bundle_limit),
    )
    accepted, proposal_audit, proposal_payload, _ = _contract_net_route_state_proposals(
        scenario, contract_net, proposal_config
    )
    _emit(
        callback, "contract_net_and_nomination_complete", started, nominated_proposals=len(accepted)
    )

    # The protected C3-RD route set is rebuilt exactly in planning space.  It
    # is never evaluated against hidden truth here.
    c3rd_config = replace(
        FROZEN_C3_RD_PILOT_CONFIG,
        candidate_bundle_limit=int(config.candidate_bundle_limit),
        candidate_route_bid_limit=int(config.candidate_route_bid_limit),
    )
    protected_admitted: list[SubmittedRouteBid] = []
    protected_jobs = 0
    for index, proposal in enumerate(accepted[: int(config.candidate_bundle_limit)]):
        try:
            bundle, _, jobs, _, audit = _build_local_replacement_bundle(
                scenario,
                contract_plan,
                incumbent_assignment,
                proposal,
                candidate_index=int(index),
                config=c3rd_config,
                route_pool=route_pool,
            )
            protected_jobs += int(jobs)
            if float(audit["planning_gain_m"]) > 1e-8 and len(protected_admitted) + len(
                bundle
            ) <= int(config.candidate_route_bid_limit):
                protected_admitted.extend(bundle)
        except (AssertionError, KeyError, ValueError):
            continue
    contract_selected = _selected_bids(contract_plan)
    preliminary = plan_n_carrier_from_bid_sets(
        views=owner_views,
        task_owner_by_token=owners,
        submitted_bids=tuple(owner_bids) + tuple(contract_selected) + tuple(protected_admitted),
        owner_only_bids=owner_bids,
        config=scenario.protocol_config,
        carrier_resource_limits=scenario.resource_limits_by_carrier,
        time_limit_sec=float(scenario.time_limit_sec),
        local_bid_parallel_backend="c3amrp_protected_c3rd_master",
        local_bid_parallel_worker_count=1,
    )
    refined, protected_post_jobs = _refine_selected_candidate_routes(
        scenario,
        preliminary,
        route_method=str(config.route_method),
    )
    post_award = plan_n_carrier_from_bid_sets(
        views=_original_views(scenario),
        task_owner_by_token=owners,
        submitted_bids=tuple(owner_bids) + tuple(contract_selected) + tuple(refined),
        owner_only_bids=owner_bids,
        config=scenario.protocol_config,
        carrier_resource_limits=scenario.resource_limits_by_carrier,
        time_limit_sec=float(scenario.time_limit_sec),
        local_bid_parallel_backend="c3amrp_protected_c3rd_post_award",
        local_bid_parallel_worker_count=1,
    )
    protected_plan = (
        contract_plan
        if float(post_award.selection.objective_value)
        > float(contract_plan.selection.objective_value)
        + float(config.planning_fallback_tolerance_m)
        else post_award
    )
    _emit(
        callback,
        "c3rd_protected_incumbent_complete",
        started,
        protected_planning_objective=float(protected_plan.selection.objective_value),
    )
    return _Foundation(
        owners=owners,
        carriers=carriers,
        owner_views=owner_views,
        owner_bids=tuple(owner_bids),
        owner_plan=owner_plan,
        contract_plan=contract_plan,
        protected_plan=protected_plan,
        incumbent_assignment=incumbent_assignment,
        accepted_proposals=tuple(accepted),
        proposal_audit=tuple(proposal_audit),
        contract_payload=float(contract_payload),
        proposal_payload=float(proposal_payload),
        base_local_alns_jobs=int(owner_jobs + contract_jobs),
        protected_candidate_jobs=int(protected_jobs),
        protected_post_jobs=int(protected_post_jobs),
    )


def _candidate_assignment(
    incumbent: Mapping[str, set[str]], proposal: object
) -> dict[str, set[str]]:
    assignment = {carrier: set(tokens) for carrier, tokens in incumbent.items()}
    manager = str(proposal.manager)
    contractor = str(proposal.contractor)
    transferred = set(map(str, proposal.task_tokens))
    if not transferred <= assignment[manager]:
        raise ValueError("proposal tasks are not held by manager")
    assignment[manager].difference_update(transferred)
    assignment[contractor].update(transferred)
    return assignment


def _proposal_rank(proposal: object) -> tuple[object, ...]:
    gain = float(proposal.marginal_gain_m)
    count = max(len(proposal.task_tokens), 1)
    return (
        0 if gain > 0 else 1,
        -gain,
        -(gain / count),
        len(proposal.task_tokens),
        proposal.manager,
        proposal.contractor,
        proposal.task_tokens,
    )


def _signature(bids: tuple[SubmittedRouteBid, ...]) -> tuple[tuple[str, ...], ...]:
    return tuple(sorted(tuple(sorted(map(str, bid.covered_tokens))) for bid in bids))


def _affected_ids(
    scenario: CoalitionScenario,
    base_plan: object,
    incumbent_assignment: Mapping[str, set[str]],
    proposal: object,
    *,
    expanded: bool,
) -> tuple[Mapping[str, AgentView], Mapping[str, tuple[str, ...]], int]:
    manager, contractor = str(proposal.manager), str(proposal.contractor)
    transferred = set(map(str, proposal.task_tokens))
    by_carrier: dict[str, list[SubmittedRouteBid]] = defaultdict(list)
    for bid in _selected_bids(base_plan):
        by_carrier[bid.carrier].append(bid)
    source_rows = [
        bid for bid in by_carrier[manager] if transferred <= set(map(str, bid.covered_tokens))
    ]
    if len(source_rows) != 1:
        raise ValueError("proposal is not contained in exactly one manager route")
    assignment = _candidate_assignment(incumbent_assignment, proposal)
    views = _authorized_candidate_views(scenario, incumbent_assignment, assignment)
    source = source_rows[0]
    source_ids = {source.bid_id}
    if expanded:
        anchor = _route_centroid(
            source.planned_route_tokens, _assignment_views(scenario, incumbent_assignment)[manager]
        )
        source_ids.update(
            _nearest_route_ids(
                by_carrier[manager],
                _assignment_views(scenario, incumbent_assignment)[manager],
                anchor,
                count=1,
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
        _nearest_route_ids(by_carrier[contractor], views[contractor], transfer_anchor, count=1)
    )
    if not target_ids:
        raise ValueError("contractor has no incumbent route")
    if expanded:
        target_bid = next(bid for bid in by_carrier[contractor] if bid.bid_id in target_ids)
        anchor = _route_centroid(target_bid.planned_route_tokens, views[contractor])
        target_ids.update(
            _nearest_route_ids(
                by_carrier[contractor],
                views[contractor],
                anchor,
                count=1,
                excluded=target_ids,
            )
        )
    ids = {manager: tuple(sorted(source_ids)), contractor: tuple(sorted(target_ids))}
    return views, ids, len(source_ids | target_ids)


def _l3_full_carrier_option(
    scenario: CoalitionScenario,
    foundation: _Foundation,
    proposal: object,
    *,
    proposal_index: int,
    route_method: str,
) -> _BundleOption:
    manager, contractor = str(proposal.manager), str(proposal.contractor)
    assignment = _candidate_assignment(foundation.incumbent_assignment, proposal)
    views = _authorized_candidate_views(scenario, foundation.incumbent_assignment, assignment)
    by_carrier: dict[str, list[SubmittedRouteBid]] = defaultdict(list)
    for bid in _selected_bids(foundation.contract_plan):
        by_carrier[bid.carrier].append(bid)
    capacity = int(scenario.protocol_config.max_tasks_per_route)
    rows: list[SubmittedRouteBid] = []
    jobs = 0
    old_covered: set[str] = set()
    for carrier in (manager, contractor):
        tokens = tuple(sorted(assignment[carrier]))
        route_count = int(math.ceil(len(tokens) / float(capacity))) if tokens else 0
        if route_count > int(scenario.resource_limits_by_carrier[carrier].max_couriers):
            raise ValueError("full reprice exceeds courier limit")
        old_covered.update(
            token for bid in by_carrier[carrier] for token in map(str, bid.covered_tokens)
        )
        if not tokens:
            continue
        bundle, used = _evaluate_partition_bundle(
            views[carrier],
            scenario,
            tokens,
            route_count=route_count,
            partition_count=2,
            lane=f"c3amrp_l3_{proposal_index:02d}_{carrier}",
            route_method=str(route_method),
        )
        jobs += int(used)
        for bid_index, bid in enumerate(bundle):
            rows.append(
                replace(
                    bid,
                    bid_id=f"c3amrp_l3_{proposal_index:02d}_{carrier}_{bid_index:02d}__{bid.bid_id}",
                )
            )
    covered = [token for bid in rows for token in map(str, bid.covered_tokens)]
    if len(covered) != len(old_covered) or set(covered) != old_covered:
        raise AssertionError("full reprice is not an exact carrier-pair cover")
    removed = float(
        sum(bid.quoted_cost_m for carrier in (manager, contractor) for bid in by_carrier[carrier])
    )
    cost = float(sum(bid.quoted_cost_m for bid in rows))
    return _BundleOption(
        proposal_index=int(proposal_index),
        level="L3",
        manager=manager,
        contractor=contractor,
        bids=tuple(rows),
        planning_gain_m=float(removed - cost),
        affected_route_count=int(
            sum(len(by_carrier[carrier]) for carrier in (manager, contractor))
        ),
        local_task_count=int(len(old_covered)),
        local_alns_job_count=int(jobs),
        signature=_signature(tuple(rows)),
    )
