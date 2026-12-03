"""Represent carrier bids, planning views and task disclosures."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from farco.kernels.route_bids import (
    AgentView,
    AwardedTaskDisclosure,
    PrivateTask,
    ProgressiveBiddingConfig,
    PublicOffer,
    SubmittedRouteBid,
    VisibilityAudit,
    deduplicate_route_bids,
)
from farco.kernels.delegation_semantics import canonical_owner_map, expected_delegation_cost_for_bid
from farco.kernels.route_columns import (
    MasterSolution,
    RouteColumn,
    Task,
    route_coverage_audit,
    route_length_for_order,
)


@dataclass(frozen=True)
class CarrierResourceLimit:
    max_couriers: int

    def __post_init__(self) -> None:
        if int(self.max_couriers) <= 0:
            raise ValueError("max_couriers must be positive")


@dataclass(frozen=True)
class NCarrierCentralRouteBid:
    bid_id: str
    executor: str
    covered_tokens: tuple[str, ...]
    owner_set: tuple[str, ...]
    quoted_cost_m: float
    courier_units: int
    communication_payload_units: float
    route_feasible: bool
    continuous_route_feasible: bool


@dataclass(frozen=True)
class NCarrierPlan:
    submitted_bids: tuple[SubmittedRouteBid, ...]
    central_bids: tuple[NCarrierCentralRouteBid, ...]
    selected_bid_ids: tuple[str, ...]
    selection: object
    own_only_fallback_bid_ids: tuple[str, ...]
    own_only_fallback_submitted_bids: tuple[SubmittedRouteBid, ...]
    own_only_fallback_central_bids: tuple[NCarrierCentralRouteBid, ...]
    all_task_tokens: tuple[str, ...]
    carrier_resource_limits: Mapping[str, CarrierResourceLimit]
    awarded_disclosures: tuple[AwardedTaskDisclosure, ...]
    visibility_audit: VisibilityAudit
    local_bid_parallel_backend: str = "serial"
    local_bid_parallel_worker_count: int = 1
    local_bid_parallel_fallback_count: int = 0
    local_bid_parallel_fallback_reason: str = ""


@dataclass(frozen=True)
class NCarrierEvaluatedResult:
    selected_bid_ids: tuple[str, ...]
    solution: MasterSolution
    delegation_task_counts: dict[str, dict[str, int]]


def _normalized_carrier_ids(carrier_ids: tuple[str, ...]) -> tuple[str, ...]:
    normalized = tuple(sorted({str(carrier) for carrier in carrier_ids}))
    if not normalized:
        raise ValueError("carrier_ids must be non-empty")
    if len(normalized) != len(carrier_ids):
        raise ValueError("carrier_ids must be unique")
    return normalized


def build_n_carrier_agent_views(
    *,
    carrier_ids: tuple[str, ...],
    private_tasks_by_carrier: Mapping[str, Mapping[str, PrivateTask]],
    public_offers_by_recipient: Mapping[str, Mapping[str, PublicOffer]],
    depot_by_carrier: Mapping[str, tuple[float, float]],
    original_owner_by_token: Mapping[str, object] | None = None,
) -> dict[str, AgentView]:
    carriers = _normalized_carrier_ids(carrier_ids)
    if set(private_tasks_by_carrier) != set(carriers):
        raise ValueError("private_tasks_by_carrier keys must match carrier_ids")
    if set(public_offers_by_recipient) != set(carriers):
        raise ValueError("public_offers_by_recipient keys must match carrier_ids")
    if set(depot_by_carrier) != set(carriers):
        raise ValueError("depot_by_carrier keys must match carrier_ids")

    views: dict[str, AgentView] = {}
    inferred_owner_by_token = {
        token: str(task.owner)
        for carrier in carriers
        for token, task in private_tasks_by_carrier[carrier].items()
    }
    for carrier in carriers:
        for token, offer in public_offers_by_recipient[carrier].items():
            inferred_owner_by_token.setdefault(token, str(offer.owner))
    owner_map = canonical_owner_map(
        inferred_owner_by_token if original_owner_by_token is None else original_owner_by_token
    )
    expected_tokens = set(inferred_owner_by_token)
    if set(owner_map) != expected_tokens:
        raise ValueError("original-owner map must cover exactly all visible task tokens")
    for carrier in carriers:
        own_private = dict(private_tasks_by_carrier[carrier])
        foreign_public = dict(public_offers_by_recipient[carrier])
        for token, task in own_private.items():
            if str(task.owner) != carrier:
                raise ValueError(f"private task owner mismatch for {token}")
        for token, offer in foreign_public.items():
            if str(offer.owner) == carrier:
                raise ValueError(f"public offer for {token} is not foreign")
            if token in own_private:
                raise ValueError(f"token {token} appears as private and public")
        views[carrier] = AgentView(
            carrier=carrier,
            depot_xy=(
                float(depot_by_carrier[carrier][0]),
                float(depot_by_carrier[carrier][1]),
            ),
            own_private_tasks=own_private,
            foreign_public_offers=foreign_public,
            visibility_audit=VisibilityAudit(
                public_offer_payload_units=float(
                    sum(offer.payload_units for offer in foreign_public.values())
                )
            ),
            original_owner_by_token=owner_map,
        )
    return views


def to_n_carrier_central_bids(
    submitted_bids: tuple[SubmittedRouteBid, ...],
    task_owner_by_token: Mapping[str, str],
) -> tuple[NCarrierCentralRouteBid, ...]:
    central: list[NCarrierCentralRouteBid] = []
    for bid in submitted_bids:
        missing = [token for token in bid.covered_tokens if token not in task_owner_by_token]
        if missing:
            raise ValueError(f"missing task owner for tokens: {sorted(missing)}")
        central.append(
            NCarrierCentralRouteBid(
                bid_id=bid.bid_id,
                executor=str(bid.carrier),
                covered_tokens=tuple(bid.covered_tokens),
                owner_set=tuple(
                    sorted({task_owner_by_token[token] for token in bid.covered_tokens})
                ),
                quoted_cost_m=float(bid.quoted_cost_m),
                courier_units=1,
                communication_payload_units=float(bid.communication_payload_units),
                route_feasible=bool(bid.route_feasible),
                continuous_route_feasible=bool(bid.continuous_route_feasible),
            )
        )
    return tuple(central)


def plan_n_carrier_from_bid_sets(
    *,
    views: Mapping[str, AgentView],
    task_owner_by_token: Mapping[str, str],
    submitted_bids: tuple[SubmittedRouteBid, ...],
    owner_only_bids: tuple[SubmittedRouteBid, ...],
    config: ProgressiveBiddingConfig,
    carrier_resource_limits: Mapping[str, CarrierResourceLimit],
    time_limit_sec: float,
    local_bid_parallel_backend: str = "serial",
    local_bid_parallel_worker_count: int = 1,
    local_bid_parallel_fallback_count: int = 0,
    local_bid_parallel_fallback_reason: str = "",
) -> NCarrierPlan:
    """Run coordinate-free winner determination over pre-generated local bids."""

    from farco.kernels.route_bidding_selection import (
        solve_n_carrier_bid_cover_dfs,
        solve_n_carrier_bid_cover_milp,
    )

    submitted = deduplicate_route_bids(tuple(submitted_bids))
    for bid in submitted:
        expected = expected_delegation_cost_for_bid(
            bid.covered_tokens,
            bid.carrier,
            task_owner_by_token,
            per_foreign_task_m=float(config.disclosure_per_foreign_task_m),
        )
        if abs(float(bid.disclosure_cost_m) - expected) > 1e-8:
            raise AssertionError(
                f"route bid {bid.bid_id} has inconsistent original-owner delegation cost"
            )
    central = to_n_carrier_central_bids(submitted, task_owner_by_token)
    owner_submitted = deduplicate_route_bids(tuple(owner_only_bids))
    for bid in owner_submitted:
        expected = expected_delegation_cost_for_bid(
            bid.covered_tokens,
            bid.carrier,
            task_owner_by_token,
            per_foreign_task_m=float(config.disclosure_per_foreign_task_m),
        )
        if abs(float(bid.disclosure_cost_m) - expected) > 1e-8:
            raise AssertionError(
                f"owner fallback bid {bid.bid_id} has inconsistent original-owner delegation cost"
            )
    owner_central = to_n_carrier_central_bids(owner_submitted, task_owner_by_token)
    owner_selection = solve_n_carrier_bid_cover_dfs(
        owner_central,
        all_task_tokens=tuple(sorted(task_owner_by_token)),
        carrier_resource_limits=carrier_resource_limits,
    )
    selection = solve_n_carrier_bid_cover_milp(
        central,
        all_task_tokens=tuple(sorted(task_owner_by_token)),
        carrier_resource_limits=carrier_resource_limits,
        own_only_fallback_bid_ids=owner_selection.selected_bid_ids,
        time_limit_sec=float(time_limit_sec),
    )

    submitted_by_id = {bid.bid_id: bid for bid in submitted}
    disclosures: list[AwardedTaskDisclosure] = []
    for bid_id in selection.selected_bid_ids:
        bid = submitted_by_id[bid_id]
        for token in bid.covered_tokens:
            owner = str(task_owner_by_token[token])
            if owner != bid.carrier:
                disclosures.append(
                    AwardedTaskDisclosure(
                        task_token=token,
                        owner=owner,
                        executor=bid.carrier,
                        payload_units=float(config.post_award_disclosure_payload_per_task),
                    )
                )
    route_bid_payload = float(sum(bid.communication_payload_units for bid in submitted))
    disclosure_payload = float(sum(item.payload_units for item in disclosures))
    visibility = VisibilityAudit(
        central_has_node_coordinates=False,
        central_has_full_task_table=False,
        central_all_node_solver_used=False,
        post_award_disclosure_only=True,
        public_offer_payload_units=float(
            sum(view.visibility_audit.public_offer_payload_units for view in views.values())
        ),
        route_bid_payload_units=route_bid_payload,
        post_award_disclosure_payload_units=disclosure_payload,
        planning_leakage=0,
    )
    return NCarrierPlan(
        submitted_bids=submitted,
        central_bids=central,
        selected_bid_ids=selection.selected_bid_ids,
        selection=selection,
        own_only_fallback_bid_ids=owner_selection.selected_bid_ids,
        own_only_fallback_submitted_bids=owner_submitted,
        own_only_fallback_central_bids=owner_central,
        all_task_tokens=tuple(sorted(task_owner_by_token)),
        carrier_resource_limits=dict(carrier_resource_limits),
        awarded_disclosures=tuple(disclosures),
        visibility_audit=visibility,
        local_bid_parallel_backend=str(local_bid_parallel_backend),
        local_bid_parallel_worker_count=int(local_bid_parallel_worker_count),
        local_bid_parallel_fallback_count=int(local_bid_parallel_fallback_count),
        local_bid_parallel_fallback_reason=str(local_bid_parallel_fallback_reason),
    )


def evaluate_n_carrier_selected_bids(
    plan: NCarrierPlan,
    evaluation_tasks: Mapping[str, Task],
) -> NCarrierEvaluatedResult:
    task_map = dict(evaluation_tasks)
    by_id = {bid.bid_id: bid for bid in plan.submitted_bids}
    selected = tuple(by_id[bid_id] for bid_id in plan.selected_bid_ids)
    columns: list[RouteColumn] = []
    carriers = tuple(sorted({task.owner for task in task_map.values()}))
    delegation = {executor: {owner: 0 for owner in carriers} for executor in carriers}
    routes_continuous = True
    for bid in selected:
        routes_continuous = routes_continuous and bool(
            bid.route_feasible
            and bid.continuous_route_feasible
            and len(bid.planned_route_tokens) == len(set(bid.planned_route_tokens))
            and set(bid.planned_route_tokens) == set(bid.covered_tokens)
        )
        true_length = route_length_for_order(
            tuple(bid.planned_route_tokens),
            task_map,
            bid.depot_xy,
            "true",
        )
        columns.append(
            RouteColumn(
                column_id=bid.bid_id,
                agent_id=f"{bid.carrier}_ncarrier",
                covered_tasks=tuple(bid.covered_tokens),
                planned_route=tuple(bid.planned_route_tokens),
                planned_route_length_m=float(bid.local_route_length_m),
                true_route_length_m=float(true_length),
                risk_cost_m=float(bid.risk_cost_m),
                disclosure_cost_m=float(bid.disclosure_cost_m),
                communication_cost_m=float(bid.communication_cost_m),
                reduced_cost_m=float(bid.quoted_cost_m),
                planning_leakage=0,
                fixed_route_cost_m=float(bid.fixed_route_cost_m),
            )
        )
        for token in bid.covered_tokens:
            delegation[bid.carrier][task_map[token].owner] += 1
    selected_columns = tuple(columns)
    coverage_valid, missing, duplicate = route_coverage_audit(
        selected_columns,
        tuple(sorted(task_map)),
    )
    valid = bool(coverage_valid and routes_continuous)
    solution = MasterSolution(
        method="authorized_n_carrier_one_shot_route_bidding",
        selected_columns=selected_columns,
        planning_objective_m=float(sum(bid.quoted_cost_m for bid in selected)),
        true_execution_length_m=float(
            sum(column.true_route_length_m for column in selected_columns)
        ),
        risk_cost_m=float(sum(column.risk_cost_m for column in selected_columns)),
        disclosure_cost_m=float(sum(column.disclosure_cost_m for column in selected_columns)),
        communication_cost_m=float(sum(column.communication_cost_m for column in selected_columns)),
        route_valid=valid,
        missing_task_count=int(missing),
        duplicate_task_count=int(duplicate),
        planning_leakage=0,
        generated_column_count=len(plan.submitted_bids),
        uploaded_column_count=len(plan.central_bids),
        round_count=1,
        accepted=valid,
        risk_adjusted_saving_m=0.0,
    )
    return NCarrierEvaluatedResult(
        selected_bid_ids=plan.selected_bid_ids,
        solution=solution,
        delegation_task_counts=delegation,
    )
