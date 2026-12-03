"""Construct carrier scenarios and restrict them to coalition members."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from farco.kernels.route_bidding_protocol import (
    CarrierResourceLimit,
    NCarrierEvaluatedResult,
    NCarrierPlan,
    build_n_carrier_agent_views,
    evaluate_n_carrier_selected_bids,
)
from farco.kernels.route_bids import AgentView, PrivateTask, ProgressiveBiddingConfig, PublicOffer
from farco.kernels.route_columns import Task

CoalitionKey = tuple[str, ...]


@dataclass(frozen=True)
class CoalitionScenario:
    instance_id: str
    evaluation_tasks: Mapping[str, Task]
    private_tasks_by_carrier: Mapping[str, Mapping[str, PrivateTask]]
    public_offers_by_recipient: Mapping[str, Mapping[str, PublicOffer]]
    depot_by_carrier: Mapping[str, tuple[float, float]]
    resource_limits_by_carrier: Mapping[str, CarrierResourceLimit]
    planning_representation_source: str
    protocol_config: ProgressiveBiddingConfig
    time_limit_sec: float


@dataclass(frozen=True)
class CoalitionScenarioView:
    coalition: CoalitionKey
    views: Mapping[str, AgentView]
    task_owner_by_token: Mapping[str, str]
    resource_limits_by_carrier: Mapping[str, CarrierResourceLimit]
    required_task_tokens: tuple[str, ...]


@dataclass(frozen=True)
class CoalitionRunRecord:
    instance_id: str
    coalition: CoalitionKey
    planning_representation_source: str
    required_task_tokens: tuple[str, ...]
    planning_objective: float
    true_execution_length: float
    selected_bid_ids: tuple[str, ...]
    selected_route_count: int
    route_valid: bool
    missing_task_count: int
    duplicate_task_count: int
    solver_status: str
    optimal: bool
    timeout: bool
    failure_reason: str
    executor_task_counts: Mapping[str, int]
    executor_route_counts: Mapping[str, int]
    owner_executor_task_matrix: Mapping[str, Mapping[str, int]]
    payload_by_stage: Mapping[str, float]
    planning_leakage_count: int
    fallback_used: bool
    fallback_reason: str


@dataclass(frozen=True)
class CoalitionExecution:
    record: CoalitionRunRecord
    plan: NCarrierPlan
    evaluated: NCarrierEvaluatedResult


def _coalition_key(coalition: frozenset[str] | tuple[str, ...]) -> CoalitionKey:
    key = tuple(sorted({str(item) for item in coalition}))
    if not key:
        raise ValueError("coalition must be non-empty")
    return key


def build_coalition_scenario_view(
    scenario: CoalitionScenario,
    coalition: frozenset[str] | tuple[str, ...],
) -> CoalitionScenarioView:
    key = _coalition_key(coalition)
    members = frozenset(key)
    available = frozenset(scenario.private_tasks_by_carrier)
    if not members <= available:
        raise ValueError(f"unknown coalition carriers: {sorted(members - available)}")

    private = {carrier: dict(scenario.private_tasks_by_carrier[carrier]) for carrier in key}
    offers: dict[str, dict[str, PublicOffer]] = {}
    for recipient in key:
        offers[recipient] = {
            token: offer
            for token, offer in scenario.public_offers_by_recipient[recipient].items()
            if str(offer.owner) in members
        }
    depots = {carrier: scenario.depot_by_carrier[carrier] for carrier in key}
    resources = {carrier: scenario.resource_limits_by_carrier[carrier] for carrier in key}
    owners = {token: str(task.owner) for carrier in key for token, task in private[carrier].items()}
    if len(owners) != sum(len(tasks) for tasks in private.values()):
        raise ValueError("task token is owned by multiple coalition carriers")
    required = tuple(sorted(owners))
    views = build_n_carrier_agent_views(
        carrier_ids=key,
        private_tasks_by_carrier=private,
        public_offers_by_recipient=offers,
        depot_by_carrier=depots,
    )
    return CoalitionScenarioView(
        coalition=key,
        views=views,
        task_owner_by_token=owners,
        resource_limits_by_carrier=resources,
        required_task_tokens=required,
    )


def restrict_coalition_scenario(
    scenario: CoalitionScenario,
    coalition: frozenset[str] | tuple[str, ...],
) -> CoalitionScenario:
    """Create a self-contained scenario that cannot expose nonmember information."""

    isolated = build_coalition_scenario_view(scenario, coalition)
    members = frozenset(isolated.coalition)
    required = frozenset(isolated.required_task_tokens)
    available = frozenset(scenario.private_tasks_by_carrier)
    removed = tuple(sorted(available - members))
    suffix = (
        "__without_" + "_".join(removed)
        if removed
        else "__restricted_" + "_".join(isolated.coalition)
    )
    evaluation_tasks = {
        token: task for token, task in scenario.evaluation_tasks.items() if token in required
    }
    private = {
        carrier: dict(scenario.private_tasks_by_carrier[carrier]) for carrier in isolated.coalition
    }
    offers = {
        recipient: {
            token: offer
            for token, offer in scenario.public_offers_by_recipient[recipient].items()
            if token in required and str(offer.owner) in members
        }
        for recipient in isolated.coalition
    }
    if frozenset(evaluation_tasks) != required:
        raise ValueError("restricted evaluation task table is incomplete")
    if any(str(task.owner) not in members for task in evaluation_tasks.values()):
        raise ValueError("restricted evaluation table contains a nonmember owner")
    return CoalitionScenario(
        instance_id=str(scenario.instance_id) + suffix,
        evaluation_tasks=evaluation_tasks,
        private_tasks_by_carrier=private,
        public_offers_by_recipient=offers,
        depot_by_carrier={
            carrier: scenario.depot_by_carrier[carrier] for carrier in isolated.coalition
        },
        resource_limits_by_carrier={
            carrier: scenario.resource_limits_by_carrier[carrier] for carrier in isolated.coalition
        },
        planning_representation_source=str(scenario.planning_representation_source),
        protocol_config=scenario.protocol_config,
        time_limit_sec=float(scenario.time_limit_sec),
    )


def evaluate_coalition_plan(
    scenario: CoalitionScenario,
    coalition: frozenset[str] | tuple[str, ...],
    plan: NCarrierPlan,
) -> CoalitionExecution:
    """Evaluate an already-frozen coalition plan with hidden coordinates.

    Keeping this step separate lets route bids be generated in a global flat
    carrier-side queue while preserving the rule that true coordinates are
    unavailable until winner determination has completed.
    """

    isolated = build_coalition_scenario_view(scenario, coalition)
    if tuple(sorted(plan.all_task_tokens)) != isolated.required_task_tokens:
        raise ValueError("coalition plan task universe does not match isolated view")
    if tuple(sorted(plan.carrier_resource_limits)) != isolated.coalition:
        raise ValueError("coalition plan carrier limits do not match isolated view")
    evaluation_tasks = {
        token: scenario.evaluation_tasks[token] for token in isolated.required_task_tokens
    }
    evaluated = evaluate_n_carrier_selected_bids(plan, evaluation_tasks)
    solution = evaluated.solution
    submitted_by_id = {bid.bid_id: bid for bid in plan.submitted_bids}
    executor_tasks = {carrier: 0 for carrier in isolated.coalition}
    executor_routes = {carrier: 0 for carrier in isolated.coalition}
    for bid_id in plan.selected_bid_ids:
        bid = submitted_by_id[bid_id]
        executor_routes[bid.carrier] += 1
        executor_tasks[bid.carrier] += len(bid.covered_tokens)
    matrix = {
        owner: {
            executor: int(evaluated.delegation_task_counts[executor][owner])
            for executor in isolated.coalition
        }
        for owner in isolated.coalition
    }
    checkpoint_status = str(plan.selection.checkpoint_status)
    fallback_used = "fallback" in checkpoint_status
    record = CoalitionRunRecord(
        instance_id=str(scenario.instance_id),
        coalition=isolated.coalition,
        planning_representation_source=str(scenario.planning_representation_source),
        required_task_tokens=isolated.required_task_tokens,
        planning_objective=float(solution.planning_objective_m),
        true_execution_length=float(solution.true_execution_length_m),
        selected_bid_ids=plan.selected_bid_ids,
        selected_route_count=len(solution.selected_columns),
        route_valid=bool(solution.route_valid),
        missing_task_count=int(solution.missing_task_count),
        duplicate_task_count=int(solution.duplicate_task_count),
        solver_status=str(plan.selection.solver_status),
        optimal=bool(plan.selection.optimal),
        timeout=bool(plan.selection.timeout),
        failure_reason=str(plan.selection.failure_reason),
        executor_task_counts=executor_tasks,
        executor_route_counts=executor_routes,
        owner_executor_task_matrix=matrix,
        payload_by_stage={
            "public_offers": float(plan.visibility_audit.public_offer_payload_units),
            "route_bids": float(plan.visibility_audit.route_bid_payload_units),
            "post_award": float(plan.visibility_audit.post_award_disclosure_payload_units),
        },
        planning_leakage_count=int(solution.planning_leakage),
        fallback_used=fallback_used,
        fallback_reason=checkpoint_status if fallback_used else "",
    )
    return CoalitionExecution(record=record, plan=plan, evaluated=evaluated)
