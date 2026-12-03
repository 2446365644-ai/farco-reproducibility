"""Generate carrier assignments and nominations for preliminary routing."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import math
from farco.kernels.coalition_runner import CoalitionExecution, CoalitionScenario
from farco.kernels.delegation_semantics import delegation_cost_delta_for_transfer
from farco.kernels.route_bidding_protocol import build_n_carrier_agent_views
from farco.kernels.route_bids import AgentView, PrivateTask, VisibilityAudit


@dataclass(frozen=True)
class AdaptedBaselineResult:
    """One final plan plus the bounded pre-award protocol accounting."""

    method: str
    execution: CoalitionExecution
    runtime_sec: float
    request_count: int
    bid_count: int
    award_count: int
    awarded_task_count: int
    rounds_completed: int
    message_payload_units: float
    assignment_by_executor: Mapping[str, tuple[str, ...]]


def _carriers(scenario: CoalitionScenario) -> tuple[str, ...]:
    return tuple(sorted(map(str, scenario.private_tasks_by_carrier)))


def _distance(left: tuple[float, float], right: tuple[float, float]) -> float:
    return float(math.hypot(float(left[0]) - float(right[0]), float(left[1]) - float(right[1])))


def _owner_by_token(scenario: CoalitionScenario) -> dict[str, str]:
    return {token: str(task.owner) for token, task in scenario.evaluation_tasks.items()}


def _planning_task_by_token(scenario: CoalitionScenario) -> dict[str, PrivateTask]:
    """Materialize planning-only task records, preserving original ownership."""

    return {
        token: PrivateTask(
            task_token=token,
            owner=str(task.owner),
            planning_xy=tuple(map(float, task.planning_xy)),
            uncertainty_radius_m=float(task.uncertainty_radius_m),
            region=int(task.region),
        )
        for token, task in scenario.evaluation_tasks.items()
    }


def _original_views(scenario: CoalitionScenario) -> dict[str, AgentView]:
    return build_n_carrier_agent_views(
        carrier_ids=_carriers(scenario),
        private_tasks_by_carrier=scenario.private_tasks_by_carrier,
        public_offers_by_recipient=scenario.public_offers_by_recipient,
        depot_by_carrier=scenario.depot_by_carrier,
    )


def _partner_map(scenario: CoalitionScenario, *, cap: int) -> dict[str, tuple[str, ...]]:
    """Planning-only public-cell partner ranking used by both adapted baselines."""

    carriers = _carriers(scenario)
    grid = float(scenario.protocol_config.offer_grid_m)
    cells: dict[str, set[tuple[int, int]]] = {}
    for carrier in carriers:
        own = scenario.private_tasks_by_carrier[carrier]
        cells[carrier] = {
            (
                int(round(float(task.planning_xy[0]) / grid)),
                int(round(float(task.planning_xy[1]) / grid)),
            )
            for task in own.values()
        }
    result: dict[str, tuple[str, ...]] = {}
    for carrier in carriers:
        scores = []
        for other in carriers:
            if other == carrier:
                continue
            shared = len(cells[carrier] & cells[other])
            adjacent = sum(
                1
                for left in cells[carrier]
                for right in cells[other]
                if max(abs(left[0] - right[0]), abs(left[1] - right[1])) == 1
            )
            scores.append((-shared, -adjacent, other))
        # Retain at least two public-geometry partners where possible.  The
        # ranking is a local compatibility summary, not a route optimization.
        result[carrier] = tuple(item[2] for item in sorted(scores)[: min(int(cap), len(scores))])
    return result


def _assignment_views(
    scenario: CoalitionScenario,
    assignment: Mapping[str, set[str]],
) -> dict[str, AgentView]:
    """Build executor-local planning views after an awarded task migration."""

    tasks = _planning_task_by_token(scenario)
    views: dict[str, AgentView] = {}
    for carrier in _carriers(scenario):
        assigned = set(assignment[carrier])
        private = {token: replace(tasks[token], owner=carrier) for token in sorted(assigned)}
        # Unawarded foreign offers remain coarse-only, just as in the original
        # view.  Awarded tasks are locally disclosed and represented above.
        offers = {
            token: offer
            for token, offer in scenario.public_offers_by_recipient[carrier].items()
            if token not in assigned
        }
        views[carrier] = AgentView(
            carrier=carrier,
            depot_xy=tuple(map(float, scenario.depot_by_carrier[carrier])),
            own_private_tasks=private,
            foreign_public_offers=offers,
            visibility_audit=VisibilityAudit(
                public_offer_payload_units=float(
                    sum(offer.payload_units for offer in offers.values())
                )
            ),
            original_owner_by_token={token: str(task.owner) for token, task in tasks.items()},
        )
    return views


def _candidate_contractors(
    *,
    scenario: CoalitionScenario,
    owner: str,
    token: str,
    partners: Mapping[str, tuple[str, ...]],
) -> tuple[tuple[str, float], ...]:
    """Receive planning-only contractor bids for one owner task."""

    task = scenario.private_tasks_by_carrier[owner][token]
    bids = []
    for contractor in partners[owner]:
        offer = scenario.public_offers_by_recipient[contractor].get(token)
        if offer is None:
            continue
        quoted_increment = _distance(
            tuple(map(float, offer.coarse_xy)),
            scenario.depot_by_carrier[contractor],
        )
        bids.append((contractor, quoted_increment))
    return tuple(sorted(bids, key=lambda item: (item[1], item[0])))


def _migration_net_gain(
    owner_cost: float,
    contractor_cost: float,
    *,
    task_tokens: tuple[str, ...],
    current_executor: str,
    new_executor: str,
    original_owner_by_token: Mapping[str, str],
    per_foreign_task_m: float,
) -> float:
    """Net planning saving for a migration under the common cost ledger."""

    delegation_delta = delegation_cost_delta_for_transfer(
        task_tokens,
        current_executor,
        new_executor,
        original_owner_by_token,
        per_foreign_task_m=float(per_foreign_task_m),
    )
    return float(owner_cost) - float(contractor_cost) - float(delegation_delta)


def _single_task_migrations(
    scenario: CoalitionScenario,
    *,
    rounds: int,
    max_requests_per_owner_round: int,
    partner_cap: int,
) -> tuple[dict[str, set[str]], int, int, int, int, float]:
    """Bounded Contract-Net migration using request/bid/award messages."""

    carriers = _carriers(scenario)
    assignment = {carrier: set(scenario.private_tasks_by_carrier[carrier]) for carrier in carriers}
    original_owner = _owner_by_token(scenario)
    partners = _partner_map(scenario, cap=partner_cap)
    request_count = bid_count = award_count = awarded_tasks = 0
    payload = 0.0
    completed_rounds = 0
    for _round in range(int(rounds)):
        proposals: list[tuple[float, str, str, str]] = []
        for owner in carriers:
            own_tokens = sorted(
                token for token in assignment[owner] if original_owner[token] == owner
            )
            ranked = sorted(
                own_tokens,
                key=lambda token: (
                    -_distance(
                        scenario.private_tasks_by_carrier[owner][token].planning_xy,
                        scenario.depot_by_carrier[owner],
                    ),
                    token,
                ),
            )[: int(max_requests_per_owner_round)]
            for token in ranked:
                request_count += 1
                payload += float(scenario.protocol_config.contract_request_base_payload_units)
                payload += float(scenario.protocol_config.contract_request_payload_per_token_units)
                owner_cost = _distance(
                    scenario.private_tasks_by_carrier[owner][token].planning_xy,
                    scenario.depot_by_carrier[owner],
                )
                for contractor, contractor_cost in _candidate_contractors(
                    scenario=scenario, owner=owner, token=token, partners=partners
                ):
                    bid_count += 1
                    payload += float(scenario.protocol_config.contract_bid_base_payload_units)
                    payload += float(scenario.protocol_config.contract_bid_payload_per_token_units)
                    # The first-stage migration starts with the original owner
                    # and proposes a foreign executor.  Route-distance saving
                    # alone is not the common planning objective.
                    gain = _migration_net_gain(
                        owner_cost,
                        contractor_cost,
                        task_tokens=(token,),
                        current_executor=owner,
                        new_executor=contractor,
                        original_owner_by_token=original_owner,
                        per_foreign_task_m=float(
                            scenario.protocol_config.disclosure_per_foreign_task_m
                        ),
                    )
                    if gain > 1e-9:
                        proposals.append((-gain, token, owner, contractor))
        accepted = 0
        for _neg_gain, token, owner, contractor in sorted(proposals):
            if token not in assignment[owner]:
                continue
            if len(assignment[contractor]) >= int(
                scenario.protocol_config.max_tasks_per_route
            ) * int(scenario.resource_limits_by_carrier[contractor].max_couriers):
                continue
            assignment[owner].remove(token)
            assignment[contractor].add(token)
            award_count += 1
            awarded_tasks += 1
            payload += float(scenario.protocol_config.contract_award_base_payload_units)
            payload += float(scenario.protocol_config.contract_award_payload_per_token_units)
            accepted += 1
        completed_rounds += 1
        if not accepted:
            break
    return (
        assignment,
        request_count,
        bid_count,
        award_count,
        awarded_tasks,
        payload,
        completed_rounds,
    )
