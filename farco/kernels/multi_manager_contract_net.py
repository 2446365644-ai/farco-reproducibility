"""Form and evaluate preliminary transfer requests among carriers."""

from __future__ import annotations

from farco.kernels.coalition_runner import CoalitionScenario


def _carriers(scenario: CoalitionScenario) -> tuple[str, ...]:
    return tuple(sorted(map(str, scenario.private_tasks_by_carrier)))


def _owner_map(scenario: CoalitionScenario) -> dict[str, str]:
    owners = {
        str(token): str(carrier)
        for carrier, tasks in scenario.private_tasks_by_carrier.items()
        for token in tasks
    }
    if len(owners) != sum(len(tasks) for tasks in scenario.private_tasks_by_carrier.values()):
        raise ValueError("task ownership is not unique")
    return owners


def _assignment_from_plan(
    scenario: CoalitionScenario,
    plan,
) -> dict[str, set[str]]:
    assignment = {carrier: set() for carrier in _carriers(scenario)}
    by_id = {bid.bid_id: bid for bid in plan.submitted_bids}
    for bid_id in plan.selected_bid_ids:
        bid = by_id[bid_id]
        assignment[str(bid.carrier)].update(map(str, bid.covered_tokens))
    expected = set(_owner_map(scenario))
    covered = set().union(*assignment.values()) if assignment else set()
    if covered != expected or sum(len(tokens) for tokens in assignment.values()) != len(expected):
        raise AssertionError("preliminary plan does not define one executor per task")
    return assignment
