"""Verify coverage, vehicle limits and cost components for selected routes."""

from collections import Counter
from farco.kernels.route_decomposition import _selected_bids


def check_plan(plan, context) -> None:
    selected = tuple(_selected_bids(plan))
    if Counter(str(token) for bid in selected for token in bid.covered_tokens) != Counter(
        map(str, context["owners"].keys())
    ):
        raise AssertionError("foundation protected plan lacks exact coverage")
    used = Counter(str(bid.carrier) for bid in selected)
    if any(
        used[str(carrier)] > limit.max_couriers
        for carrier, limit in plan.carrier_resource_limits.items()
    ):
        raise AssertionError("foundation protected plan exceeds carrier resources")
    if plan.selection.timeout or plan.selection.failure_reason:
        raise AssertionError("foundation protected master failed")
    if (
        abs(
            sum(float(bid.quoted_cost_m) for bid in selected)
            - float(plan.selection.objective_value)
        )
        > 1e-7
    ):
        raise AssertionError("foundation objective differs from selected quote sum")
    for bid in selected:
        order = tuple(map(str, bid.planned_route_tokens))
        tokens = tuple(map(str, bid.covered_tokens))
        parts = (
            bid.local_route_length_m,
            bid.fixed_route_cost_m,
            bid.risk_cost_m,
            bid.disclosure_cost_m,
            bid.communication_cost_m,
        )
        if (
            not order
            or len(order) > 60
            or len(order) != len(set(order))
            or set(order) != set(tokens)
            or not bid.route_feasible
            or not bid.continuous_route_feasible
            or abs(float(bid.quoted_cost_m) - sum(map(float, parts))) > 1e-7
        ):
            raise AssertionError("foundation contains invalid or mispriced planning route")
