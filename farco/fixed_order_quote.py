"""Reprice an existing visit order using the executing carrier's positions."""

from collections import Counter
from dataclasses import replace
from farco.route_state import digest
from farco.kernels.route_bids import _view_proxy_tasks, _submitted_bid_from_column
from farco.kernels.route_columns import Agent, make_route_column


def local_requote(bid, view, config, view_key):
    """Reprice the route at the locations available to its executor."""
    assert str(bid.carrier) == str(view.carrier)
    order = tuple(bid.planned_route_tokens)
    assert Counter(order) == Counter(bid.covered_tokens)
    assert len(set(order)) == len(order) <= config.max_tasks_per_route
    assert set(order) <= set(view.own_private_tasks)
    assert tuple(bid.depot_xy) == tuple(view.depot_xy)
    proxy = _view_proxy_tasks(view)
    agent = Agent(str(bid.carrier) + "_view_quote", str(bid.carrier), -1, view.depot_xy)
    column = make_route_column(
        agent,
        tuple(sorted(order)),
        proxy,
        None,
        0,
        fixed_route_cost_m=config.vehicle_fixed_cost_m,
        risk_weight=config.risk_weight,
        disclosure_per_foreign_task_m=config.disclosure_per_foreign_task_m,
        communication_cost_m=config.communication_cost_m,
        planned_route_override=order,
        original_owner_by_token=view.original_owner_by_token,
    )
    fresh = _submitted_bid_from_column(
        column,
        carrier=str(bid.carrier),
        depot_xy=view.depot_xy,
        config=config,
        local_route_solver="r61_fixed_order_requote",
        local_route_solver_iterations=0,
    )
    fresh = replace(fresh, bid_id="r61_view_" + digest([bid.bid_id, view_key, order])[:32])
    assert fresh.planned_route_tokens == bid.planned_route_tokens
    assert set(fresh.covered_tokens) == set(bid.covered_tokens)
    return fresh
