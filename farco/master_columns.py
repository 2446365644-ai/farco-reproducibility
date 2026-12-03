"""Construct only the exact fields consumed by archive LP pricing."""

from dataclasses import dataclass
from farco.kernels import preliminary_coordination as q2
from farco.kernels.route_bids import deduplicate_route_bids
from farco.kernels.route_bidding_protocol import to_n_carrier_central_bids
from farco.kernels.route_bidding_selection import validate_selected_bid_ids
from farco.kernels.delegation_semantics import expected_delegation_cost_for_bid

ORIGINAL_MASTER = q2._master
LANE = "amrpq2_coordinate_free_archive_lp_master"
STATS = {"input_only_calls": 0}


@dataclass(frozen=True)
class LightMasterView:
    central_bids: tuple
    all_task_tokens: tuple
    carrier_resource_limits: dict


def build_view(scenario, foundation, bids):
    submitted = deduplicate_route_bids(q2._unique_bids(tuple(bids)))
    owner = deduplicate_route_bids(tuple(foundation.owner_bids))
    for bid in submitted + owner:
        expected = expected_delegation_cost_for_bid(
            bid.covered_tokens,
            bid.carrier,
            foundation.owners,
            per_foreign_task_m=float(scenario.protocol_config.disclosure_per_foreign_task_m),
        )
        if abs(float(bid.disclosure_cost_m) - expected) > 1e-8:
            raise AssertionError("original-owner delegation cost inconsistent")
    central = to_n_carrier_central_bids(submitted, foundation.owners)
    tokens = tuple(sorted(foundation.owners))
    limits = dict(scenario.resource_limits_by_carrier)
    # Deduplication may replace an owner route's ID with a cheaper same-footprint
    # route.  Map the owner certificate onto the actual retained columns.
    by_footprint = {}
    for col in central:
        if not col.route_feasible or not col.continuous_route_feasible:
            continue
        key = (col.executor, tuple(sorted(col.covered_tokens)), col.courier_units)
        old = by_footprint.get(key)
        if old is None or (col.quoted_cost_m, col.bid_id) < (old.quoted_cost_m, old.bid_id):
            by_footprint[key] = col
    original_owner = {b.bid_id: b for b in foundation.owner_plan.submitted_bids}
    certificate = []
    for id in foundation.owner_plan.selected_bid_ids:
        bid = original_owner[id]
        certificate.append(by_footprint[(bid.carrier, tuple(sorted(bid.covered_tokens)), 1)].bid_id)
    assert validate_selected_bid_ids(tuple(certificate), central, tokens, limits)
    return LightMasterView(central, tokens, limits)


def master(scenario, foundation, bids, *, lane):
    if lane != LANE:
        return ORIGINAL_MASTER(scenario, foundation, bids, lane=lane)
    view = build_view(scenario, foundation, bids)
    STATS["input_only_calls"] += 1
    return view


def install():
    q2._master = master


def uninstall():
    q2._master = ORIGINAL_MASTER
