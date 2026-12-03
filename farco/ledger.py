"""Bind costs and verify coverage of a newly sealed route plan."""

from collections import Counter, defaultdict
import math
from pathlib import Path
import pickle
from farco import route_state
from farco.kernels.route_decomposition import _selected_bids
from farco.files import read_json as read, file_sha256 as sha


TOL = 1e-6
FORMAL = None  # set to the current private run directory by the dispatcher


def same_cost(a, b):
    assert math.isfinite(a) and math.isfinite(b) and abs(a - b) <= TOL, (a, b)


def load(job):
    case = job["case_id"]
    assert job["status"] == "verified" and job["rep"] == "0"
    folder = Path(job["result_folder"]).resolve()
    folder.relative_to(FORMAL)
    row_path, audit_path = folder / "row.json", folder / "VERIFICATION.json"
    plan_path, permission_path = folder / "planning_PRIVATE.pkl", folder / "PERMISSIONS.json"
    context_path = FORMAL / "inputs/contexts" / f"{case}.json"
    row, audit, context = read(row_path), read(audit_path), read(context_path)
    manifest = {
        str(p): sha(p) for p in (row_path, audit_path, plan_path, permission_path, context_path)
    }
    assert manifest[str(row_path)] == audit["row_sha256"]
    assert manifest[str(plan_path)] == row["private_sha256"]
    assert manifest[str(permission_path)] == row["permissions_sha256"]
    # The one-case adapter writes a local numeric row index. The job/verification
    # case ID and the saved input identity bind this row to the formal condition.
    assert audit["case_id"] == case and row["study_arm"] == audit["arm"] == "V-BQ"
    assert row["source_id"] == context["source_id"]
    assert row["master_family_id"] == context["master_family_id"]
    assert (
        audit["status"] == "PASS_UNIFIED_E0_ROUTE"
        and audit["route_valid"]
        and audit["permissions_checked"]
    )
    assert audit["missing"] == audit["duplicates"] == 0 and not audit["hidden_evaluation"]
    assert row["original_owner_hash"] == context["original_owner_hash"]
    with plan_path.open("rb") as inp:
        data = pickle.load(inp)
    assert route_state.digest(route_state.signatures(data["plan"])) == row["plan_signature"]
    return row, audit, context, data, manifest


def check_cover(bids, owners, limits, own_only=False):
    costs = defaultdict(list)
    coverage, resources = Counter(), Counter()
    for bid in bids:
        c = bid.carrier
        assert c in limits and bid.route_feasible and bid.continuous_route_feasible
        assert not bid.pre_award_geometry_visible_to_central
        assert 0 < len(bid.planned_route_tokens) <= 60
        assert Counter(bid.planned_route_tokens) == Counter(bid.covered_tokens)
        assert len(set(bid.planned_route_tokens)) == len(bid.planned_route_tokens)
        if own_only:
            assert all(owners[t] == c for t in bid.covered_tokens)
        expected = math.fsum(
            (
                bid.local_route_length_m,
                bid.risk_cost_m,
                bid.disclosure_cost_m,
                bid.communication_cost_m,
                bid.fixed_route_cost_m,
            )
        )
        same_cost(bid.quoted_cost_m, expected)
        assert bid.quoted_cost_m >= 0
        costs[c].append(bid.quoted_cost_m)
        coverage.update(bid.covered_tokens)
        resources[c] += 1
    assert coverage == Counter(owners.keys())
    assert all(resources[c] <= limits[c] for c in limits)
    return {c: math.fsum(costs[c]) for c in limits}, {c: resources[c] for c in limits}


def fallback_bids(plan):
    ids = plan.own_only_fallback_bid_ids
    by_id = {bid.bid_id: bid for bid in plan.own_only_fallback_submitted_bids}
    assert len(ids) == len(set(ids))
    return [by_id[i] for i in ids]


def extract(job, meta):
    row, audit, context, data, manifest = load(job)
    owners, plan = context["owners"], data["plan"]
    carriers = sorted(context["depots"])
    limits = {c: plan.carrier_resource_limits[c].max_couriers for c in carriers}
    assert set(limits) == set(owners.values()) == set(plan.carrier_resource_limits)
    n, m = meta["N"], meta["m"]
    assert n == len(carriers) == context["carrier_count"] == row["n"]
    assert m == context["tasks_per_carrier"] == row["m"]
    assert Counter(owners.values()) == Counter({c: m for c in carriers})
    assert set(plan.all_task_tokens) == set(owners)
    selected = _selected_bids(plan)
    assert Counter(b.bid_id for b in selected) == Counter(plan.selected_bid_ids)
    e, used = check_cover(selected, owners, limits)
    fallback = fallback_bids(plan)
    d, fallback_used = check_cover(fallback, owners, limits, own_only=True)
    actual = math.fsum(e.values())
    for other in (plan.selection.objective_value, row["cost_m"], audit["native_cost"]):
        same_cost(actual, other)
    return dict(
        case_id=job["case_id"],
        status="verified",
        N=n,
        m=m,
        mother=meta["master_family_id"],
        topology=meta["topology"],
        carriers=carriers,
        task_count=len(owners),
        A_actual_grand_budget=actual,
        c=e,
        d=d,
        d_scope="saved_owner_only_fallback_reference",
        b=None,
        production_universe_bound=False,
        plan_signature=row["plan_signature"],
        original_owner_hash=row["original_owner_hash"],
        selected_bid_ids=list(plan.selected_bid_ids),
        fallback_bid_ids=list(plan.own_only_fallback_bid_ids),
        resource_limits=limits,
        actual_resource_use=used,
        fallback_resource_use=fallback_used,
        fallback_minus_actual=math.fsum(d.values()) - actual,
        source_folder=job["result_folder"],
        route_valid=True,
        new_route_runs=0,
        source_files=manifest,
    )
