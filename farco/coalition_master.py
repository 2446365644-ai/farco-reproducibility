"""Nominate surviving tasks and solve the coalition's summary-only set-partitioning model."""

from collections import Counter
from dataclasses import replace
import math
import time
from farco.route_seed import repaired_seed
from farco.route_state import digest
from farco.files import read_json
from pathlib import Path
from farco.kernels.route_bids import _view_proxy_tasks, _submitted_bid_from_column
from farco.kernels.route_columns import Agent, make_route_column

NOMINATION = read_json(Path(__file__).with_name("pricing.json"))["nomination"]
PROTOCOL = {
    "contract_net_rounds": NOMINATION["rounds"],
    "contract_net_requests_per_owner_round": NOMINATION["requests_per_owner_per_round"],
    "partner_cap": NOMINATION["partner_cap"],
}


def assignment_audit(assignment, scenario, frozen):
    """Validate a whole nomination before any route quote; metadata only."""
    members = sorted(scenario.private_tasks_by_carrier)
    if set(assignment) != set(members):
        raise ValueError("nomination must contain exactly the surviving carriers")
    required = set(frozen.owners)
    normalized = {c: set(map(str, assignment[c])) for c in members}
    if Counter(t for ts in normalized.values() for t in ts) != Counter(required):
        raise ValueError("nomination must cover every surviving task exactly once")
    for carrier, tokens in normalized.items():
        cap = int(scenario.protocol_config.max_tasks_per_route) * int(
            scenario.resource_limits_by_carrier[carrier].max_couriers
        )
        if len(tokens) > cap:
            raise ValueError("nomination exceeds surviving carrier task capacity")
        offers = scenario.public_offers_by_recipient[carrier]
        if any(frozen.owners[t] != carrier and t not in offers for t in tokens):
            raise ValueError("nomination contains a task without a surviving public offer")
    moved = [
        (token, frozen.owners[token], carrier)
        for carrier in members
        for token in sorted(normalized[carrier])
        if frozen.owners[token] != carrier
    ]
    return normalized, {
        "required_count": len(required),
        "assigned_counts": {c: len(normalized[c]) for c in members},
        "foreign_assigned_counts": {
            c: sum(frozen.owners[t] != c for t in normalized[c]) for c in members
        },
        "moved_task_count": len(moved),
        "migration_by_owner_receiver": {
            f"{owner}->{receiver}": count
            for (owner, receiver), count in sorted(
                Counter((owner, receiver) for _, owner, receiver in moved).items()
            )
        },
        "all_tasks_once": True,
        "capacity_valid": True,
        "offers_valid": True,
    }


def native_nomination(scenario, frozen, migrate=None):
    """Nominate transfers using the coalition members' existing access to coarse records."""
    if migrate is None:
        from farco.kernels.adapted_baselines import _single_task_migrations

        migrate = _single_task_migrations
    started = time.perf_counter()
    result = migrate(
        scenario,
        rounds=PROTOCOL["contract_net_rounds"],
        max_requests_per_owner_round=PROTOCOL["contract_net_requests_per_owner_round"],
        partner_cap=PROTOCOL["partner_cap"],
    )
    if len(result) != 7:
        raise ValueError("native nomination result must preserve seven original fields")
    assignment, requests, bids, awards, awarded_tasks, payload, rounds = result
    assignment, audit = assignment_audit(assignment, scenario, frozen)
    if int(awarded_tasks) != audit["moved_task_count"] or int(awards) != int(awarded_tasks):
        raise ValueError("native single-task award ledger differs from the final assignment")
    if not 0 <= int(rounds) <= PROTOCOL["contract_net_rounds"]:
        raise ValueError("native nomination exceeded its declared round budget")
    audit.update(
        request_count=int(requests),
        bid_count=int(bids),
        award_count=int(awards),
        awarded_task_count=int(awarded_tasks),
        message_payload_units=float(payload),
        rounds_completed=int(rounds),
        wall_sec=time.perf_counter() - started,
        native_protocol_unchanged=True,
        new_permission_grants=0,
    )
    return assignment, audit


def seed_quote(carrier, assignment, state, frozen, scenario):
    """Price the repaired starting routes in the surviving carrier view."""
    tokens = tuple(sorted(assignment[carrier]))
    if not tokens:
        return tuple()
    view = frozen.build(assignment)[carrier]
    p = scenario.protocol_config
    count = math.ceil(len(tokens) / p.max_tasks_per_route)
    if count > scenario.resource_limits_by_carrier[carrier].max_couriers:
        raise ValueError("residual seed quote exceeds carrier resources")
    seed = repaired_seed(state.routes[carrier], tokens, view, p, count)
    proxy = _view_proxy_tasks(view)
    agent = Agent(f"{carrier}_compensation_residual_seed", carrier, -1, view.depot_xy)
    output = []
    key = frozen.problem_key(carrier, tokens)
    for index, order in enumerate(seed):
        column = make_route_column(
            agent,
            tuple(sorted(order)),
            proxy,
            None,
            4000000 + index,
            fixed_route_cost_m=p.vehicle_fixed_cost_m,
            risk_weight=p.risk_weight,
            disclosure_per_foreign_task_m=p.disclosure_per_foreign_task_m,
            communication_cost_m=p.communication_cost_m,
            planned_route_override=tuple(order),
            original_owner_by_token=view.original_owner_by_token,
        )
        bid = _submitted_bid_from_column(
            column,
            carrier=carrier,
            depot_xy=view.depot_xy,
            config=p,
            local_route_solver="compensation_fresh_residual_repaired_seed",
            local_route_solver_iterations=0,
        )
        output.append(
            replace(
                bid,
                bid_id="residual_seed_"
                + digest([carrier, key, list(order), float(bid.quoted_cost_m)])[:32],
            )
        )
    assert Counter(t for bid in output for t in bid.covered_tokens) == Counter(tokens)
    return tuple(output)


def validate_selection(selected, required_tokens, limits):
    """Validate summary exact cover and resources, not hidden route geometry."""
    counts = Counter(token for row in selected for token in row["tokens"])
    missing = sorted(set(required_tokens) - set(counts))
    unexpected = sorted(set(counts) - set(required_tokens))
    duplicate = sorted(token for token, count in counts.items() if count != 1)
    used = {i: sum(row["resources"].get(i, 0) for row in selected) for i in limits}
    unknown = sorted(
        {
            i
            for row in selected
            for i, value in row["resources"].items()
            if value and i not in limits
        }
    )
    violations = {i: used[i] - limits[i] for i in limits if used[i] > limits[i]}
    return {
        "route_valid": not (missing or unexpected or duplicate or unknown or violations),
        "missing_tokens": missing,
        "unexpected_tokens": unexpected,
        "duplicate_tokens": duplicate,
        "resource_used": used,
        "unknown_resources": unknown,
        "resource_violations": violations,
        "required_token_count": len(required_tokens),
        "visited_token_count": len(counts),
        "verification_scope": "public_summary_exact_cover_resources; supplier_route_attestation_required",
    }


def solve_summary(columns, required, limits, fallback_ids, time_limit=30.0):
    """Summary-only binary exact cover, preserving the validated solo fallback."""
    start = time.perf_counter()
    required, limits = set(required), dict(limits)
    columns = sorted(columns, key=lambda c: c["id"])
    by_id = {col["id"]: col for col in columns}
    if len(by_id) != len(columns):
        raise ValueError("duplicate public column ids")
    selected = [by_id[key] for key in fallback_ids]
    check = validate_selection(selected, required, limits)
    if not check["route_valid"]:
        raise ValueError("invalid singleton fallback exact cover")
    fallback_cost = math.fsum(col["cost"] for col in selected)
    status, timeout, failure, gap, dual_bound = None, False, None, None, None
    solve_sec = 0.0
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix

        tokens, carriers = sorted(required), sorted(limits)
        index = {t: i for i, t in enumerate(tokens)}
        resources = {c: len(tokens) + i for i, c in enumerate(carriers)}
        rr, cc, vv = [], [], []
        for j, col in enumerate(columns):
            for token in col["tokens"]:
                if token not in index:
                    raise ValueError("column contains nonmember task")
                rr.append(index[token])
                cc.append(j)
                vv.append(1.0)
            for carrier, count in col["resources"].items():
                if count:
                    if carrier not in resources:
                        raise ValueError("column uses nonmember resource")
                    rr.append(resources[carrier])
                    cc.append(j)
                    vv.append(float(count))
        matrix = coo_matrix(
            (vv, (rr, cc)), shape=(len(tokens) + len(carriers), len(columns))
        ).tocsc()
        lower = np.array([1.0] * len(tokens) + [0.0] * len(carriers))
        upper = np.array([1.0] * len(tokens) + [limits[c] for c in carriers])
        began = time.perf_counter()
        result = milp(
            np.array([col["cost"] for col in columns]),
            integrality=np.ones(len(columns)),
            bounds=Bounds(np.zeros(len(columns)), np.ones(len(columns))),
            constraints=LinearConstraint(matrix, lower, upper),
            options={"time_limit": float(time_limit), "mip_rel_gap": 0.0, "presolve": True},
        )
        solve_sec = time.perf_counter() - began
        status, timeout = int(result.status), int(result.status) == 1
        if getattr(result, "mip_gap", None) is not None and math.isfinite(float(result.mip_gap)):
            gap = float(result.mip_gap)
        if getattr(result, "mip_dual_bound", None) is not None and math.isfinite(
            float(result.mip_dual_bound)
        ):
            dual_bound = float(result.mip_dual_bound)
        if result.x is not None and all(
            math.isfinite(float(v)) and abs(float(v) - round(float(v))) <= 1e-5 for v in result.x
        ):
            trial = [col for col, value in zip(columns, result.x) if value > 0.5]
            validation = validate_selection(trial, required, limits)
            if (
                validation["route_valid"]
                and math.fsum(c["cost"] for c in trial) <= fallback_cost + 1e-6
            ):
                selected = trial
            else:
                failure = "invalid_or_worse_than_solo_incumbent"
        else:
            failure = "missing_integer_incumbent_solo_preserved"
        if status not in (0, 1):
            failure = f"solver_status_{status}: {result.message}"
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
    check = validate_selection(selected, required, limits)
    if not check["route_valid"]:
        raise AssertionError("invalid selected summary exact cover")
    return {
        "planning_cost": math.fsum(col["cost"] for col in selected),
        "selected_ids": [col["id"] for col in selected],
        "candidate_count": len(columns),
        "solver_status": status,
        "timeout": timeout,
        "failure_reason": failure,
        "mip_gap": gap,
        "menu_dual_bound": dual_bound,
        "menu_optimality_certified": status == 0 and failure is None,
        "cost_scope": "returned_executable_global_finite_menu_plan_not_global_route_optimum",
        "bound_scope": "filtered_finite_summary_menu_only_not_full_routing_cost",
        "solve_sec": solve_sec,
        "wall_sec": time.perf_counter() - start,
        "fallback_cost": fallback_cost,
        "fallback_used": failure is not None,
        "public_validation": check,
    }
