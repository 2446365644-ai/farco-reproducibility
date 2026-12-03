"""Price a coalition using its surviving permissions, protected seeds and four full-route starts."""

from collections import Counter
from dataclasses import replace
import math
from pathlib import Path
from types import SimpleNamespace
from farco import authorized_views, route_state
from farco.scenario import assert_hidden_guard
from farco.route_quotation import CompleteRouteOracle
from farco.kernels.multi_manager_contract_net import _assignment_from_plan
from farco.kernels.route_decomposition import _selected_bids
from farco.carrier_service import LocalFrozen
from farco.kernels.coalition_runner import restrict_coalition_scenario
from farco.kernels.route_bidding_protocol import build_n_carrier_agent_views
from farco import ledger as bridge
from farco.files import (
    read_json as read,
    file_sha256 as sha,
    save_json as save,
    save_pickle as save_private,
)

PROTOCOL = read(Path(__file__).with_name("pricing.json"))
MODES = tuple(PROTOCOL["quote"]["starts"])
CAP = PROTOCOL["quote"]["seconds_per_start"]
TOL = bridge.TOL


def prepare(job, ledger_path, saved_path):
    case = job["case_id"]
    row, ver, context, data, manifest = bridge.load(job)
    ledger = read(ledger_path)
    assert ledger["source_files"] == manifest and ledger["b"] is None
    bridge.same_cost(ledger["A_actual_grand_budget"], row["cost_m"])
    folder = Path(job["result_folder"])
    report = read(folder / "PERMISSIONS.json")
    audit_path = folder / "HINT_RELEASE_AUDIT.json"
    events = read(audit_path)["events"]
    release_path = bridge.FORMAL / "inputs/releases" / f"{case}.json"
    binding_path = folder / "UNIFIED_BINDING.json"
    binding = read(binding_path)
    assert binding["case_id"] == case and binding["decoder"] == "Cond"
    assert binding["release_sha256"] == sha(release_path)
    assert (
        binding["context_sha256"]
        == manifest[str(bridge.FORMAL / "inputs/contexts" / f"{case}.json")]
    )
    io, decoder = authorized_views.load_case(case, bridge.FORMAL)
    full = io.make_scenario(context)
    assert_hidden_guard(full)
    entry = _assignment_from_plan(full, data["parent"])
    owners = context["owners"]
    coarse = {c: set(tokens) for c, tokens in report["suffix"]["records_by_recipient"].items()}
    assert set(coarse) == set(ledger["carriers"])
    assert sum(map(len, coarse.values())) == report["unique_task_recipient_pairs"]
    for c, tokens in coarse.items():
        assert all(full.public_offers_by_recipient[c][t].owner == owners[t] != c for t in tokens)
    seen = {(x["receiver"], x["token"]) for x in events}
    assert len(seen) == len(events) == ver["detail_pairs"]
    for x in events:
        t, c = x["token"], x["receiver"]
        assert owners[t] == x["owner"] != c
        assert x["release_sha256"] == route_state.digest(decoder.releases[t])
    fine = {c: {t for t in tokens if owners[t] != c} for c, tokens in entry.items()}
    for c, tokens in fine.items():
        assert tokens <= set(report["fine"]["inherited_grant_pairs"][c])
        assert tokens <= coarse[c] and all((c, t) in seen for t in tokens)

    # Retain offers that can be traced to a route in the selected plan or its menu.
    saved = read(saved_path)
    assert saved["owners"] == owners and saved["limits"] == ledger["resource_limits"]
    plan = data["plan"]
    normal = data["evidence"]["R62_full_view_version"]["normalized_entry"]
    saved_bids = {f"fallback:{b.bid_id}": (b,) for b in bridge.fallback_bids(plan)}
    saved_bids.update({f"entry:{b.bid_id}": (b,) for b in _selected_bids(normal)})
    saved_bids.update(
        {f"atomic:{p.central.bundle_id}": p.component_bids for p in data["evidence"]["packages"]}
    )
    assert {col["id"] for col in saved["columns"]} == set(saved_bids)
    for col in saved["columns"]:
        assert col["source_bid_ids"] == [b.bid_id for b in saved_bids[col["id"]]]
    restricted = replace(
        full,
        public_offers_by_recipient={
            c: {t: full.public_offers_by_recipient[c][t] for t in sorted(tokens)}
            for c, tokens in coarse.items()
        },
    )
    manifest.update(
        {str(p): sha(p) for p in (audit_path, binding_path, release_path, saved_path, ledger_path)}
    )
    return SimpleNamespace(
        io=io,
        decoder=decoder,
        scenario=restricted,
        fine=fine,
        coarse=coarse,
        ledger=ledger,
        saved=saved,
        bids=saved_bids,
        manifest=manifest,
        case=case,
    )


def restrict(prepared, members):
    scenario = restrict_coalition_scenario(prepared.scenario, members)
    assert set(scenario.private_tasks_by_carrier) == set(members)
    assert set(scenario.resource_limits_by_carrier) == set(members)
    owners = {t: c for c in members for t in scenario.private_tasks_by_carrier[c]}
    assert set(scenario.evaluation_tasks) == set(owners)
    assert_hidden_guard(scenario)
    views = build_n_carrier_agent_views(
        carrier_ids=tuple(members),
        private_tasks_by_carrier=scenario.private_tasks_by_carrier,
        public_offers_by_recipient=scenario.public_offers_by_recipient,
        depot_by_carrier=scenario.depot_by_carrier,
    )
    frozen = route_state.FrozenViews.__new__(route_state.FrozenViews)
    frozen.scenario, frozen.owners, frozen._tasks = scenario, owners, {}
    frozen.initial, frozen.entry = {}, {}
    permission = {}
    for c in members:
        coarse = set(scenario.public_offers_by_recipient[c])
        assert coarse == prepared.coarse[c] & owners.keys()
        fine = prepared.fine[c] & owners.keys()
        private = dict(views[c].own_private_tasks)
        for t in sorted(fine):
            assert owners[t] in members and t in coarse
            private[t] = replace(
                scenario.private_tasks_by_carrier[owners[t]][t],
                owner=c,
                planning_xy=prepared.decoder.authorized(c, t),
            )
        frozen.initial[c] = set(private)
        frozen.entry[c] = replace(
            views[c],
            own_private_tasks=private,
            foreign_public_offers={
                t: v for t, v in views[c].foreign_public_offers.items() if t not in fine
            },
        )
        permission[c] = dict(
            owned=sorted(scenario.private_tasks_by_carrier[c]),
            coarse_records=sorted(coarse),
            inherited_cond=sorted(fine),
        )
    return scenario, frozen, permission


def attest(bids, local, required=None):
    coverage = Counter()
    cost = []
    cfg = local.scenario.protocol_config
    c = local.carrier
    depot = local.scenario.depot_by_carrier[c]
    assert len(bids) <= local.scenario.resource_limits_by_carrier[c].max_couriers
    for bid in bids:
        order = tuple(bid.planned_route_tokens)
        assert bid.carrier == c and not bid.pre_award_geometry_visible_to_central
        assert bid.route_feasible and bid.continuous_route_feasible
        assert 0 < len(order) <= cfg.max_tasks_per_route and len(set(order)) == len(order)
        assert Counter(order) == Counter(bid.covered_tokens)
        points = [depot, *(local.task(c, t).planning_xy for t in order), depot]
        length = math.fsum(math.dist(p, q) for p, q in zip(points, points[1:]))
        fee = sum(local.owners[t] != c for t in order) * cfg.disclosure_per_foreign_task_m
        bridge.same_cost(bid.local_route_length_m, length)
        bridge.same_cost(bid.disclosure_cost_m, fee)
        bridge.same_cost(bid.fixed_route_cost_m, cfg.vehicle_fixed_cost_m)
        bridge.same_cost(bid.communication_cost_m, cfg.communication_cost_m)
        assert abs(bid.risk_cost_m) <= 1e-9
        expected = math.fsum((length, fee, cfg.vehicle_fixed_cost_m, cfg.communication_cost_m))
        bridge.same_cost(bid.quoted_cost_m, expected)
        coverage.update(order)
        cost.append(expected)
    assert all(n == 1 for n in coverage.values())
    if required is not None:
        assert coverage == Counter(required)
    return math.fsum(cost)


def verify_quote(record, bids, local, tokens):
    assert record["R80_arm"] == "V" and record["uniform_cap_sec"] == CAP
    assert record["carrier"] == local.carrier and set(record["tokens"]) == tokens
    assert record["problem_key"] == local.problem_key(local.carrier, tuple(sorted(tokens)))
    assert (
        not record["cold_cache_hit"] and tuple(r["mode"] for r in record["pricing_trace"]) == MODES
    )
    cost = attest(bids, local, tokens)
    modes = []
    for row in record["pricing_trace"]:
        proof = row["proof"]
        assert tuple(row["tokens"]) == tuple(record["tokens"]) and not row["chain_cache_hit"]
        assert proof["arm"] == "V" and proof["budget_sec"] == CAP and proof["mode"] == row["mode"]
        mode_cost = attest(row["returned_bids"], local, tokens)
        assert row["route_count"] == len(row["returned_bids"])
        bridge.same_cost(mode_cost, row["returned_cost"])
        assert mode_cost <= proof["initial"]["cost"] + TOL
        modes.append(
            dict(
                mode=row["mode"],
                pid=proof["pid"],
                cost=mode_cost,
                stop=proof["stats"]["stop"],
                wall_sec=proof["wall_sec"],
                cpu_sec=proof["cpu_sec"],
                overrun_sec=proof["cap_overrun_sec"],
            )
        )
    assert cost <= min(r["cost"] for r in modes) + TOL
    return dict(
        carrier=local.carrier,
        task_count=len(tokens),
        selected_cost=cost,
        selected_solver=sorted({b.local_route_solver for b in bids}),
        modes=modes,
    )


def normal_column(bid, key, owners, phase):
    return dict(
        id=key,
        kind="normal",
        tokens=sorted(bid.covered_tokens),
        cost=float(bid.quoted_cost_m),
        resources={bid.carrier: 1},
        support=sorted({bid.carrier} | {owners[t] for t in bid.covered_tokens}),
        phase=phase,
        source_bid_ids=[bid.bid_id],
    )


def coalition(prepared, mask, members, folder, pool, master, singletons):
    scenario, frozen, permission = restrict(prepared, members)
    save(
        folder / "PERMISSIONS.json",
        dict(
            members=members, views=permission, new_disclosures=0, evaluation_geometry_access=False
        ),
    )
    local = {c: LocalFrozen(c, frozen) for c in members}
    p = PROTOCOL["nomination"]
    assert (p["rounds"], p["requests_per_owner_per_round"], p["partner_cap"]) == tuple(
        master.PROTOCOL[k]
        for k in ("contract_net_rounds", "contract_net_requests_per_owner_round", "partner_cap")
    )
    if len(members) == 1:
        assignment, nomination = master.assignment_audit(
            {c: set(ts) for c, ts in scenario.private_tasks_by_carrier.items()}, scenario, frozen
        )
        nomination.update(request_count=0, new_permission_grants=0)
    else:
        assignment, nomination = master.native_nomination(scenario, frozen)
    save(
        folder / "NOMINATION.json",
        dict(audit=nomination, assigned={c: sorted(ts) for c, ts in assignment.items()}),
    )

    saved = prepared.saved
    columns = {col["id"]: col for col in saved["columns"] if set(col["support"]) <= set(members)}
    witnesses = {key: prepared.bids[key] for key in columns}
    fallback = [key for c in members for key in saved["fallback_ids"][c]]
    if len(members) > 1:
        fallback = []
        for c in members:
            for col, bids in singletons[c]:
                assert col["support"] == [c]
                columns[col["id"]], witnesses[col["id"]] = col, bids
                fallback.append(col["id"])
    for key, bids in witnesses.items():
        grouped = {c: tuple(b for b in bids if b.carrier == c) for c in columns[key]["resources"]}
        bridge.same_cost(
            math.fsum(attest(group, local[c]) for c, group in grouped.items()), columns[key]["cost"]
        )

    # Rebuild each carrier's starting routes from its surviving tasks before requesting a quote.
    # Only the carrier-local state is sent to its corresponding quote object.
    pool._chain_cache.clear()
    proof = []
    for c in members:
        tokens = assignment[c]
        if not tokens:
            save(
                folder / f"quote_{c}.json", dict(carrier=c, task_count=0, status="empty_assignment")
            )
            continue
        own = [b for key in saved["fallback_ids"][c] for b in prepared.bids[key]]
        routes = sorted(
            (list(b.planned_route_tokens) for b in own), key=lambda r: (len(r), tuple(r))
        )
        carrier_assignment = {c: tokens}
        seed = master.seed_quote(
            c, carrier_assignment, SimpleNamespace(routes={c: routes}), local[c], local[c].scenario
        )
        seed_cost = attest(seed, local[c], tokens)
        seed_routes = sorted(
            (list(b.planned_route_tokens) for b in seed), key=lambda r: (len(r), tuple(r))
        )
        version = route_state.digest([seed_routes, local[c].problem_key(c, tuple(sorted(tokens)))])
        state = SimpleNamespace(routes={c: seed_routes}, carrier_signatures={c: version})
        oracle = CompleteRouteOracle(local[c].scenario, local[c], pool)
        assert oracle.policy_arm == "V"
        bids = tuple(oracle.quote(c, carrier_assignment, state))
        (record,) = oracle.evidence
        save_private(folder / f"quote_{c}_PRIVATE.pkl", dict(seed=seed, record=record))
        result = verify_quote(record, bids, local[c], tokens)
        result.update(status="verified", seed_cost=seed_cost)
        assert result["selected_cost"] <= seed_cost + TOL
        save(folder / f"quote_{c}.json", result)
        proof.append(result)
        for phase, choices in (("native_seed", seed), ("native_V", bids)):
            for index, bid in enumerate(choices):
                key = f"fresh:{mask:02d}:{c}:{phase}:{index:02d}"
                columns[key] = normal_column(bid, key, frozen.owners, phase)
                witnesses[key] = (bid,)

    assert len(proof) == sum(bool(ts) for ts in assignment.values())
    assert len(pool._chain_cache) == len(MODES) * len(proof)
    cover = {c: scenario.resource_limits_by_carrier[c].max_couriers for c in members}
    assert all(set(col["support"]) <= set(members) for col in columns.values())
    menu_path = folder / "MENU.json"
    save(
        menu_path,
        dict(
            columns=list(columns.values()),
            required=sorted(frozen.owners),
            limits=cover,
            fallback=fallback,
        ),
    )
    result = master.solve_summary(
        list(columns.values()), frozen.owners, cover, fallback, PROTOCOL["menu"]["master_limit_sec"]
    )
    save(folder / "MASTER.json", result)
    valid = (
        result["menu_optimality_certified"]
        and result["solver_status"] == 0
        and not result["timeout"]
        and not result["failure_reason"]
        and result["public_validation"]["route_valid"]
    )
    used = [b for key in result["selected_ids"] for b in witnesses[key]]
    costs, _ = bridge.check_cover(used, frozen.owners, cover)
    bridge.same_cost(result["planning_cost"], math.fsum(costs.values()))
    summary = dict(
        mask=mask,
        members=members,
        status="certified" if valid else "unverified",
        cost=result["planning_cost"] if valid else None,
        timeout=result["timeout"],
        failure_reason=result["failure_reason"] or (None if valid else "master_not_certified"),
        master_sha256=sha(folder / "MASTER.json"),
        menu_sha256=sha(menu_path),
        permission_sha256=sha(folder / "PERMISSIONS.json"),
        local_quote_count=len(proof),
        fresh_chains=len(MODES) * len(proof),
        selected_ids=result["selected_ids"],
    )
    if valid and len(members) == 1:
        singletons[members[0]] = [(columns[key], witnesses[key]) for key in result["selected_ids"]]
    return summary
