"""Admit the actual route run's offers and preserve atomic packages."""

from collections import Counter
import math
from pathlib import Path
from farco import ledger as bridge, authorized_views, route_state
from farco.kernels.route_decomposition import _selected_bids
from farco.kernels.multi_manager_contract_net import _assignment_from_plan
from farco.kernels.atomic_route_bundle_master import validate_atomic_bundle


def saved_columns(job, ledger):
    row, _, context, data, manifest = bridge.load(job)
    assert manifest == ledger["source_files"]
    plan, parent, evidence = data["plan"], data["parent"], data["evidence"]
    owners, limits = context["owners"], ledger["resource_limits"]
    assert ledger["N"] == len(limits) and len(limits) in (5, 10, 15)
    assert route_state.digest(route_state.signatures(parent)) == row["prefix"]["signature"]
    io, adapter = authorized_views.load_case(job["case_id"], bridge.FORMAL)
    grants = bridge.read(Path(job["result_folder"]) / "HINT_RELEASE_AUDIT.json")["events"]
    detail_pairs = {(x["receiver"], x["token"]) for x in grants}
    assert len(detail_pairs) == len(grants)
    for event in grants:
        token, receiver = event["token"], event["receiver"]
        assert owners[token] == event["owner"] != receiver
        assert event["release_sha256"] == authorized_views.digest(adapter.releases[token])

    scenario = io.make_scenario(context)
    entry_assignment = _assignment_from_plan(scenario, parent)
    columns, fallback = {}, {c: [] for c in limits}
    normal = evidence["R62_full_view_version"]["normalized_entry"]
    grand_scope = not evidence["R62_full_view_version"]["scope_restricted"]
    assert evidence["R62_full_view_version"]["owner_fallback_preserved"]
    reprice_count = 0

    def add(key, kind, bids, phase, parties):
        nonlocal reprice_count
        tokens, resources = Counter(), Counter()
        assert bids and key not in columns
        for bid in bids:
            c = bid.carrier
            order = tuple(bid.planned_route_tokens)
            assert 0 < len(order) <= 60 and len(set(order)) == len(order)
            assert Counter(order) == Counter(bid.covered_tokens)
            assert bid.route_feasible and bid.continuous_route_feasible
            assert not bid.pre_award_geometry_visible_to_central
            depot = scenario.depot_by_carrier[c]
            points = [depot]
            for t in order:
                if owners[t] == c:
                    points.append(scenario.private_tasks_by_carrier[c][t].planning_xy)
                else:
                    offer = scenario.public_offers_by_recipient[c][t]
                    if t in entry_assignment[c]:
                        assert (c, t) in detail_pairs
                        points.append(adapter.authorized(c, t))
                    else:
                        points.append(offer.coarse_xy)
            points.append(depot)
            length = math.fsum(math.dist(p, q) for p, q in zip(points, points[1:]))
            cfg = context["protocol_config"]
            fee = sum(owners[t] != c for t in order) * cfg["disclosure_per_foreign_task_m"]
            expected = math.fsum(
                (length, fee, cfg["vehicle_fixed_cost_m"], cfg["communication_cost_m"])
            )
            bridge.same_cost(length, bid.local_route_length_m)
            bridge.same_cost(fee, bid.disclosure_cost_m)
            bridge.same_cost(expected, bid.quoted_cost_m)
            assert abs(bid.risk_cost_m) <= 1e-9
            tokens.update(order)
            resources[c] += 1
            reprice_count += 1
        assert max(tokens.values()) == 1 and all(n <= limits[c] for c, n in resources.items())
        support = sorted(set(parties) | set(resources) | {owners[t] for t in tokens})
        assert set(support) <= set(limits)
        columns[key] = dict(
            id=key,
            kind=kind,
            tokens=sorted(tokens),
            resources=dict(resources),
            cost=math.fsum(b.quoted_cost_m for b in bids),
            support=support,
            contract_parties=sorted(set(parties)),
            phase=phase,
            source_bid_ids=[b.bid_id for b in bids],
        )
        return columns[key]

    for bid in bridge.fallback_bids(plan):
        key = f"fallback:{bid.bid_id}"
        c = bid.carrier
        col = add(key, "normal", (bid,), "saved_owner_fallback", (c,))
        assert col["support"] == [c]
        fallback[c].append(key)
    for c, keys in fallback.items():
        bridge.same_cost(math.fsum(columns[k]["cost"] for k in keys), ledger["d"][c])
    for bid in _selected_bids(normal):
        add(
            f"entry:{bid.bid_id}",
            "normal",
            (bid,),
            "saved_normalized_entry_selected",
            (bid.carrier,),
        )

    for step in evidence["steps"]:
        phase = step["phase"]
        for pkg in step["packages"]:
            central = pkg.central
            validate_atomic_bundle(
                pkg,
                all_task_tokens=plan.all_task_tokens,
                resource_limits=plan.carrier_resource_limits,
            )
            if phase == "U":
                (carrier,) = central.courier_units_by_carrier
                assert central.bundle_id == f"r40_u_{carrier}"
                parties = (carrier,)
            else:
                batch = int(phase.split("_")[1])
                prefix, index = central.bundle_id.rsplit("_", 1)
                assert prefix == f"r40_b{batch}"
                proposal = step["proposals"][int(index)]
                parties = (proposal["donor"], proposal["receiver"])
                assert set(central.courier_units_by_carrier) <= set(parties)
                receiving = {
                    t
                    for bid in pkg.component_bids
                    if bid.carrier == proposal["receiver"]
                    for t in bid.covered_tokens
                }
                assert set(proposal["tokens"]) <= receiving
            col = add(f"atomic:{central.bundle_id}", "bundle", pkg.component_bids, phase, parties)
            assert set(col["tokens"]) == set(central.covered_tokens)
            assert col["resources"] == dict(central.courier_units_by_carrier)
            bridge.same_cost(col["cost"], central.quoted_cost_m)

    assert {k.removeprefix("atomic:") for k in columns if k.startswith("atomic:")} == {
        b.central.bundle_id for b in evidence["packages"]
    }
    release_path = bridge.FORMAL / "inputs/releases" / f"{job['case_id']}.json"
    grant_path = Path(job["result_folder"]) / "HINT_RELEASE_AUDIT.json"
    return dict(
        columns=list(columns.values()),
        fallback_ids=fallback,
        owners=owners,
        limits=limits,
        attestation=dict(
            repriced_routes=reprice_count,
            unchanged_receiver=True,
            original_fine_pairs_checked=len(detail_pairs),
            coordinate_fields_exported=0,
            entry_was_grand_scope=grand_scope,
            new_permission_grants=0,
            replay_only=True,
            release_sha256=bridge.sha(release_path),
            grant_audit_sha256=bridge.sha(grant_path),
        ),
    )
