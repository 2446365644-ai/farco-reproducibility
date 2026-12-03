"""Check full-scan shortlist agreement, issued permissions, route coverage and quoted costs."""

from collections import Counter
from dataclasses import asdict
from decimal import Decimal, localcontext
import gzip
import math
import pickle
from farco import authorized_views as views, route_state, cond
from farco.bounded_query import wire, NODE_BATCH, RECORD_BATCH
from farco.files import read_json as read, save_json as save, file_sha256 as sha, check_inputs
from farco.initial_disclosure import encoded
from farco.route_quotation import SECONDS_PER_START
from farco.kernels.atomic_route_bundle_master import validate_atomic_bundle
from farco.kernels.multi_manager_contract_net import _assignment_from_plan
from farco.kernels.route_decomposition import _selected_bids


def messages(folder, row, index, loaded):
    original = loaded["original"]
    owners = loaded["owners"]
    known = {c: set() for c in loaded["eligible"]}
    if row["arm"] == "O":
        known = {c: set(v) for c, v in original.public_offers_by_recipient.items()}
        initial_bytes = sum(
            len(wire(asdict(v)).encode())
            for d in original.public_offers_by_recipient.values()
            for v in d.values()
        )
    else:
        for e in loaded["prefix_events"]:
            known[e["receiver"]].add(e["token"])
        initial_bytes = loaded["prefix_directory_bytes"] + sum(
            e["modeled_exchange_bytes"] for e in loaded["prefix_events"]
        )
    exposed = {c: set(v) for c, v in known.items()}
    descriptions = {c: {} for c in known}
    announced = {c: set() for c in known}
    counts, sizes = Counter(), Counter()
    phase_pairs = {}
    last_phase = None

    def accept_descriptor(c, owner, n):
        assert set(n) == {"id", "owner", "region", "count", "leaf", "version"}
        node = index[owner]["nodes"][n["id"]]
        assert n == {k: v for k, v in node.items() if k not in ("members", "children")}
        descriptions[c][(owner, n["id"])] = n
        announced[c].add((owner, n["id"]))
        if n["region"][2] == 1:
            exposed[c].update(node["members"])

    def accept_record(c, owner, data):
        t = data["task_token"]
        assert owners[t] == owner and owner != c
        assert data == {
            **asdict(original.public_offers_by_recipient[c][t]),
            "coarse_xy": list(original.public_offers_by_recipient[c][t].coarse_xy),
        }
        known[c].add(t)
        exposed[c].add(t)

    with gzip.open(folder / "MESSAGES.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            e = __import__("json").loads(line)
            if last_phase and e["phase"] != last_phase:
                phase_pairs[last_phase] = (
                    sum(map(len, known.values())),
                    sum(map(len, exposed.values())),
                )
            last_phase = e["phase"]
            a, b = e["request"], e["response"]
            c, owner, op = a["receiver"], a["owner"], a["op"]
            assert c in known and owner in known and owner != c
            assert (
                b["receiver"] == c
                and b["owner"] == owner
                and b["op"] == op
                and b["version"] == a["version"]
            )
            assert a["version"] == route_state.digest(
                [owner, list(loaded["eligible"][owner]), loaded["state_hash"]]
            )
            nbytes = len(wire(a).encode()) + len(wire(b).encode())
            assert nbytes == e["bytes"]
            counts[op] += 1
            sizes[e["phase"]] += nbytes
            if op == "records":
                assert len(a["payload"]["tokens"]) <= RECORD_BATCH
                assert len(b["payload"]["records"]) <= RECORD_BATCH
                assert [v["task_token"] for v in b["payload"]["records"]] == a["payload"]["tokens"]
                for v in b["payload"]["records"]:
                    accept_record(c, owner, v)
            elif op == "root":
                assert a["payload"] == {}
                assert len(b["payload"]["nodes"]) == 1
                assert b["payload"]["nodes"][0]["id"] == index[owner]["root"]
                accept_descriptor(c, owner, b["payload"]["nodes"][0])
            elif op == "expand":
                assert len(a["payload"]["ids"]) <= NODE_BATCH
                assert [r["id"] for r in b["payload"]["rows"]] == a["payload"]["ids"]
                for r in b["payload"]["rows"]:
                    assert set(r) == {"id", "nodes", "tokens"}, (
                        "expand must not bypass the shared records interface"
                    )
                    assert (owner, r["id"]) in announced[c]
                    node = index[owner]["nodes"][r["id"]]
                    assert [n["id"] for n in r["nodes"]] == node["children"]
                    assert r["tokens"] == (list(node["members"]) if node["leaf"] else [])
                    for n in r["nodes"]:
                        accept_descriptor(c, owner, n)
            else:
                raise AssertionError(op)
    report = row["disclosure"]
    assert report["initial_bytes"] == initial_bytes
    assert report["rpc_by_kind"] == dict(counts)
    assert report["bytes_by_phase"] == dict(sizes)
    assert report["new_query_JSON_bytes"] == sum(sizes.values())
    assert report["cumulative_JSON_bytes"] == initial_bytes + sum(sizes.values())
    assert report["rpc_calls"] == sum(counts.values()) and report["messages"] == 2 * sum(
        counts.values()
    )
    assert report["records_by_recipient"] == {c: sorted(v) for c, v in known.items()}
    assert report["positions_upper_by_recipient"] == {c: sorted(v) for c, v in exposed.items()}
    assert report["cumulative_record_pairs"] == sum(map(len, known.values()))
    assert report["cumulative_position_pairs_upper"] == sum(map(len, exposed.values()))
    assert report["descriptor_count"] == sum(map(len, descriptions.values()))
    for c, needed in loaded["prep"].items():
        assert needed <= known[c]
    return dict(
        rpc_count=sum(counts.values()),
        position_pairs=report["cumulative_position_pairs_upper"],
        extra_point_summary_pairs=report["cumulative_position_pairs_upper"]
        - report["cumulative_record_pairs"],
    )


def check_information(original, report, arm, folder):
    assert report["arm"] == arm and not report["region_gate"] and not report["new_precision"]
    prefix = report["prefix"]
    owners = {t: c for c, ts in original.private_tasks_by_carrier.items() for t in ts}
    seen = set()
    for e in prefix["events"]:
        c, t = e["receiver"], e["token"]
        assert owners[t] == e["owner"] and owners[t] != c and (c, t) not in seen
        seen.add((c, t))
        assert e["phase"] == "prefix"
        fields = asdict(original.public_offers_by_recipient[c][t])
        assert (
            route_state.digest(fields) == e["fields_sha256"]
            and len(encoded(fields)) == e["record_bytes"]
        )
        if arm == "V-SUM":
            assert e["purpose"] == "initial_broadcast"
            size = len(encoded(fields))
        else:
            req = dict(
                owner=owners[t],
                receiver=c,
                token=t,
                purpose="planning_coarse_quote",
                version="R111-v1",
            )
            resp = dict(owner=owners[t], receiver=c, token=t, fields=fields, version="R111-v1")
            size = len(encoded(req)) + len(encoded(resp))
        assert size == e["modeled_exchange_bytes"]
    assert len(seen) == prefix["prefix_pairs"] == prefix["cumulative_pairs"]
    if arm == "V-SUM":
        assert len(seen) == len(owners) * (len(original.private_tasks_by_carrier) - 1)
    directory = (
        0
        if arm == "V-SUM"
        else sum(
            len(encoded(dict(token=t, owner=v.owner, payload_units=v.payload_units)))
            for rows in original.public_offers_by_recipient.values()
            for t, v in rows.items()
        )
    )
    assert directory == prefix["directory_metadata_bytes"]
    detail = pickle.loads((folder / "QUERY_PRIVATE.pkl").read_bytes())
    loaded = {**detail["loaded_metadata"], "original": original}
    assert loaded["prefix_events"] == prefix["events"]
    disclosure = messages(
        folder,
        dict(
            arm="O" if arm == "V-SUM" else "S" if arm == "V-OD" else "B",
            disclosure=report["suffix"],
        ),
        detail["indexes"],
        loaded,
    )
    assert report["unique_task_recipient_pairs"] == report["suffix"]["cumulative_record_pairs"]
    fine = report["fine"]
    for c, tokens in fine["fine_view_pairs"].items():
        assert set(tokens) <= set(fine["inherited_grant_pairs"][c])
        assert all(owners[t] != c for t in tokens)
    assert sum(len(v) for v in fine["fine_view_pairs"].values()) == report["unique_fine_view_pairs"]
    return detail, loaded, disclosure


def verify(case_info, folder, work):
    case = case_info["case_id"]
    check_inputs(case_info, work)
    io, adapter = views.load_case(case, work)
    views.install(adapter)
    try:
        c = read(work / "inputs/contexts" / f"{case}.json")
        rel = read(work / "inputs/releases" / f"{case}.json")
        row = read(folder / "row.json")
        proc = read(folder / "PROCESS_STATUS.json")
        assert proc["exit_code"] == 0 and not proc["hard_timeout"]
        for name, key in [
            ("planning_PRIVATE.pkl", "private_sha256"),
            ("PERMISSIONS.json", "permissions_sha256"),
            ("QUERY_PRIVATE.pkl", "query_sha256"),
            ("OWNER_INDEX_PRIVATE.pkl", "index_sha256"),
            ("MESSAGES.jsonl.gz", "messages_sha256"),
        ]:
            assert sha(folder / name) == row[key]
        data = pickle.loads((folder / "planning_PRIVATE.pkl").read_bytes())
        original = io.make_scenario(c)
        assert route_state.digest(route_state.signatures(data["plan"])) == row["plan_signature"]
        assert (
            route_state.digest(route_state.signatures(data["parent"])) == row["prefix"]["signature"]
        )
        info, loaded, disclosure = check_information(
            original, read(folder / "PERMISSIONS.json"), row["study_arm"], folder
        )
        assignment = _assignment_from_plan(original, data["parent"])
        table = read(cond.TABLE)["offsets"]["nominal_bayes"]

        def xy(carrier, t):
            if c["owners"][t] == carrier:
                return c["planning_xy"][t]
            if t in assignment[carrier]:
                r = rel[t]
                j = int(__import__("json").loads(r["certificate_payload"])[0][2:])
                u = table[j]
                return (r["reported_x"] + u[0], r["reported_y"] + u[1])
            return c["public_xy"][t]

        D = lambda x: Decimal(str(x))
        route_count = 0

        def bid_cost(bid):
            nonlocal route_count
            carrier = bid.carrier
            order = tuple(bid.planned_route_tokens)
            assert (
                Counter(order) == Counter(bid.covered_tokens)
                and len(order) == len(set(order)) <= 60
            )
            assert bid.route_feasible and bid.continuous_route_feasible
            with localcontext() as ctx:
                ctx.prec = 50
                pts = (
                    [c["depots"][carrier]]
                    + [xy(carrier, t) for t in order]
                    + [c["depots"][carrier]]
                )
                dist = sum(
                    ((D(x[0]) - D(y[0])) ** 2 + (D(x[1]) - D(y[1])) ** 2).sqrt()
                    for x, y in zip(pts, pts[1:])
                )
                fee = sum(c["owners"][t] != carrier for t in order) * D(
                    c["protocol_config"]["disclosure_per_foreign_task_m"]
                )
                expected = (
                    dist
                    + fee
                    + D(c["protocol_config"]["vehicle_fixed_cost_m"])
                    + D(c["protocol_config"]["communication_cost_m"])
                )
                assert abs(dist - D(bid.local_route_length_m)) < D("1e-6"), ("length", carrier)
                assert abs(fee - D(bid.disclosure_cost_m)) < D("1e-7")
                assert abs(bid.risk_cost_m) < 1e-9 and abs(expected - D(bid.quoted_cost_m)) < D(
                    "1e-6"
                )
                route_count += 1
                return float(expected)

        def plan_check(plan):
            selected = _selected_bids(plan)
            coverage = Counter()
            resources = Counter()
            total = 0.0
            for bid in selected:
                total += bid_cost(bid)
                coverage.update(bid.covered_tokens)
                resources[bid.carrier] += 1
            assert coverage == Counter(c["owners"].keys()) and all(
                v <= c["protocol_config"]["max_couriers_per_carrier"] for v in resources.values()
            )
            assert abs(total - plan.selection.objective_value) < 1e-6
            return total

        final = plan_check(data["plan"])
        plan_check(data["parent"])
        for step in data["evidence"]["steps"]:
            plan_check(step["before"])
            plan_check(step["after"])
            assert (
                step["after"].selection.objective_value
                <= step["before"].selection.objective_value + 1e-7
            )
            for package in step["packages"]:
                validate_atomic_bundle(
                    package,
                    all_task_tokens=data["parent"].all_task_tokens,
                    resource_limits=data["parent"].carrier_resource_limits,
                )
        for quote in data["evidence"]["quote_evidence"]:
            assert quote["uniform_cap_sec"] == SECONDS_PER_START
            for bid in quote["bids"]:
                bid_cost(bid)
            for trace in quote["pricing_trace"]:
                assert (
                    trace["proof"]["arm"] == "V"
                    and trace["proof"]["budget_sec"] == SECONDS_PER_START
                )
                for bid in trace["returned_bids"]:
                    bid_cost(bid)
        frozen = route_state.FrozenViews(original, data["parent"])
        state = route_state.make_state(data["evidence"]["steps"][0]["after"], frozen)
        ranking = bound_checks = 0
        cache = {}
        for receiver, info in info["query_data"].items():
            for (batch, owner, cc), rows in info["shortlists"].items():
                assert receiver == cc
                tokens = loaded["eligible"][owner]
                for t in tokens:
                    cache.setdefault((cc, t), route_state.edge_proxy(cc, t, state, original))
                expected = sorted(
                    ((t, cache[cc, t]) for t in tokens if math.isfinite(cache[cc, t])),
                    key=lambda x: (x[1], x[0]),
                )[:8]
                assert rows == expected
                ranking += 1
            for (cc, owner, node), value in info["bounds"].items():
                assert value <= min(cache[cc, t] for t in read_index(folder, owner, node))
                bound_checks += 1
        indexes = pickle.loads((folder / "OWNER_INDEX_PRIVATE.pkl").read_bytes())
        for owner, idx in indexes.items():
            for node in idx["nodes"].values():
                x, y, w = node["region"]
                for t in node["members"]:
                    assert (
                        x * 400 <= c["public_xy"][t][0] <= (x + w - 1) * 400
                        and y * 400 <= c["public_xy"][t][1] <= (y + w - 1) * 400
                    )
        audit = read(folder / "HINT_RELEASE_AUDIT.json")
        assert len(audit["events"]) == len({(e["receiver"], e["token"]) for e in audit["events"]})
        for e in audit["events"]:
            assert c["owners"][e["token"]] == e["owner"] != e["receiver"]
            assert e["release_sha256"] == views.digest(rel[e["token"]])
        assert len(row["worker_times"]) == 4 and len(row["coordinator_times"]) == 1
        assert all(t["exit_code"] == 0 for t in row["worker_times"] + row["coordinator_times"])
        cpu = sum(
            t["kernel_cpu_sec"] + t["user_cpu_sec"]
            for t in row["worker_times"] + row["coordinator_times"]
        )
        assert abs(row["total_cpu_sec"] - row["parent_cpu_sec"] - cpu) < 1e-7
        assert abs(final - row["cost_m"]) < 1e-6
        save(
            folder / "VERIFICATION.json",
            {
                "status": "PASS_UNIFIED_E0_ROUTE",
                "case_id": case,
                "arm": row["study_arm"],
                "route_valid": True,
                "missing": 0,
                "duplicates": 0,
                "executor_view_decimal_route_checks": route_count,
                "exact_shortlist_checks": ranking,
                "bounds_checked": bound_checks,
                "native_cost": final,
                "hidden_evaluation": False,
                "permissions_checked": True,
                "detail_pairs": len(audit["events"]),
                "disclosure": disclosure,
                "row_sha256": sha(folder / "row.json"),
                "known_scope": "saved executor views, fees, coverage, permissions and query arithmetic",
            },
        )
        print("PASS_UNIFIED_E0_ROUTE", case, row["study_arm"], route_count)
    finally:
        views.uninstall()


def read_index(folder, owner, node):
    return pickle.loads((folder / "OWNER_INDEX_PRIVATE.pkl").read_bytes())[owner]["nodes"][node][
        "members"
    ]
