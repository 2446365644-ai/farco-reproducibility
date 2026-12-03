"""Coordinator process: public summaries, scalar RPCs, and original masters."""

from collections import Counter
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from farco import messages as wire

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.dont_write_bytecode = True
READ_DENIALS = 0


def data_read_guard(event, args):
    global READ_DENIALS
    if event == "open" and args and isinstance(args[0], (str, bytes)):
        path = Path(os.fsdecode(args[0])).resolve()
        run_dir = Path(os.environ["FARCO_RELEASE_RUN"])
        if not (path.is_relative_to(ROOT) or path.is_relative_to(run_dir)):
            return
        if path.suffix.lower() in {
            ".pkl",
            ".pickle",
            ".json",
            ".jsonl",
            ".csv",
            ".tsv",
            ".npy",
            ".npz",
            ".gz",
        }:
            READ_DENIALS += 1
            raise PermissionError("Coordinator workspace data-file access denied")


sys.addaudithook(data_read_guard)
from farco.kernels.route_bidding_protocol import CarrierResourceLimit, NCarrierCentralRouteBid
from farco.kernels.route_bidding_selection import (
    solve_n_carrier_bid_cover_milp,
    solve_n_carrier_bid_cover_lp_prices,
)
from farco.kernels.atomic_route_bundle_master import (
    CentralBundleBid,
    solve_atomic_bundle_cover_milp,
)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def decode_normal(row):
    return NCarrierCentralRouteBid(
        **{
            **row,
            "covered_tokens": tuple(row["covered_tokens"]),
            "owner_set": tuple(row["owner_set"]),
        }
    )


def decode_bundle(row):
    return CentralBundleBid(**{**row, "covered_tokens": tuple(row["covered_tokens"])})


def master(op, payload):
    wire.command(op, payload)
    normal = tuple(decode_normal(r) for r in payload["normal"])
    common = dict(
        all_task_tokens=tuple(payload["all_task_tokens"]),
        carrier_resource_limits={
            c: CarrierResourceLimit(v) for c, v in payload["resource_limits"].items()
        },
    )
    if op == "lp":
        result = solve_n_carrier_bid_cover_lp_prices(normal, **common)
    elif op == "milp":
        result = solve_n_carrier_bid_cover_milp(
            normal,
            **common,
            own_only_fallback_bid_ids=tuple(payload["fallback_ids"]),
            time_limit_sec=payload["time_limit_sec"],
        )
    else:
        result = solve_atomic_bundle_cover_milp(
            normal,
            tuple(decode_bundle(r) for r in payload["bundles"]),
            **common,
            fallback_route_bid_ids=tuple(payload["fallback_ids"]),
            time_limit_sec=payload["time_limit_sec"],
        )
    return asdict(result)


def send(value):
    sys.stdout.write(wire.dumps(value) + "\n")
    sys.stdout.flush()


RPC_ID = 0
RPC_COUNTS = Counter()


def rpc(carrier, operation, payload):
    global RPC_ID
    wire.rpc_request(operation, payload)
    RPC_ID += 1
    request_id = RPC_ID
    send(dict(type="rpc", id=request_id, carrier=carrier, op=operation, payload=payload))
    line = sys.stdin.readline()
    if not line:
        raise RuntimeError("Carrier host disconnected")
    reply = json.loads(line)
    if reply.get("type") != "rpc_result" or reply.get("id") != request_id:
        raise ValueError("RPC response mismatch")
    if not reply.get("ok"):
        raise RuntimeError("Carrier operation failed")
    wire.rpc_response(operation, reply["payload"])
    RPC_COUNTS[operation] += 1
    return reply["payload"]


class SummaryCoordinator:
    """No scenario, actor object, coordinate or complete route in state."""

    def __init__(self, initial):
        wire.command("suffix", initial)
        self.normal = initial["normal"]
        self.all_tokens = initial["all_task_tokens"]
        self.resources = initial["resource_limits"]
        self.fallback_ids = initial["fallback_ids"]
        self.carriers = tuple(sorted(self.resources))
        self.current_ids = list(initial["selected_ids"])
        self.current_cost = initial["objective_value"]
        self.deadline = initial["deadline"]
        self.capacity = initial["capacity"]
        self.by_id = {r["bid_id"]: r for r in self.normal}
        self.bundles = []
        self.bundle_route_ids = {}
        self.catalog = {}
        self.gain_cache = {}
        self.tried = set()
        self.counts = Counter()

    def assignment(self):
        result = {c: [] for c in self.carriers}
        for route_id in self.current_ids:
            row = self.by_id[route_id]
            result[row["executor"]].extend(row["covered_tokens"])
        assert Counter(t for rows in result.values() for t in rows) == Counter(self.all_tokens)
        return {c: sorted(ts) for c, ts in result.items()}

    def quote(self, carrier, tokens, reference):
        reply = rpc(carrier, "quote", {"tokens": sorted(tokens), "reference": reference})
        assert Counter(t for row in reply["bids"] for t in row["covered_tokens"]) == Counter(tokens)
        for row in reply["bids"]:
            assert row["executor"] == carrier
            if row["bid_id"] in self.by_id:
                assert self.by_id[row["bid_id"]] == row
            self.by_id[row["bid_id"]] = row
        return reply["bids"]

    def add_bundle(self, bundle_id, components):
        tokens = [t for row in components for t in row["covered_tokens"]]
        assert tokens and len(tokens) == len(set(tokens))
        assert all(r["route_feasible"] and r["continuous_route_feasible"] for r in components)
        resources = Counter()
        for row in components:
            assert row["courier_units"] == 1
            resources[row["executor"]] += 1
        row = dict(
            bundle_id=bundle_id,
            covered_tokens=sorted(tokens),
            quoted_cost_m=float(sum(float(r["quoted_cost_m"]) for r in components)),
            courier_units_by_carrier=dict(sorted(resources.items())),
            communication_payload_units=float(
                sum(float(r["communication_payload_units"]) for r in components)
            ),
            route_feasible=True,
            continuous_route_feasible=True,
        )
        wire.bundle(row)
        ids = [r["bid_id"] for r in components]
        self.bundles.append(row)
        self.bundle_route_ids[bundle_id] = ids
        rpc("_assembler", "register_bundle", {"summary": row, "route_ids": ids})

    def select(self, phase, nominations=None, completed=None, audit=None):
        result = master(
            "atomic",
            dict(
                normal=self.normal,
                bundles=self.bundles,
                all_task_tokens=self.all_tokens,
                resource_limits=self.resources,
                fallback_ids=self.fallback_ids,
                time_limit_sec=10.0,
            ),
        )
        fallback = result["objective_value"] > self.current_cost + 1e-8
        ids = list(result["selected_route_bid_ids"])
        for bundle_id in result["selected_bundle_ids"]:
            ids.extend(self.bundle_route_ids[bundle_id])
        if not fallback:
            self.current_ids = ids
            self.current_cost = result["objective_value"]
        rpc(
            "_assembler",
            "checkpoint",
            dict(
                phase=phase,
                selection=result,
                fallback=fallback,
                selected_ids=self.current_ids,
                objective_value=self.current_cost,
                nominations=nominations or [],
                proposals=completed or [],
                audit=audit or {},
            ),
        )
        return result

    def request_key(self, row):
        return digest(
            [
                row["donor"],
                row["receiver"],
                row["tokens"],
                self.catalog[row["donor"]]["version"],
                self.catalog[row["receiver"]]["version"],
            ]
        )

    def nominate(self, batch):
        began = time.perf_counter()
        cheap = []
        for receiver in self.carriers:
            for donor in self.carriers:
                if donor == receiver:
                    continue
                short = rpc(receiver, "shortlist", {"tokens": self.catalog[donor]["tokens"]})
                values = rpc(donor, "cheap", short)
                cheap.extend(dict(donor=donor, receiver=receiver, **row) for row in values["rows"])
        cheap.sort(key=lambda r: (-r["cheap_gain_m"], r["donor"], r["receiver"], r["tokens"]))
        candidates = []
        for row in cheap[:200]:
            key = self.request_key(row)
            if key in self.gain_cache:
                self.counts["local_quote_cache_hits"] += 1
                gain = self.gain_cache[key]
            else:
                donor, receiver, selected = row["donor"], row["receiver"], row["tokens"]
                if not set(selected) <= set(self.catalog[donor]["tokens"]):
                    continue
                if (
                    len(self.catalog[receiver]["assigned_tokens"]) + len(selected)
                    > self.capacity * self.resources[receiver]
                ):
                    continue  # Native Requests.gain does not cache this ineligible case.
                value = rpc(receiver, "insert", {"tokens": selected})
                self.counts["local_group_insertion_evaluations"] += 1
                gain = (
                    None
                    if not value["feasible"]
                    else row["removal_m"] - float(value["incremental_m"])
                )
                self.gain_cache[key] = gain
            if gain is None or gain <= 1e-9 or key in self.tried:
                continue
            # removal_m belongs to the RPC valuation record, not the native
            # Requests.generate candidate schema.
            candidates.append(
                {k: row[k] for k in ("donor", "receiver", "tokens", "cheap_gain_m")}
                | {"gain_m": float(gain), "context_key": key}
            )
        candidates.sort(key=lambda r: (-r["gain_m"], r["donor"], r["receiver"], r["tokens"]))
        selected, relations = [], set()
        for row in candidates:
            pair = row["donor"], row["receiver"]
            if pair in relations:
                continue
            relations.add(pair)
            selected.append(row)
            if len(selected) == 3:
                break
        return selected, dict(
            batch=batch,
            generated_menu_size=len(cheap),
            local_quote_shortlist=min(len(cheap), 200),
            positive_untried_candidates=len(candidates),
            request_generation_wall_sec=time.perf_counter() - began,
            all_candidates=candidates,
        )

    def run(self):
        entry = self.assignment()
        soft = False
        u_count = 0
        for carrier in self.carriers:
            if time.perf_counter() >= self.deadline:
                soft = True
                break
            if not entry[carrier]:
                continue
            self.add_bundle(f"r40_u_{carrier}", self.quote(carrier, entry[carrier], "entry"))
            u_count += 1
        self.select("U")
        reference = self.assignment()
        for carrier in self.carriers:
            local_ids = [r for r in self.current_ids if self.by_id[r]["executor"] == carrier]
            self.catalog[carrier] = rpc(
                carrier, "activate", {"route_ids": local_ids, "reference": "U"}
            )
            assert self.catalog[carrier]["assigned_tokens"] == reference[carrier]
        batches = proposals = 0
        for batch in (1, 2):
            if time.perf_counter() >= self.deadline:
                soft = True
                break
            nominations, audit = self.nominate(batch)
            done = []
            for row in nominations:
                if time.perf_counter() >= self.deadline:
                    soft = True
                    break
                donor, receiver, moved = row["donor"], row["receiver"], set(row["tokens"])
                donor_tasks = set(reference[donor]) - moved
                receiver_tasks = set(reference[receiver]) | moved
                assert Counter(donor_tasks) + Counter(receiver_tasks) == Counter(
                    reference[donor]
                ) + Counter(reference[receiver])
                components = self.quote(donor, donor_tasks, "U") + self.quote(
                    receiver, receiver_tasks, "U"
                )
                self.add_bundle(f"r40_b{batch}_{len(done)}", components)
                done.append(row)
                self.tried.add(self.request_key(row))
            self.select(f"batch_{batch}", nominations, done, audit)
            proposals += len(done)
            batches += 1
        return dict(
            soft_limit_reached=soft,
            initial_carriers_quoted=u_count,
            transfer_proposals_quoted=proposals,
            completed_batches=batches,
            generated_atomic_packages=len(self.bundles),
            central_request_counts=dict(self.counts),
            central_state_keys=sorted(vars(self)),
            final_selected_ids=self.current_ids,
            final_objective=self.current_cost,
            role="summary_only_coordinator",
        )


def main():
    for line in sys.stdin:
        envelope = None
        try:
            envelope = json.loads(line)
            wire.exact(envelope, {"type", "id", "op", "payload"})
            assert envelope["type"] == "command"
            op, value = envelope["op"], envelope["payload"]
            wire.command(op, value)
            if op == "hello":
                result = dict(
                    pid=os.getpid(), role="summary_only_coordinator", data_file_guard=True
                )
            elif op == "test_read_denial":
                try:
                    (ROOT / "R108_COORDINATOR_MUST_NOT_READ.json").read_text()
                except PermissionError:
                    result = dict(denied=True, data_read_denials=READ_DENIALS)
                else:
                    raise AssertionError("data-file guard absent")
            elif op == "stop":
                result = dict(
                    pid=os.getpid(), data_read_denials=READ_DENIALS, rpc_counts=dict(RPC_COUNTS)
                )
            elif op == "suffix":
                result = SummaryCoordinator(value).run()
            else:
                result = master(op, value)
            send(dict(type="result", id=envelope["id"], ok=True, payload=result))
            if op == "stop":
                return
        except BaseException as error:
            traceback.print_exc(file=sys.stderr)
            send(
                dict(
                    type="result",
                    id=None if envelope is None else envelope.get("id"),
                    ok=False,
                    code=type(error).__name__,
                )
            )


if __name__ == "__main__":
    main()
