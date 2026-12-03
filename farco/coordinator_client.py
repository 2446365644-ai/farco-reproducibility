"""Transport to the isolated coordinator; never sends routing objects."""

from collections import Counter
from dataclasses import asdict
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from farco import messages as wire


class Client:
    def __init__(self, folder, ledger=None):
        self.folder = Path(folder)
        self.ledger = ledger
        self.process = None
        self.stderr = None
        self.transcript = None
        self.next_id = 0
        self.handler = None
        self.counts = Counter()
        self.bytes = Counter()
        self.stop_record = None
        self.phase = "prefix"

    def start(self):
        if self.process is not None:
            return
        self.stderr = (self.folder / "coordinator.stderr.log").open("x", encoding="utf-8")
        self.transcript = gzip.open(
            self.folder / "CENTRAL_MESSAGES.jsonl.gz", "xt", encoding="utf-8", compresslevel=1
        )
        executable = sys.executable
        environment = None
        if os.name == "nt" and sys.prefix != sys.base_prefix:
            # Use CPython's Windows spawn convention so the account belongs to the actual coordinator.
            executable = sys._base_executable
            environment = dict(os.environ, __PYVENV_LAUNCHER__=sys.executable)
        self.process = subprocess.Popen(
            [executable, "-B", "-X", "utf8", "-m", "farco.coordinator"],
            cwd=Path(__file__).resolve().parents[1],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            env=environment,
            text=True,
            encoding="utf-8",
            bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if self.ledger is not None:
            self.ledger.attach_pid(self.process.pid)
        hello = self.call("hello", {})
        assert hello["pid"] == self.process.pid

    def record(self, direction, envelope):
        raw = wire.dumps(envelope)
        kind = f"{self.phase}:{direction}:{envelope.get('op', envelope['type'])}"
        self.counts[kind] += 1
        self.bytes[kind] += len(raw.encode("utf-8"))
        self.transcript.write(
            json.dumps(
                dict(direction=direction, phase=self.phase, message=envelope),
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        )

    def send(self, envelope):
        self.record("to_central", envelope)
        self.process.stdin.write(wire.dumps(envelope) + "\n")
        self.process.stdin.flush()

    def call(self, op, payload, validate=True):
        if self.process is None:
            self.start()
        if validate:
            wire.command(op, payload)
        self.next_id += 1
        number = self.next_id
        # Invalid test payloads bypass the local checker only; the server must reject.
        envelope = dict(type="command", id=number, op=op, payload=payload)
        if validate:
            self.send(envelope)
        else:
            raw = json.dumps(envelope, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            self.process.stdin.write(raw + "\n")
            self.process.stdin.flush()
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("coordinator exited before response")
            reply = json.loads(line)
            self.record("from_central", reply)
            if reply["type"] == "rpc":
                wire.rpc_request(reply["op"], reply["payload"])
                if self.handler is None:
                    raise RuntimeError("carrier callback absent")
                try:
                    answer = self.handler(reply["carrier"], reply["op"], reply["payload"])
                    wire.rpc_response(reply["op"], answer)
                except BaseException:
                    self.send(dict(type="rpc_result", id=reply["id"], ok=False, payload=None))
                    # Consume the failed command's terminal response before a
                    # later stop command, preserving the original local error.
                    terminal = self.process.stdout.readline()
                    if terminal:
                        self.record("from_central", json.loads(terminal))
                    raise
                self.send(dict(type="rpc_result", id=reply["id"], ok=True, payload=answer))
            else:
                assert reply["type"] == "result" and reply["id"] == number
                if not reply["ok"]:
                    raise ValueError("coordinator rejected operation: " + reply["code"])
                wire.scan(reply["payload"])
                return reply["payload"]

    def close(self):
        if self.process is None or self.stop_record is not None:
            return
        if self.process.poll() is None:
            self.stop_record = self.call("stop", {})
            self.process.stdin.close()
            self.process.wait(timeout=30)
        else:
            self.stop_record = {"unexpected_exit": self.process.returncode}
        self.transcript.close()
        self.stderr.close()
        if self.process.returncode:
            raise RuntimeError("coordinator process failed")

    def summary(self):
        return dict(
            pid=None if self.process is None else self.process.pid,
            exit_code=None if self.process is None else self.process.returncode,
            message_count=sum(self.counts.values()),
            json_body_bytes=sum(self.bytes.values()),
            counts=dict(self.counts),
            bytes_by_kind=dict(self.bytes),
            stop=self.stop_record,
            includes_network_headers=False,
            real_network_experiment=False,
        )


def normal_rows(bids):
    rows = [asdict(b) for b in bids]
    rows = json.loads(json.dumps(rows))
    for row in rows:
        wire.normal(row)
    return rows


class MasterBridge:
    """Patch all loaded aliases to the three existing central-only solvers."""

    def __init__(self, client):
        from farco.kernels.route_bidding_selection import (
            solve_n_carrier_bid_cover_milp,
            solve_n_carrier_bid_cover_lp_prices,
            CentralSelectionResult,
            LpPriceResult,
        )
        from farco.kernels.atomic_route_bundle_master import (
            solve_atomic_bundle_cover_milp,
            AtomicBundleSelectionResult,
        )

        self.client = client
        self.originals = (
            solve_n_carrier_bid_cover_milp,
            solve_n_carrier_bid_cover_lp_prices,
            solve_atomic_bundle_cover_milp,
        )
        self.types = (CentralSelectionResult, LpPriceResult, AtomicBundleSelectionResult)
        self.changes = []

    def call(
        self,
        kind,
        bids,
        all_task_tokens,
        carrier_resource_limits,
        fallback_ids=None,
        time_limit_sec=None,
        bundles=None,
    ):
        payload = dict(
            normal=normal_rows(bids),
            all_task_tokens=list(all_task_tokens),
            resource_limits={c: int(r.max_couriers) for c, r in carrier_resource_limits.items()},
        )
        if kind != "lp":
            payload.update(fallback_ids=list(fallback_ids), time_limit_sec=float(time_limit_sec))
        if kind == "atomic":
            payload["bundles"] = json.loads(json.dumps([asdict(b) for b in bundles]))
        result = self.client.call(kind, payload)
        for field in ("selected_bid_ids", "selected_route_bid_ids", "selected_bundle_ids"):
            if field in result:
                result[field] = tuple(result[field])
        return self.types[("milp", "lp", "atomic").index(kind)](**result)

    def install(self):
        def milp(
            central_bids,
            *,
            all_task_tokens,
            carrier_resource_limits,
            own_only_fallback_bid_ids,
            time_limit_sec,
        ):
            return self.call(
                "milp",
                central_bids,
                all_task_tokens,
                carrier_resource_limits,
                own_only_fallback_bid_ids,
                time_limit_sec,
            )

        def lp(central_bids, *, all_task_tokens, carrier_resource_limits):
            return self.call("lp", central_bids, all_task_tokens, carrier_resource_limits)

        def atomic(
            normal_bids,
            bundle_bids,
            *,
            all_task_tokens,
            carrier_resource_limits,
            fallback_route_bid_ids,
            time_limit_sec=120.0,
        ):
            return self.call(
                "atomic",
                normal_bids,
                all_task_tokens,
                carrier_resource_limits,
                fallback_route_bid_ids,
                time_limit_sec,
                bundle_bids,
            )

        replacements = (milp, lp, atomic)
        for module in list(sys.modules.values()):
            namespace = getattr(module, "__dict__", None)
            if namespace is None or module is sys.modules[__name__]:
                continue
            for name, value in list(namespace.items()):
                for original, replacement in zip(self.originals, replacements):
                    if value is original:
                        self.changes.append((namespace, name, value))
                        namespace[name] = replacement
                        break
        assert self.changes

    def restore(self):
        for namespace, name, original in reversed(self.changes):
            namespace[name] = original
        self.changes.clear()
