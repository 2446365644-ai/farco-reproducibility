"""Owner-held fixed-grid index and receiver-local conservative query."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict
from types import SimpleNamespace
import heapq
import json
import math
import time
import numpy as np
from farco.kernels.route_bids import PublicOffer
from farco.route_state import digest, edge_proxy
from farco.cond import COARSE_GRID_M

LEAF_CAPACITY = 16
NODE_BATCH = 8
RECORD_BATCH = 32


def wire(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


class OwnerIndex:
    """Group one owner's eligible tasks into regions on the coarse grid."""

    def __init__(self, owner, records, tokens, version):
        self.owner, self.records, self.version = owner, records, version
        self.nodes = {}
        self.cells = {
            t: tuple(int(round(v / COARSE_GRID_M)) for v in records[t].coarse_xy) for t in tokens
        }
        assert all(
            tuple(k * COARSE_GRID_M for k in self.cells[t]) == tuple(records[t].coarse_xy)
            for t in tokens
        )
        assert all(-65536 <= v < 65536 for p in self.cells.values() for v in p)
        self.root = self.build(tuple(tokens), -65536, -65536, 131072) if tokens else None

    def build(self, tokens, x, y, w):
        while w > 1 and len(tokens) > LEAF_CAPACITY:
            h = w // 2
            groups = {}
            for t in tokens:
                a, b = self.cells[t]
                groups.setdefault((int(a >= x + h), int(b >= y + h)), []).append(t)
            if len(groups) != 1:
                break
            (dx, dy), members = next(iter(groups.items()))
            x, y, w = x + dx * h, y + dy * h, h
        # Compress unary spatial levels even when few records remain, until
        # their first differing cell. This is still a fixed grid region.
        while w > 1:
            h = w // 2
            quadrants = {
                (int(self.cells[t][0] >= x + h), int(self.cells[t][1] >= y + h)) for t in tokens
            }
            if len(quadrants) != 1:
                break
            dx, dy = next(iter(quadrants))
            x, y, w = x + dx * h, y + dy * h, h
        key = f"b{len(self.nodes):06d}"
        node = dict(
            id=key,
            owner=self.owner,
            region=[x, y, w],
            count=len(tokens),
            leaf=len(tokens) <= LEAF_CAPACITY or w == 1,
            version=self.version,
            members=tuple(sorted(tokens)),
            children=[],
        )
        self.nodes[key] = node
        if not node["leaf"]:
            h = w // 2
            groups = {}
            for t in tokens:
                a, b = self.cells[t]
                groups.setdefault((int(a >= x + h), int(b >= y + h)), []).append(t)
            for (dx, dy), members in sorted(groups.items()):
                node["children"].append(self.build(tuple(members), x + dx * h, y + dy * h, h))
        return key

    def descriptor(self, key):
        return {k: v for k, v in self.nodes[key].items() if k not in ("members", "children")}


class OfferMap(Mapping):
    def __init__(self, channel, recipient, owners):
        self.channel, self.recipient = channel, recipient
        self.tokens = tuple(t for t, o in owners.items() if o != recipient)
        self.members = set(self.tokens)

    def __iter__(self):
        return iter(self.tokens)

    def __len__(self):
        return len(self.tokens)

    def __contains__(self, t):
        return t in self.members

    def __getitem__(self, t):
        if t not in self.members:
            raise KeyError(t)
        if t not in self.channel.cache[self.recipient]:
            raise PermissionError("record not released; request through the channel")
        return self.channel.cache[self.recipient][t]


class Channel:
    """Trusted single-host transport simulator. No fine geometry at the server."""

    def __init__(self, loaded, arm):
        self.arm = arm
        self.owners = dict(loaded["owners"])
        self.carriers = tuple(sorted(loaded["eligible"]))
        self.eligible = loaded["eligible"]
        self.cache = {c: {} for c in self.carriers}
        self.exposed = {c: set() for c in self.carriers}
        self.descriptors = {c: {} for c in self.carriers}
        self.opened = {c: set() for c in self.carriers}
        self.expansion_cache = {c: {} for c in self.carriers}
        self.indexes = {}
        self.public = {}
        original = loaded["original"]
        for owner in self.carriers:
            receiver = next(c for c in self.carriers if c != owner)
            self.public[owner] = {
                t: original.public_offers_by_recipient[receiver][t]
                for t, o in self.owners.items()
                if o == owner
            }
        self.messages = []
        self.calls = Counter()
        self.bytes = Counter()
        self.phase = "prepare"
        self.phase_pair_counts = {}
        if arm == "O":
            for c in self.carriers:
                self.cache[c] = dict(original.public_offers_by_recipient[c])
                self.exposed[c] = set(self.cache[c])
            self.initial_bytes = sum(
                len(wire(asdict(v)).encode()) for r in self.cache.values() for v in r.values()
            )
        else:
            for e in loaded["prefix_events"]:
                c, t = e["receiver"], e["token"]
                record = self.public[self.owners[t]][t]
                assert digest(asdict(record)) == e["fields_sha256"]
                self.cache[c][t] = record
                self.exposed[c].add(t)
            self.initial_bytes = loaded["prefix_directory_bytes"] + sum(
                e["modeled_exchange_bytes"] for e in loaded["prefix_events"]
            )
        self.initial_pairs = sum(map(len, self.exposed.values()))
        self.maps = {c: OfferMap(self, c, self.owners) for c in self.carriers}
        self.scenario = SimpleNamespace(
            public_offers_by_recipient=self.maps,
            protocol_config=original.protocol_config,
            depot_by_carrier=original.depot_by_carrier,
            resource_limits_by_carrier=original.resource_limits_by_carrier,
        )
        self.version = {
            c: digest([c, list(loaded["eligible"][c]), loaded["state_hash"]]) for c in self.carriers
        }
        self.index_build_sec = 0.0

    def initialize_indexes(self):
        start = time.perf_counter()
        self.indexes = {
            c: OwnerIndex(c, self.public[c], self.eligible[c], self.version[c])
            for c in self.carriers
        }
        self.index_build_sec = time.perf_counter() - start

    def record(self, receiver, owner, op, payload, response):
        request = dict(
            receiver=receiver, owner=owner, op=op, payload=payload, version=self.version[owner]
        )
        answer = dict(
            receiver=receiver, owner=owner, op=op, payload=response, version=self.version[owner]
        )
        a, b = wire(request), wire(answer)
        # Bytes and message content are recorded from the same serialized bodies.
        self.messages.append(
            dict(
                phase=self.phase,
                request=request,
                response=answer,
                bytes=len(a.encode()) + len(b.encode()),
            )
        )
        self.calls[op] += 1
        self.bytes[self.phase] += len(a.encode()) + len(b.encode())
        return json.loads(b)["payload"]

    def fetch(self, receiver, tokens, purpose):
        if receiver not in self.cache:
            raise PermissionError("unknown recipient")
        groups = {}
        for t in sorted(set(tokens)):
            if t not in self.owners or self.owners[t] == receiver:
                raise PermissionError("invalid foreign token")
            if t not in self.cache[receiver]:
                groups.setdefault(self.owners[t], []).append(t)
        for owner, missing in sorted(groups.items()):
            for start in range(0, len(missing), RECORD_BATCH):
                chunk = missing[start : start + RECORD_BATCH]
                response = self.record(
                    receiver,
                    owner,
                    "records",
                    dict(tokens=chunk, purpose=purpose),
                    dict(records=[asdict(self.public[owner][t]) for t in chunk]),
                )
                self.accept_records(receiver, owner, response["records"])

    def accept_records(self, receiver, owner, records):
        for row in records:
            value = PublicOffer(**{**row, "coarse_xy": tuple(row["coarse_xy"])})
            assert (
                value.owner == owner
                and self.owners[value.task_token] == owner
                and owner != receiver
            )
            assert value == self.public[owner][value.task_token]
            self.cache[receiver][value.task_token] = value
            self.exposed[receiver].add(value.task_token)

    def accept_descriptors(self, receiver, owner, rows):
        for row in rows:
            assert set(row) == {"id", "owner", "region", "count", "leaf", "version"}
            assert row["owner"] == owner and row["version"] == self.version[owner]
            key = (owner, row["id"])
            self.descriptors[receiver][key] = row
            if row["region"][2] == 1:
                # Conservative audit: count all actual members as identified,
                # although members are NOT included in the descriptor.
                self.exposed[receiver].update(self.indexes[owner].nodes[row["id"]]["members"])

    def root(self, receiver, owner):
        if receiver not in self.cache or owner not in self.indexes or receiver == owner:
            raise PermissionError("invalid region request")
        idx = self.indexes[owner]
        if idx.root is None:
            return None
        key = (owner, idx.root)
        if key not in self.descriptors[receiver]:
            response = self.record(
                receiver, owner, "root", {}, dict(nodes=[idx.descriptor(idx.root)])
            )
            self.accept_descriptors(receiver, owner, response["nodes"])
        return self.descriptors[receiver][key]

    def expand(self, receiver, owner, ids):
        if len(ids) > NODE_BATCH:
            raise PermissionError("node batch exceeded")
        idx = self.indexes[owner]
        pending = [i for i in ids if (owner, i) not in self.opened[receiver]]
        for i in ids:
            if (owner, i) not in self.descriptors[receiver]:
                raise PermissionError("node not announced")
        if pending:
            answer = []
            for i in pending:
                node = idx.nodes[i]
                answer.append(
                    dict(
                        id=i,
                        nodes=[idx.descriptor(k) for k in node["children"]],
                        tokens=list(node["members"]) if node["leaf"] else [],
                    )
                )
            response = self.record(receiver, owner, "expand", dict(ids=pending), dict(rows=answer))
            for row in response["rows"]:
                self.accept_descriptors(receiver, owner, row["nodes"])
                self.opened[receiver].add((owner, row["id"]))
                self.expansion_cache[receiver][(owner, row["id"])] = dict(
                    nodes=row["nodes"], tokens=row["tokens"]
                )
        return [self.expansion_cache[receiver][(owner, i)] for i in ids]

    def checkpoint(self, phase):
        self.phase_pair_counts[phase] = dict(
            records=sum(map(len, self.cache.values())),
            positions_upper=sum(map(len, self.exposed.values())),
        )

    def report(self):
        return dict(
            initial_pairs=self.initial_pairs,
            initial_bytes=self.initial_bytes,
            cumulative_record_pairs=sum(map(len, self.cache.values())),
            cumulative_position_pairs_upper=sum(map(len, self.exposed.values())),
            descriptor_count=sum(map(len, self.descriptors.values())),
            point_descriptors=sum(
                d["region"][2] == 1 for rows in self.descriptors.values() for d in rows.values()
            ),
            rpc_calls=sum(self.calls.values()),
            messages=2 * sum(self.calls.values()),
            rpc_by_kind=dict(self.calls),
            new_query_JSON_bytes=sum(self.bytes.values()),
            cumulative_JSON_bytes=self.initial_bytes + sum(self.bytes.values()),
            bytes_by_phase=dict(self.bytes),
            phase_pairs=self.phase_pair_counts,
            index_build_sec=self.index_build_sec,
            records_by_recipient={c: sorted(v) for c, v in self.cache.items()},
            positions_upper_by_recipient={c: sorted(v) for c, v in self.exposed.items()},
            actual_network=False,
            formal_privacy=False,
            position_metric_is_conservative_not_general_inference_proof=True,
        )


class Query:
    """Score eligible tasks for a fixed receiving-carrier route state."""

    def __init__(self, channel, state):
        self.channel = channel
        self.local = {
            c: SimpleNamespace(
                assignment={c: state.assignment[c]},
                routes={c: state.routes[c]},
                xy={c: state.xy[c]},
                carrier_signatures={c: state.carrier_signatures[c]},
            )
            for c in state.assignment
        }
        self.score_cache = {}
        self.bounds = {}
        self.bound_geometries = {}
        self.counts = Counter()
        self.shortlists = {}
        self.cheap_menus = {}
        self.pruned = []
        self.batch = 0
        self.original_scores = {}

    def observe(self, c, owner, selected, prices):
        self.shortlists[(self.batch, owner, c)] = [(t, prices[t]) for t in selected]

    def score(self, c, t):
        key = (c, t)
        if key not in self.score_cache:
            self.score_cache[key] = edge_proxy(c, t, self.local[c], self.channel.scenario)
            self.counts["exact_proxy_evaluations"] += 1
        return self.score_cache[key]

    def original_proxy(self, c, t, state, scenario):
        value = edge_proxy(c, t, self.local[c], self.channel.scenario)
        self.counts["exact_proxy_evaluations"] += 1
        self.original_scores[(c, t)] = value
        return value

    def geometry(self, c):
        if c not in self.bound_geometries:
            s = self.local[c]
            p = self.channel.scenario.protocol_config
            depot = self.channel.scenario.depot_by_carrier[c]
            edges = []
            for route in s.routes[c]:
                if len(route) >= int(p.max_tasks_per_route):
                    continue
                pts = [depot] + [s.xy[c][t] for t in route] + [depot]
                edges.extend(zip(pts[:-1], pts[1:]))
            a = np.array([e[0] for e in edges], dtype=float).reshape((-1, 2))
            b = np.array([e[1] for e in edges], dtype=float).reshape((-1, 2))
            lengths = np.array([math.dist(x, y) for x, y in edges])
            fixed = float(p.vehicle_fixed_cost_m) + float(p.communication_cost_m)
            new = (
                len(s.routes[c]) < self.channel.scenario.resource_limits_by_carrier[c].max_couriers
            )
            scale = max([1.0, *map(abs, depot), *(abs(v) for pt in s.xy[c].values() for v in pt)])
            margin = 1e-8 * (1 + scale + max(lengths, default=0.0) + abs(fixed))
            self.bound_geometries[c] = (a, b, lengths, np.array(depot), fixed, new, margin)
        return self.bound_geometries[c]

    def bound(self, c, owner, node):
        """Bound the cost of inserting a task or opening a route for it anywhere in this region."""
        key = (c, owner, node["id"])
        if key in self.bounds:
            return self.bounds[key]
        a, b, lengths, depot, fixed, new, margin = self.geometry(c)
        x, y, w = node["region"]
        lower = np.array([x, y], dtype=float) * COARSE_GRID_M
        upper = np.array([x + w - 1, y + w - 1], dtype=float) * COARSE_GRID_M

        def distance(points):
            delta = np.maximum(np.maximum(lower - points, points - upper), 0)
            return np.hypot(delta[..., 0], delta[..., 1])

        value = (
            float(np.min(np.maximum(0, distance(a) + distance(b) - lengths)))
            if len(a)
            else math.inf
        )
        if new:
            value = min(value, 2 * float(distance(depot)) + fixed)
        value = value - margin if math.isfinite(value) else value
        self.bounds[key] = value
        self.counts["region_bound_evaluations"] += 1
        return value

    def shortlist(self, c, owner, tokens, state):
        tokens = tuple(tokens)
        allowed = set(tokens)
        if self.channel.arm == "S":
            self.channel.fetch(c, tokens, "original_scan")
            prices = {t: self.score(c, t) for t in tokens}
        else:
            root = self.channel.root(c, owner)
            prices = {t: self.score(c, t) for t in tokens if t in self.channel.cache[c]}
            queue = []
            if root is not None:
                heapq.heappush(queue, (self.bound(c, owner, root), root["id"], root))
            margin = self.geometry(c)[-1]
            while queue:
                ranked = sorted(
                    (t for t in prices if math.isfinite(prices[t])), key=lambda t: (prices[t], t)
                )[:8]
                theta = prices[ranked[-1]] if len(ranked) == 8 else math.inf
                if len(ranked) == 8 and queue[0][0] > theta + margin:
                    self.pruned.extend(
                        dict(
                            batch=self.batch,
                            receiver=c,
                            owner=owner,
                            node=i,
                            lower_bound=lb,
                            threshold=theta,
                        )
                        for lb, i, n in queue
                    )
                    break
                take = []
                while (
                    queue
                    and len(take) < NODE_BATCH
                    and (len(ranked) < 8 or queue[0][0] <= theta + margin)
                ):
                    take.append(heapq.heappop(queue))
                replies = self.channel.expand(c, owner, [i for lb, i, n in take])
                self.channel.fetch(
                    c, [t for r in replies for t in r["tokens"]], "queried_leaf_records"
                )
                for response in replies:
                    for t in response["tokens"]:
                        assert t in allowed
                        prices[t] = self.score(c, t)
                    for node in response["nodes"]:
                        heapq.heappush(queue, (self.bound(c, owner, node), node["id"], node))
        selected = sorted(
            (t for t in prices if math.isfinite(prices[t])), key=lambda t: (prices[t], t)
        )[:8]
        rows = [(t, prices[t]) for t in selected]
        self.shortlists[(self.batch, owner, c)] = rows
        return selected, {t: prices[t] for t in selected}
