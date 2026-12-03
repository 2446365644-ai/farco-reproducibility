"""Build the common route reference and exchange bounded queries and complete quotes."""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
import time
from farco.route_state import digest
from farco.kernels.multi_manager_contract_net import _assignment_from_plan
from farco import carrier_service
from farco import bounded_query as q


def loaded_for(original_scenario, parent, broker):
    owners = broker.owners
    assignment = _assignment_from_plan(original_scenario, parent)
    eligible = {
        c: tuple(sorted(t for t in assignment[c] if owners[t] == c)) for c in sorted(assignment)
    }
    # Opaque owner-index version from task membership, not leaked local fine geometry.
    state_hash = digest({c: sorted(ts) for c, ts in assignment.items()})
    return dict(
        original=original_scenario,
        owners=owners,
        eligible=eligible,
        state_hash=state_hash,
        prefix_events=list(broker.events),
        prefix_directory_bytes=broker.directory_bytes,
        prep={c: set() for c in eligible},
    )


class LocalFrozen(carrier_service.LocalFrozen):
    def __init__(self, c, frozen, channel, audit):
        self.carrier = c
        self.channel = channel
        self.audit = audit
        src = frozen.scenario
        self.scenario = SimpleNamespace(
            private_tasks_by_carrier={c: dict(src.private_tasks_by_carrier[c])},
            public_offers_by_recipient={c: channel.maps[c]},
            depot_by_carrier={c: src.depot_by_carrier[c]},
            resource_limits_by_carrier={c: src.resource_limits_by_carrier[c]},
            protocol_config=src.protocol_config,
        )
        self.initial = {c: set(frozen.initial[c])}
        self.entry = {c: replace(frozen.entry[c], foreign_public_offers={})}
        self.owners = dict(frozen.owners)
        self._tasks = {}

    def task(self, carrier, token):
        if carrier != self.carrier:
            raise PermissionError("cross-carrier task")
        if token not in self.owners:
            raise PermissionError("unknown task")
        if self.owners[token] != carrier and token not in self.initial[carrier]:
            self.channel.fetch(carrier, [token], "local_quote_or_column_revaluation")
        value = super().task(carrier, token)
        expected = (
            self.scenario.private_tasks_by_carrier[carrier][token]
            if self.owners[token] == carrier
            else self.entry[carrier].own_private_tasks[token]
            if token in self.initial[carrier]
            else self.channel.maps[carrier][token]
        )
        point = getattr(expected, "planning_xy", None)
        if point is None:
            point = expected.coarse_xy
        assert tuple(value.planning_xy) == tuple(point)
        return value


class IntegratedCarrier(carrier_service.Carrier):
    def __init__(self, c, frozen, pool, replay, channel, audit, observations):
        self.channel = channel
        self.audit = audit
        self.observations = observations
        self.relation_calls = Counter()
        self.query = None
        super().__init__(
            c,
            frozen,
            pool,
            replay,
            view_factory=lambda carrier, views: LocalFrozen(carrier, views, channel, audit),
        )

    def handle(self, op, value):
        c = self.carrier
        if op == "activate":
            answer = super().handle(op, value)
            if value["reference"] == "U":
                assert set(answer["tokens"]) == set(self.channel.eligible[c])
                assert self.references["U"].assignment[c] == self.frozen.initial[c]
                self.query = q.Query(self.channel, self.references["U"])
            return answer
        if op == "shortlist":
            tokens = tuple(value["tokens"])
            if not tokens:
                return dict(rows=[])
            owners = {self.frozen.owners[t] for t in tokens}
            assert len(owners) == 1
            owner = next(iter(owners))
            assert set(tokens) == set(self.channel.eligible[owner])
            self.relation_calls[owner] += 1
            batch = self.relation_calls[owner]
            assert batch in (1, 2)
            self.query.batch = batch
            self.channel.phase = f"batch_{batch}"
            if self.channel.arm == "B" and not self.channel.indexes:
                self.channel.initialize_indexes()
            selected, prices = self.query.shortlist(c, owner, tokens, self.references["U"])
            return dict(rows=[dict(token=t, proxy_m=float(prices[t])) for t in selected])
        if op == "insert":
            self.channel.fetch(c, value["tokens"], "original_group_insertion")
        if op == "quote":
            incoming = [
                t
                for t in value["tokens"]
                if self.frozen.owners[t] != c and t not in self.frozen.initial[c]
            ]
            self.channel.fetch(c, incoming, "complete_quote_inputs")
        return super().handle(op, value)


def run(
    scenario, parent, pool, checkpoint, client, original_scenario, broker, arm, audit, replay=None
):
    start = time.perf_counter()
    loaded = loaded_for(original_scenario, parent, broker)
    channel = q.Channel(loaded, "O" if arm == "V-SUM" else "S" if arm == "V-OD" else "B")
    observations = []
    if arm == "V-SUM":
        host = carrier_service.PrivateHost(scenario, parent, pool, checkpoint, replay)
    else:

        def factory(c, frozen, pool, replay=None):
            return IntegratedCarrier(c, frozen, pool, replay, channel, audit, observations)

        host = carrier_service.PrivateHost(
            scenario, parent, pool, checkpoint, replay, carrier_factory=factory
        )
    channel.checkpoint("view_entry")
    preparation = time.perf_counter() - start
    client.handler = host.handle
    client.phase = "suffix"
    coordination = client.call("suffix", host.initial_message(start + 60.0))
    result = host.finish(coordination, start, preparation)
    channel.checkpoint("finished")
    # Collect the query records used for independent verification after timing.
    query_data = {}
    for c, a in host.actors.items():
        if arm != "V-SUM" and a.query is not None:
            query_data[c] = dict(
                shortlists=a.query.shortlists,
                bounds=a.query.bounds,
                pruned=a.query.pruned,
                counts=dict(a.query.counts),
                scores=a.query.score_cache,
            )
    evidence = dict(
        query_data=query_data,
        indexes={c: dict(root=i.root, nodes=i.nodes) for c, i in channel.indexes.items()},
        loaded_metadata={
            k: loaded[k]
            for k in (
                "owners",
                "eligible",
                "state_hash",
                "prefix_events",
                "prefix_directory_bytes",
                "prep",
            )
        },
    )
    return result, host, channel, evidence
