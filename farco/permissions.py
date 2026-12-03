"""Audit task-level access in carrier views and worker requests."""

from collections import Counter
import sys
from farco import route_state
from farco.kernels.initial_route_pool import ScaleUnifiedRoutePool


class ViewAudit:
    def __init__(self, original, adapter):
        self.adapter = adapter
        self.original = original
        self.owners = {t: c for c, ts in original.private_tasks_by_carrier.items() for t in ts}
        self.fine = {c: set() for c in original.private_tasks_by_carrier}
        self.grants = {c: set() for c in self.fine}
        self.calls = Counter()
        self.changes = []
        self.classes = []
        self.phase = "prefix"
        self.events = []
        self.worker_signatures = []

    def inspect(self, view, purpose, grant=False):
        # Check each external task against the recorded grant and decoded report.
        self.calls[purpose] += 1
        c = view.carrier
        assert c in self.fine
        foreign = []
        for t, task in view.own_private_tasks.items():
            owner = self.owners[t]
            if owner == c:
                assert tuple(task.planning_xy) == tuple(self.adapter.context["planning_xy"][t])
                continue
            assert t in self.original.public_offers_by_recipient[c]
            coarse = tuple(self.original.public_offers_by_recipient[c][t].coarse_xy)
            expected = self.adapter.cache.get((c, t))
            xy = tuple(task.planning_xy)
            assert xy == coarse or (expected is not None and xy == expected)
            if grant:
                self.grants[c].add(t)
            if expected is not None and xy == expected:
                assert grant or t in self.grants[c]
                if t not in self.fine[c]:
                    self.fine[c].add(t)
                    self.events.append(
                        dict(phase=self.phase, carrier=c, token=t, owner=owner, purpose=purpose)
                    )
            foreign.append(t)
        return foreign

    def alias(self, old, new):
        for mod in list(sys.modules.values()):
            ns = getattr(mod, "__dict__", None)
            if ns is None or mod is sys.modules[__name__]:
                continue
            for name, v in list(ns.items()):
                if v is old:
                    self.changes.append((ns, name, v))
                    ns[name] = new

    def install(self):
        from farco.kernels import adapted_baselines as adapted
        from farco.kernels import route_bidding_protocol as bidding

        functions = []
        for fn in (adapted._assignment_views, route_state._assignment_views):
            if fn not in functions:
                functions.append(fn)
        for fn in functions:

            def wrapped(scenario, assignment, fn=fn):
                views = fn(scenario, assignment)
                for v in views.values():
                    self.inspect(v, "inherited_assignment_view", True)
                return views

            self.alias(fn, wrapped)
        fn = bidding.build_n_carrier_agent_views

        def builder(*args, **kwargs):
            views = fn(*args, **kwargs)
            for v in views.values():
                self.inspect(v, "original_agent_view", True)
            return views

        self.alias(fn, builder)
        from farco.kernels.quote_workers import EngineeringQualityChainPool
        from farco.route_quotation import SequencePool

        for cls, name in (
            (EngineeringQualityChainPool, "evaluate_quality_chains"),
            (ScaleUnifiedRoutePool, "evaluate"),
            (SequencePool, "evaluate_quality_chains"),
        ):
            original = getattr(cls, name)

            def worker(pool, requests, original=original):
                requests = tuple(requests)
                for r in requests:
                    self.inspect(r.view, "worker_request_view")
                return original(pool, requests)

            self.classes.append((cls, name, original))
            setattr(cls, name, worker)

    def restore(self):
        for cls, name, v in reversed(self.classes):
            setattr(cls, name, v)
        for ns, name, v in reversed(self.changes):
            ns[name] = v

    def report(self):
        return dict(
            fine_view_pairs={c: sorted(ts) for c, ts in self.fine.items()},
            unique_fine_view_pairs=sum(map(len, self.fine.values())),
            inherited_grant_pairs={c: sorted(ts) for c, ts in self.grants.items()},
            events=self.events,
            calls=dict(self.calls),
            scope="parent-process constructed views and submitted worker inputs; unchanged inherited assignment rules",
            fine_network_bytes_measured=False,
            security_against_malicious_actors=False,
        )
