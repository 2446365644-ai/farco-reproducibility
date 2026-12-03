"""Construct the planning view available to each executing carrier."""

from dataclasses import replace
import hashlib
import json
import sys
from types import SimpleNamespace
from farco import cond as hint
from farco import route_state, scenario
from farco.files import read_json

ACTIVE = None
CHANGES = []


def digest(v):
    return hashlib.sha256(
        json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def replace_aliases(old, new):
    for module in list(sys.modules.values()):
        ns = getattr(module, "__dict__", None)
        if ns is None or module is sys.modules[__name__]:
            continue
        for key, value in list(ns.items()):
            if value is old:
                CHANGES.append((ns, key, value))
                ns[key] = new


class ReleaseAdapter:
    def __init__(self, context, releases, decoder="Cond"):
        self.context = context
        self.releases = releases
        self.decoder = hint.SourceHintDecoder()
        self.mode = decoder
        self.events = []
        self.cache = {}
        self.views = 0
        assert set(releases) == set(context["owners"])

    def authorized(self, carrier, token):
        owner = self.context["owners"][token]
        if carrier == owner:
            return tuple(self.context["planning_xy"][token])
        key = (carrier, token)
        if key not in self.cache:
            row = {
                **self.releases[token],
                "receiver_id": carrier,
                "detailed_offer_authorized": True,
            }
            r, j = hint.validate_authorized(row)
            if self.mode == "Cond":
                d = self.decoder.decode(row)
                point = (d["planning_x"], d["planning_y"])
            elif self.mode == "Top1":
                point = tuple(r[i] + hint.OFFSETS[j][i] for i in range(2))
            else:
                raise ValueError("Unsupported recovery mode")
            self.cache[key] = point
            self.events.append(
                {
                    "receiver": carrier,
                    "owner": owner,
                    "token": token,
                    "purpose": "inherited_awarded_view",
                    "message_sha256": digest(row),
                    "detail_json_bytes": len(
                        __import__("json")
                        .dumps(row, sort_keys=True, separators=(",", ":"))
                        .encode()
                    ),
                    "release_sha256": digest(self.releases[token]),
                }
            )
        return self.cache[key]

    def views_from(self, views):
        self.views += 1
        return {
            c: replace(
                v,
                own_private_tasks={
                    t: replace(x, planning_xy=self.authorized(c, t))
                    for t, x in v.own_private_tasks.items()
                },
            )
            for c, v in views.items()
        }

    def report(self):
        return {
            "decoder": self.mode,
            "unique_detail_pairs": len(self.events),
            "events": self.events,
            "detail_json_bytes": sum(e["detail_json_bytes"] for e in self.events),
            "view_constructions": self.views,
            "recorded_by_adapter": True,
            "formal_security": False,
        }


def install(adapter):
    global ACTIVE
    assert ACTIVE is None
    ACTIVE = adapter
    from farco.kernels import adapted_baselines as adapted
    from farco.kernels import route_bidding_protocol as bidding

    for old in dict.fromkeys([adapted._assignment_views, route_state._assignment_views]):

        def wrapped(scenario, assignment, original=old):
            return ACTIVE.views_from(original(scenario, assignment))

        replace_aliases(old, wrapped)
    old = bidding.build_n_carrier_agent_views

    def build(*args, **kwargs):
        return ACTIVE.views_from(old(*args, **kwargs))

    replace_aliases(old, build)


def uninstall():
    global ACTIVE
    while CHANGES:
        ns, key, value = CHANGES.pop()
        ns[key] = value
    ACTIVE = None


def load_case(case_id, work, decoder="Cond"):
    context = read_json(work / "inputs" / "contexts" / (case_id + ".json"))
    reports = read_json(work / "inputs" / "releases" / (case_id + ".json"))
    adapter = ReleaseAdapter(context, reports, decoder)

    def make(instance):
        model = scenario.make_scenario(instance, work / "inputs" / "metadata", decoder)
        scenario.assert_hidden_guard(model)
        return model

    return SimpleNamespace(context=context, make_scenario=make), adapter
