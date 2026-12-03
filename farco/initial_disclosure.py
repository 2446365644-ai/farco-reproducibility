"""Release coarse task records to a requesting carrier during preliminary coordination."""

from collections import Counter
from dataclasses import asdict, replace
import json
import sys
from farco.route_state import digest

ACTIVE = None
SPATIAL_FIELDS = frozenset(
    (
        "coarse_xy",
        "coarse_region",
        "uncertainty_radius_m",
        "service_demand",
        "delegation_allowed",
        "reserve_compensation_m",
        "pre_award_detail_level",
    )
)


def encoded(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


class OfferHandle:
    """Expose task identity and message size before a receiver requests its record."""

    __slots__ = ("task_token", "owner", "payload_units", "_recipient")

    def __init__(self, token, owner, payload, recipient):
        self.task_token, self.owner, self.payload_units, self._recipient = (
            token,
            owner,
            payload,
            recipient,
        )

    def __getattr__(self, field):
        if field not in SPATIAL_FIELDS:
            raise AttributeError(field)
        if ACTIVE is None:
            raise PermissionError("owner information service is not active")
        caller = sys._getframe(1)
        purpose = caller.f_code.co_name
        return getattr(ACTIVE.fetch(self._recipient, self.task_token, purpose), field)

    def __reduce__(self):
        raise PermissionError("directory handles cannot be serialized into worker inputs")


class Broker:
    def __init__(self, original, arm):
        assert arm in ("V-SUM", "V-REQ")
        self.arm = arm
        self.carriers = tuple(sorted(original.private_tasks_by_carrier))
        self.owners = {
            t: c for c, tasks in original.private_tasks_by_carrier.items() for t in tasks
        }
        # Trusted simulation harness creates one owner store per carrier.
        # It is never sent to the central process or recipient workers.
        self.owner_stores = {}
        self.cache = {c: {} for c in self.carriers}
        self.events = []
        self.counts = Counter()
        self.byte_counts = Counter()
        self.phase = "prefix"
        self.directory_bytes = 0
        self.initialized = False
        offers = {c: {} for c in self.carriers}
        for owner in self.carriers:
            receiver = next(c for c in self.carriers if c != owner)
            self.owner_stores[owner] = {
                t: original.public_offers_by_recipient[receiver][t]
                for t in sorted(original.private_tasks_by_carrier[owner])
            }
        for c in self.carriers:
            for t, v in original.public_offers_by_recipient[c].items():
                assert v == self.owner_stores[self.owners[t]][t]
                offers[c][t] = OfferHandle(t, v.owner, v.payload_units, c) if arm == "V-REQ" else v
                if arm == "V-REQ":
                    self.directory_bytes += len(
                        encoded(dict(token=t, owner=v.owner, payload_units=v.payload_units))
                    )
        self.scenario = replace(original, public_offers_by_recipient=offers)
        if arm == "V-SUM":
            for c in self.carriers:
                for t in original.public_offers_by_recipient[c]:
                    self.fetch(c, t, "initial_broadcast")
        self.initialized = True
        self.prefix_snapshot = None

    def fetch(self, receiver, token, purpose):
        if receiver not in self.cache or token not in self.owners or self.owners[token] == receiver:
            raise PermissionError("unknown or invalid owner-to-recipient request")
        self.counts["lookups"] += 1
        if token not in self.cache[receiver]:
            owner = self.owners[token]
            value = self.owner_stores[owner][token]
            fields = asdict(value)
            request = dict(
                owner=owner,
                receiver=receiver,
                token=token,
                purpose="planning_coarse_quote",
                version="R111-v1",
            )
            response = dict(
                owner=owner, receiver=receiver, token=token, fields=fields, version="R111-v1"
            )
            fields_bytes = len(encoded(fields))
            wire_bytes = (
                fields_bytes
                if purpose == "initial_broadcast"
                else len(encoded(request)) + len(encoded(response))
            )
            self.cache[receiver][token] = value
            self.counts[self.phase + "_new_pairs"] += 1
            self.byte_counts[self.phase + "_record_bytes"] += fields_bytes
            self.byte_counts[self.phase + "_modeled_exchange_bytes"] += wire_bytes
            self.events.append(
                dict(
                    phase=self.phase,
                    receiver=receiver,
                    owner=owner,
                    token=token,
                    purpose=purpose,
                    fields_sha256=digest(fields),
                    record_bytes=fields_bytes,
                    modeled_exchange_bytes=wire_bytes,
                )
            )
        else:
            self.counts["cache_hits"] += 1
        return self.cache[receiver][token]

    def activate(self):
        global ACTIVE
        assert ACTIVE is None
        ACTIVE = self

    def stop(self):
        global ACTIVE
        assert ACTIVE is self
        ACTIVE = None

    def prefix_done(self):
        self.prefix_snapshot = {c: tuple(sorted(v)) for c, v in self.cache.items()}
        return dict(
            unique_pairs=sum(map(len, self.prefix_snapshot.values())),
            by_recipient={c: len(v) for c, v in self.prefix_snapshot.items()},
        )

    def report(self):
        return dict(
            arm=self.arm,
            counts=dict(self.counts),
            bytes=dict(self.byte_counts),
            directory_metadata_bytes=self.directory_bytes,
            prefix_pairs=None
            if self.prefix_snapshot is None
            else sum(map(len, self.prefix_snapshot.values())),
            prefix_by_recipient=None
            if self.prefix_snapshot is None
            else {c: len(v) for c, v in self.prefix_snapshot.items()},
            cumulative_pairs=sum(map(len, self.cache.values())),
            unique_task_recipient_pairs=sum(map(len, self.cache.values())),
            unique_fine_view_pairs=None,
            owner_hash=digest(self.owners),
            potential_pairs=len(self.owners) * (len(self.carriers) - 1),
            events=self.events,
            original_owner_hash=digest(self.owners),
            region_filter=False,
            fine_information_policy_changed=False,
            actual_network_traffic=False,
            note="prefix cache counts all released fields; suffix deliberately fills all original records",
        )
