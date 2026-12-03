"""Avoid eagerly materializing unrelated offers while preserving mapping semantics."""

from collections.abc import Mapping
import sys
from farco.initial_disclosure import OfferHandle
from farco.kernels.route_columns import Task

CHANGES = []


class RequestedTasks(Mapping):
    def __init__(self, view):
        self.view = view
        # Match the original own-then-foreign dict order and foreign override.
        self.ordered_keys = tuple(
            dict.fromkeys(tuple(view.own_private_tasks) + tuple(view.foreign_public_offers))
        )
        self.keyset = set(self.ordered_keys)
        self.cache = {}

    def __iter__(self):
        return iter(self.ordered_keys)

    def __len__(self):
        return len(self.ordered_keys)

    def __contains__(self, key):
        return key in self.keyset

    def __getitem__(self, token):
        if token not in self.keyset:
            raise KeyError(token)
        if token not in self.cache:
            if token in self.view.foreign_public_offers:
                value = self.view.foreign_public_offers[token]
                point = value.coarse_xy
                uncertainty = value.uncertainty_radius_m
                region = value.coarse_region
            else:
                value = self.view.own_private_tasks[token]
                point = value.planning_xy
                uncertainty = value.uncertainty_radius_m
                region = value.region
            # Both proxy-point fields use the planning location available to the carrier.
            self.cache[token] = Task(
                task_id=token,
                owner=value.owner,
                planning_xy=point,
                true_xy=point,
                uncertainty_radius_m=float(uncertainty),
                region=int(region),
            )
        return self.cache[token]


def install():
    from farco.kernels import route_bids as native

    original = native._view_proxy_tasks

    def wrapped(view):
        if any(isinstance(v, OfferHandle) for v in view.foreign_public_offers.values()):
            return RequestedTasks(view)
        return original(view)

    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if namespace is None or module is sys.modules[__name__]:
            continue
        for name, value in list(namespace.items()):
            if value is original:
                CHANGES.append((namespace, name, value))
                namespace[name] = wrapped


def uninstall():
    while CHANGES:
        namespace, name, value = CHANGES.pop()
        namespace[name] = value
