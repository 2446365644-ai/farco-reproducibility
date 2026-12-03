"""Repair a carrier's visit sequences after a change of assignment."""

from collections import Counter
import hashlib
import json
import math


def route_cost(route, view, config):
    xy = view.own_private_tasks
    depot = view.depot_xy
    points = [depot] + [xy[t].planning_xy for t in route] + [depot]
    distance = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    fee = (
        sum(view.original_owner_by_token[t] != view.carrier for t in route)
        * config.disclosure_per_foreign_task_m
    )
    return (
        distance
        + fee
        + (config.vehicle_fixed_cost_m + config.communication_cost_m if route else 0.0)
    )


def seed_routes(old_routes, tokens, view, config, cap):
    required = set(tokens)
    routes = [[t for t in r if t in required] for r in old_routes]
    routes = [r for r in routes if r]
    present = {t for r in routes for t in r}
    for t in sorted(required - present):
        candidates = []
        for i, r in enumerate(routes):
            if len(r) >= config.max_tasks_per_route:
                continue
            for j in range(len(r) + 1):
                trial = r[:j] + [t] + r[j:]
                candidates.append(
                    (route_cost(trial, view, config) - route_cost(r, view, config), i, j)
                )
        if len(routes) < cap:
            candidates.append((route_cost([t], view, config), len(routes), 0))
        if not candidates:
            return None
        _, i, j = min(candidates)
        if i == len(routes):
            routes.append([t])
        else:
            routes[i].insert(j, t)
    return routes


def repaired_seed(old_routes, tokens, view, protocol, count):
    required = set(tokens)
    routes = [[t for t in r if t in required] for r in old_routes]
    routes = [r for r in routes if r]
    while len(routes) > count:
        remove = min(range(len(routes)), key=lambda i: (len(routes[i]), tuple(routes[i])))
        routes.pop(remove)
    routes = seed_routes(routes, tokens, view, protocol, count)
    assert routes is not None and len(routes) <= count
    assert Counter(t for r in routes for t in r) == Counter(tokens)
    return routes


def seed_digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:24]
