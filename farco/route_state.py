"""Carrier-specific route state, insertion scores and full-route pricing."""

from collections import Counter
from dataclasses import asdict, dataclass, replace
import hashlib
from itertools import combinations
import json
import math
import time
from farco.route_seed import repaired_seed, route_cost, seed_digest
from farco.kernels import contract_net_insertion as native
from farco.kernels import stateful_marginal_bundle_pool as stateful
from farco.kernels.adapted_baselines import _assignment_views
from farco.kernels.multi_manager_contract_net import _assignment_from_plan
from farco.kernels.route_decomposition import _selected_bids
from farco.kernels.multiroute_search import (
    quality_joint_multiroute_route_bundles,
    QualityMultiRouteAlnsConfig,
)
from farco.kernels.route_bids import PrivateTask, _view_proxy_tasks, _submitted_bid_from_column
from farco.kernels.route_columns import Agent, make_route_column

TOKENS_PER_RELATION = 8
LOCAL_QUOTE_LIMIT = 200
BATCH_REQUESTS = 3
BATCHES = 2
SUFFIX_SOFT_SEC = 60.0
EPS = 1e-9


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def signatures(plan):
    return tuple(
        sorted(
            (
                str(b.carrier),
                tuple(sorted(map(str, b.covered_tokens))),
                tuple(map(str, b.planned_route_tokens)),
                float(b.quoted_cost_m),
            )
            for b in _selected_bids(plan)
        )
    )


class FrozenViews:
    """Entry-awarded detail stays fixed; hypothetical choices never grant detail."""

    def __init__(self, scenario, entry_plan):
        self.scenario = scenario
        self.initial = _assignment_from_plan(scenario, entry_plan)
        self.entry = _assignment_views(scenario, self.initial)
        self.owners = {
            str(t): str(c) for c, tasks in scenario.private_tasks_by_carrier.items() for t in tasks
        }
        self._tasks = {}

    def task(self, carrier, token):
        key = (str(carrier), str(token))
        if key not in self._tasks:
            if self.owners[token] == carrier:
                task = self.scenario.private_tasks_by_carrier[carrier][token]
            elif token in self.initial[carrier]:
                task = self.entry[carrier].own_private_tasks[token]
            else:
                offer = self.scenario.public_offers_by_recipient[carrier].get(token)
                if offer is None:
                    raise ValueError("missing recipient authorized offer")
                task = PrivateTask(
                    task_token=token,
                    owner=carrier,
                    planning_xy=tuple(map(float, offer.coarse_xy)),
                    uncertainty_radius_m=float(offer.uncertainty_radius_m),
                    region=int(offer.coarse_region),
                    service_demand=float(offer.service_demand),
                )
            self._tasks[key] = replace(task, owner=carrier)
        return self._tasks[key]

    def build(self, assignment):
        return {
            carrier: replace(
                self.entry[carrier],
                own_private_tasks={t: self.task(carrier, t) for t in sorted(assignment[carrier])},
                foreign_public_offers={},
                original_owner_by_token=self.owners,
            )
            for carrier in sorted(assignment)
        }

    def problem_key(self, carrier, tokens):
        return digest(
            [
                carrier,
                list(tokens),
                [(t, asdict(self.task(carrier, t)), self.owners[t]) for t in tokens],
                self.scenario.depot_by_carrier[carrier],
                asdict(self.scenario.protocol_config),
                asdict(self.scenario.resource_limits_by_carrier[carrier]),
                32,
                "alns_over_5",
            ]
        )


@dataclass
class State:
    assignment: dict
    routes: dict
    xy: dict
    carrier_signatures: dict


def make_state(plan, views):
    assignment = _assignment_from_plan(views.scenario, plan)
    routes = {c: [] for c in assignment}
    for bid in _selected_bids(plan):
        routes[str(bid.carrier)].append(list(map(str, bid.planned_route_tokens)))
    for carrier in routes:
        routes[carrier].sort(key=lambda r: (len(r), tuple(r)))
    xy = {
        c: {t: tuple(map(float, views.task(c, t).planning_xy)) for t in assignment[c]}
        for c in assignment
    }
    keys = {
        c: digest([routes[c], views.problem_key(c, tuple(sorted(assignment[c])))])
        for c in assignment
    }
    return State(assignment, routes, xy, keys)


def request_key(row, state):
    return digest(
        [
            row["donor"],
            row["receiver"],
            row["tokens"],
            state.carrier_signatures[row["donor"]],
            state.carrier_signatures[row["receiver"]],
        ]
    )


def edge_proxy(receiver, token, state, scenario):
    offer = scenario.public_offers_by_recipient[receiver].get(token)
    if offer is None:
        return math.inf
    point = tuple(map(float, offer.coarse_xy))
    depot = tuple(map(float, scenario.depot_by_carrier[receiver]))
    cap = int(scenario.protocol_config.max_tasks_per_route)
    best = math.inf
    for route in state.routes[receiver]:
        if len(route) >= cap:
            continue
        points = [depot] + [state.xy[receiver][t] for t in route] + [depot]
        for a, b in zip(points[:-1], points[1:]):
            best = min(best, math.dist(a, point) + math.dist(point, b) - math.dist(a, b))
    if len(state.routes[receiver]) < scenario.resource_limits_by_carrier[receiver].max_couriers:
        best = min(
            best,
            2 * math.dist(depot, point)
            + float(scenario.protocol_config.vehicle_fixed_cost_m)
            + float(scenario.protocol_config.communication_cost_m),
        )
    return best


class Requests:
    def __init__(self, scenario, views):
        self.scenario, self.views = scenario, views
        self.remove_cache, self.quote_cache, self.tried = {}, {}, set()
        self.counts = Counter()

    def removal(self, donor, tokens, state):
        key = (donor, tuple(tokens), state.carrier_signatures[donor])
        if key not in self.remove_cache:
            selected = set(tokens)
            if not selected <= state.assignment[donor]:
                return None
            depot = self.scenario.depot_by_carrier[donor]
            value = 0.0
            for route in state.routes[donor]:
                if not selected.intersection(route):
                    continue
                remaining = [t for t in route if t not in selected]
                value += stateful._route_length(route, depot, state.xy[donor])
                value -= stateful._route_length(remaining, depot, state.xy[donor])
                if not remaining:
                    value += float(self.scenario.protocol_config.vehicle_fixed_cost_m)
                    value += float(self.scenario.protocol_config.communication_cost_m)
            self.remove_cache[key] = value
            self.counts["local_deletion_evaluations"] += 1
        return self.remove_cache[key]

    def gain(self, row, state):
        key = request_key(row, state)
        if key in self.quote_cache:
            self.counts["local_quote_cache_hits"] += 1
            return self.quote_cache[key]
        donor, receiver, tokens = row["donor"], row["receiver"], tuple(row["tokens"])
        if not set(tokens) <= state.assignment[donor] or any(
            self.views.owners[t] != donor for t in tokens
        ):
            return None
        p = self.scenario.protocol_config
        if len(state.assignment[receiver]) + len(tokens) > int(p.max_tasks_per_route) * int(
            self.scenario.resource_limits_by_carrier[receiver].max_couriers
        ):
            return None
        insertion = native._best_insertion(
            contractor=receiver,
            tokens=tokens,
            routes=state.routes,
            xy=state.xy,
            scenario=self.scenario,
        )
        self.counts["local_group_insertion_evaluations"] += 1
        gain = (
            None if insertion is None else self.removal(donor, tokens, state) - float(insertion[0])
        )
        self.quote_cache[key] = gain
        return gain

    def generate(self, state, previous, arm, batch):
        began = time.perf_counter()
        cheap = []
        p = self.scenario.protocol_config
        for receiver in sorted(state.assignment):
            offers = self.scenario.public_offers_by_recipient[receiver]
            for donor in sorted(state.assignment):
                if donor == receiver:
                    continue
                tokens = [
                    t
                    for t in state.assignment[donor]
                    if self.views.owners[t] == donor and t in offers
                ]
                prices = {t: edge_proxy(receiver, t, state, self.scenario) for t in tokens}
                self.counts["single_edge_proxy_evaluations"] += len(tokens)
                shortlist = sorted(
                    (t for t in tokens if math.isfinite(prices[t])), key=lambda t: (prices[t], t)
                )[:TOKENS_PER_RELATION]
                bundles = [(t,) for t in shortlist] + list(combinations(sorted(shortlist), 2))
                for tasks in bundles:
                    tasks = tuple(sorted(tasks))
                    score = self.removal(donor, tasks, state) - sum(prices[t] for t in tasks)
                    score -= len(tasks) * float(p.disclosure_per_foreign_task_m)
                    cheap.append(
                        {
                            "donor": donor,
                            "receiver": receiver,
                            "tokens": list(tasks),
                            "cheap_gain_m": score,
                        }
                    )
        cheap.sort(key=lambda r: (-r["cheap_gain_m"], r["donor"], r["receiver"], r["tokens"]))
        candidates = []
        for row in cheap[:LOCAL_QUOTE_LIMIT]:
            value = self.gain(row, state)
            if value is None or value <= EPS or request_key(row, state) in self.tried:
                continue
            record = dict(row, gain_m=float(value), context_key=request_key(row, state))
            if arm == "D" and batch == 2:
                old_value = self.gain(row, previous)
                delta = None if old_value is None else float(value - old_value)
                level = 0 if old_value is None else (1 if delta > EPS else 2)
                record.update(previous_gain_m=old_value, gain_change_m=delta, priority_level=level)
            candidates.append(record)
        ordinary = lambda r: (-r["gain_m"], r["donor"], r["receiver"], r["tokens"])
        if arm == "D" and batch == 2:
            candidates.sort(
                key=lambda r: (
                    r["priority_level"],
                    -r["gain_change_m"] if r["priority_level"] == 1 else 0.0,
                    *ordinary(r),
                )
            )
        else:
            candidates.sort(key=ordinary)
        selected, relations = [], set()
        for row in candidates:
            relation = (row["donor"], row["receiver"])
            if relation in relations:
                continue
            relations.add(relation)
            selected.append(row)
            if len(selected) == BATCH_REQUESTS:
                break
        return selected, {
            "batch": batch,
            "generated_menu_size": len(cheap),
            "local_quote_shortlist": min(len(cheap), LOCAL_QUOTE_LIMIT),
            "positive_untried_candidates": len(candidates),
            "request_generation_wall_sec": time.perf_counter() - began,
            "all_candidates": candidates,
        }


class FullOracle:
    def __init__(self, scenario, frozen, pool):
        self.scenario, self.frozen, self.pool = scenario, frozen, pool
        self.cold_cache, self.evidence = {}, []
        self.logical, self.jobs = 0, 0

    def quote(self, carrier, trial_assignment, state):
        self.logical += 1
        tokens = tuple(sorted(trial_assignment[carrier]))
        if not tokens:
            return tuple()
        views = self.frozen.build(trial_assignment)
        view, p = views[carrier], self.scenario.protocol_config
        count = math.ceil(len(tokens) / p.max_tasks_per_route)
        if count > self.scenario.resource_limits_by_carrier[carrier].max_couriers:
            raise ValueError("full carrier quote exceeds resources")
        key = self.frozen.problem_key(carrier, tokens)
        legacy_key = seed_digest(
            [
                carrier,
                tokens,
                [
                    (t, view.own_private_tasks[t].planning_xy, view.original_owner_by_token[t])
                    for t in tokens
                ],
                asdict(p),
            ]
        )
        cold_hit = key in self.cold_cache
        if not cold_hit:
            before = self.pool.audit.logical_route_request_count
            options = quality_joint_multiroute_route_bundles(
                view,
                self.scenario,
                tokens,
                route_count=count,
                lane=f"capacity_{legacy_key}",
                config=QualityMultiRouteAlnsConfig(
                    iterations=32,
                    capacity=p.max_tasks_per_route,
                    max_elites=1,
                    route_method="alns_over_5",
                ),
                route_pool=self.pool,
            )
            self.jobs += self.pool.audit.logical_route_request_count - before
            self.cold_cache[key] = tuple(option.bids for option in options)
        seed = repaired_seed(state.routes[carrier], tokens, view, p, count)
        proxy = _view_proxy_tasks(view)
        agent = Agent(f"{carrier}_capacity_seed", carrier, -1, view.depot_xy)
        seed_bids = []
        for i, order in enumerate(seed):
            column = make_route_column(
                agent,
                tuple(sorted(order)),
                proxy,
                None,
                3000000 + i,
                fixed_route_cost_m=p.vehicle_fixed_cost_m,
                risk_weight=p.risk_weight,
                disclosure_per_foreign_task_m=p.disclosure_per_foreign_task_m,
                communication_cost_m=p.communication_cost_m,
                planned_route_override=tuple(order),
                original_owner_by_token=view.original_owner_by_token,
            )
            seed_bids.append(
                _submitted_bid_from_column(
                    column,
                    carrier=carrier,
                    depot_xy=view.depot_xy,
                    config=p,
                    local_route_solver="current_repaired_seed",
                    local_route_solver_iterations=0,
                )
            )
        candidates = [tuple(seed_bids)] + list(self.cold_cache[key])
        bids = min(
            candidates,
            key=lambda bs: (
                sum(b.quoted_cost_m for b in bs),
                tuple(b.planned_route_tokens for b in bs),
            ),
        )
        bids = tuple(
            replace(
                b,
                bid_id="r40_route_"
                + digest([key, b.planned_route_tokens, float(b.quoted_cost_m)])[:28],
            )
            for b in bids
        )
        if Counter(t for b in bids for t in b.covered_tokens) != Counter(tokens):
            raise AssertionError("full quote task cover differs")
        for bid in bids:
            if abs(route_cost(list(bid.planned_route_tokens), view, p) - bid.quoted_cost_m) > 1e-7:
                raise AssertionError("authorized full quote cost mismatch")
        self.evidence.append(
            {
                "carrier": carrier,
                "tokens": tokens,
                "problem_key": key,
                "cold_cache_hit": cold_hit,
                "bids": bids,
                "current_seed_signature": state.carrier_signatures[carrier],
            }
        )
        return bids
