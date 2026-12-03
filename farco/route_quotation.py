"""Compute complete carrier quotes with four route initialisations."""

from collections import Counter
from dataclasses import dataclass
import os
import time
import numpy as np
from farco import route_state
from farco import sequence_search as kernel
from farco.kernels.route_columns import Agent, make_route_column
from farco.kernels.route_bids import _view_proxy_tasks, _submitted_bid_from_column
from farco.kernels import multiroute_search as q

SECONDS_PER_START = 0.4205597000000125
START_MODES = ("angular", "angular_shift", "radial_interleave", "balanced_barycenter")


def bids_for(request, routes, tag):
    p, view = request.protocol_config, request.view
    proxy = _view_proxy_tasks(view)
    agent = Agent(f"{view.carrier}_capacity_seed", view.carrier, -1, view.depot_xy)
    bids = []
    for i, order in enumerate(routes):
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
        bids.append(
            _submitted_bid_from_column(
                column,
                carrier=view.carrier,
                depot_xy=view.depot_xy,
                config=p,
                local_route_solver=tag,
                local_route_solver_iterations=0,
            )
        )
    return tuple(bids)


def solve_chain(request, arm, budget):
    started, cpu = time.perf_counter(), time.process_time()
    initial = {}
    routes = q._initial_routes(
        request.view, request.tokens, route_count=request.route_count, start_mode=request.start_mode
    )
    evaluator = q._ChainLocalEvaluator(request.view)
    bids, _ = q._price_routes(
        request.view,
        q._LocalPricingScenario(request.protocol_config),
        routes,
        lane=f"{request.lane}__{request.start_mode}",
        iteration=0,
        route_method=request.config.route_method,
        route_pool=evaluator,
    )
    initial["signature"] = route_state.digest([b.planned_route_tokens for b in bids])
    initial["cost"] = sum(b.quoted_cost_m for b in bids)
    ids = {t: i + 1 for i, t in enumerate(request.tokens)}
    xy = np.asarray(
        [request.view.depot_xy]
        + [request.view.own_private_tasks[t].planning_xy for t in request.tokens]
    )
    d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    indexed = [[ids[t] for t in b.planned_route_tokens] for b in bids]
    final, stats = kernel.search(indexed, d, request.config.capacity, started + budget, arm == "S")
    routes = [[request.tokens[x - 1] for x in r] for r in final]
    bids = bids_for(request, routes, f"R79_{arm}")
    stats.update(cold_route_calls=evaluator.physical, logical_route_calls=evaluator.logical)
    for item in stats["improvements"]:
        item["elapsed_sec"] = item.pop("at_wall_clock") - started
    wall = time.perf_counter() - started
    return dict(
        bids=tuple(bids),
        initial=initial,
        stats=stats,
        mode=request.start_mode,
        pid=os.getpid(),
        wall_sec=wall,
        cpu_sec=time.process_time() - cpu,
        budget_sec=budget,
        cap_overrun_sec=max(0.0, wall - budget) if budget is not None else None,
    )


@dataclass(frozen=True)
class SequenceResult(q.QualityStartModeChainResult):
    sequence_proof: dict


def sequence_chain(request, arm, cap):
    assert arm in ("V", "S") and cap == SECONDS_PER_START and request.config.max_elites == 1
    row = solve_chain(request, arm, cap)
    bids = row.pop("bids")
    operators = Counter(e["operator"] for e in row["stats"]["improvements"])
    bundle = q.QualityMultiRouteBundle(
        bids,
        sum(b.quoted_cost_m for b in bids),
        q._signature([list(b.planned_route_tokens) for b in bids]),
        row["stats"]["logical_route_calls"],
        request.start_mode,
        dict(operators),
        dict(operators),
    )
    return SequenceResult(
        bundle,
        (),
        0,
        0,
        0,
        0,
        row["stats"]["logical_route_calls"],
        row["stats"]["cold_route_calls"],
        row["stats"]["logical_route_calls"] - row["stats"]["cold_route_calls"],
        dict(
            row, arm=arm, policy="R80_uniform_cap_sequence", operator_counts_are_accepted_moves=True
        ),
    )


class SequencePool:
    def __init__(self, pool, arm, rows):
        self.pool, self.arm, self.rows = pool, arm, rows

    def __getattr__(self, name):
        return getattr(self.pool, name)

    def evaluate_quality_chains(self, requests):
        pool = self.pool
        requests = tuple(requests)
        assert (
            pool.executor is not None
            and pool.thread_executor is None
            and not pool.audit.fallback_reason
        )
        assert [r.start_mode for r in requests] == list(START_MODES)
        keys = [
            ("R80_sequence_v1", self.arm, SECONDS_PER_START, pool._request_key(r)) for r in requests
        ]
        hits = [key in pool._chain_cache for key in keys]
        missing = {key: r for key, r in zip(keys, requests) if key not in pool._chain_cache}
        audit = pool.audit
        audit.chain_request_count += len(requests)
        audit.chain_cache_hit_count += sum(hits)
        audit.chain_cache_miss_count += len(missing)
        audit.request_payload_bytes += sum(
            pool._size((r, self.arm, SECONDS_PER_START)) for r in missing.values()
        )
        started = time.perf_counter()
        futures = {
            key: pool.executor.submit(sequence_chain, r, self.arm, SECONDS_PER_START)
            for key, r in missing.items()
        }
        computed = {key: future.result() for key, future in futures.items()}
        pool._chain_cache.update(computed)
        results = tuple(pool._chain_cache[key] for key in keys)
        audit.chain_wall_sec += time.perf_counter() - started
        audit.result_payload_bytes += sum(pool._size(r) for r in computed.values())
        audit.logical_route_request_count += sum(r.logical_route_request_count for r in results)
        audit.physical_route_evaluation_count += sum(
            r.physical_route_evaluation_count for r in computed.values()
        )
        audit.cache_hit_count += sum(r.cache_hit_count for r in computed.values())
        pool.submitted += sum(r.logical_route_request_count for r in results)
        pool.completed += sum(r.physical_route_evaluation_count for r in computed.values())
        assert len(pool.executor._processes) == 4
        for request, result, hit in zip(requests, results, hits):
            self.rows.append(
                dict(
                    mode=request.start_mode,
                    chain_cache_hit=hit,
                    tokens=request.tokens,
                    route_count=request.route_count,
                    returned_bids=result.bundle.bids,
                    returned_cost=result.bundle.planning_cost_m,
                    proof=result.sequence_proof,
                )
            )
        return results


class CompleteRouteOracle(route_state.FullOracle):
    """Quote all tasks assigned to a carrier and retain the best feasible portfolio."""

    policy_arm = "V"

    def __init__(self, scenario, frozen, pool):
        super().__init__(scenario, frozen, pool)

    def quote(self, carrier, trial_assignment, state):
        rows = []
        original = self.pool
        self.pool = SequencePool(original, self.policy_arm, rows)
        try:
            bids = super().quote(carrier, trial_assignment, state)
        finally:
            self.pool = original
        if trial_assignment[carrier]:
            self.evidence[-1].update(
                R80_arm=self.policy_arm, pricing_trace=rows, uniform_cap_sec=SECONDS_PER_START
            )
        return bids
