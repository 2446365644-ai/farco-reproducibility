"""Use route bids and prices to construct a feasible collaborative plan."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from time import perf_counter
from farco.kernels.adapted_baselines import _assignment_views
from farco.kernels.route_pool_generation import (
    AmrpQualityConfig,
    FROZEN_AMRP_Q_CONFIG,
    _QualityBundleOption,
    _dedupe_candidate_bids,
    _quality_multiroute_options,
    _select_conflict_targets,
)
from farco.kernels.multiroute_pricing import (
    _build_protected_foundation,
    _emit,
    _l3_full_carrier_option,
    _proposal_rank,
)
from farco.kernels.route_decomposition import _selected_bids
from farco.kernels.coalition_runner import CoalitionScenario, evaluate_coalition_plan
from farco.kernels.local_multiroute_alns import PersistentFlatRoutePool
from farco.kernels.multiroute_search import (
    QualityMultiRouteAlnsConfig,
    quality_joint_multiroute_route_bundles,
)
from farco.kernels.local_route_archive import CarrierLocalRouteArchive
from farco.kernels.multi_manager_contract_net import _assignment_from_plan
from farco.kernels.route_bidding_protocol import plan_n_carrier_from_bid_sets
from farco.kernels.route_bidding_selection import (
    solve_n_carrier_bid_cover_lp_prices,
    validate_selected_bid_ids,
)
from farco.kernels.route_bids import SubmittedRouteBid

AMRP_Q2_METHOD_ID = "n_carrier_amrp_quality_archive_dual_v3_20260726"
FROZEN_AMRP_Q2_CONFIG = replace(FROZEN_AMRP_Q_CONFIG, method_id=AMRP_Q2_METHOD_ID)


@dataclass(frozen=True)
class AmrpQualityArchiveDualResult:
    method: str
    execution: object
    owner_execution: object
    # Retained for experimental successors which must reuse the Q2 planning
    # incumbent without reading hidden execution coordinates.
    chosen_plan: object | None
    owner_plan: object | None
    runtime_sec: float
    stage_runtime_sec: Mapping[str, float]
    config: Mapping[str, object]
    protected_amrpq_planning_objective: float
    protected_c3rd_planning_objective: float
    final_planning_objective: float
    planning_fallback_used: bool
    archive_audit: Mapping[str, int]
    archive_query_route_count: int
    archive_selected_route_count: int
    archive_negative_reduced_cost_count: int
    fresh_fallback_query_count: int
    joint_repair_component_count: int
    joint_repair_route_count: int
    joint_repair_selected_route_count: int
    submitted_route_job_count: int
    completed_route_job_count: int
    route_pool_fallback_count: int
    pool_backend: str
    pool_workers: int
    total_protocol_payload_units: float
    candidate_audit: tuple[Mapping[str, object], ...]
    bundle_audit: tuple[Mapping[str, object], ...]


def _unique_bids(rows: Sequence[SubmittedRouteBid]) -> tuple[SubmittedRouteBid, ...]:
    best: dict[str, SubmittedRouteBid] = {}
    for bid in rows:
        current = best.get(str(bid.bid_id))
        if current is None or float(bid.quoted_cost_m) < float(current.quoted_cost_m):
            best[str(bid.bid_id)] = bid
    return tuple(sorted(best.values(), key=lambda bid: (bid.bid_id, bid.carrier)))


def _master(
    scenario: CoalitionScenario, foundation: object, bids: Sequence[SubmittedRouteBid], *, lane: str
):
    plan = plan_n_carrier_from_bid_sets(
        views=foundation.owner_views,
        task_owner_by_token=foundation.owners,
        submitted_bids=_unique_bids(tuple(bids)),
        owner_only_bids=foundation.owner_bids,
        config=scenario.protocol_config,
        carrier_resource_limits=scenario.resource_limits_by_carrier,
        time_limit_sec=float(scenario.time_limit_sec),
        local_bid_parallel_backend=str(lane),
        local_bid_parallel_worker_count=1,
    )
    if not validate_selected_bid_ids(
        plan.selected_bid_ids, plan.central_bids, plan.all_task_tokens, plan.carrier_resource_limits
    ):
        raise AssertionError(f"{lane} is not an exact cover")
    return plan


def _bottlenecks(plan: object, prices: object, limit: int = 2) -> tuple[str, ...]:
    counts: dict[str, int] = defaultdict(int)
    for bid in plan.central_bids:
        if bid.route_feasible and bid.continuous_route_feasible:
            for token in bid.covered_tokens:
                counts[str(token)] += 1
    return tuple(
        sorted(
            map(str, plan.all_task_tokens),
            key=lambda token: (
                counts[token],
                -abs(float(prices.task_price_by_token[token])),
                token,
            ),
        )[: int(limit)]
    )


def _joint_repair(
    scenario: CoalitionScenario,
    plan: object,
    *,
    route_pool: PersistentFlatRoutePool,
    config: AmrpQualityConfig,
) -> tuple[tuple[SubmittedRouteBid, ...], int, int]:
    """Repartition 2--4 selected routes on one executor without changing demand."""
    assignment = _assignment_from_plan(scenario, plan)
    views = _assignment_views(scenario, assignment)
    by_id = {str(bid.bid_id): bid for bid in plan.submitted_bids}
    by_carrier: dict[str, list[SubmittedRouteBid]] = defaultdict(list)
    for bid_id in plan.selected_bid_ids:
        bid = by_id[str(bid_id)]
        if str(bid.bid_id).startswith("amrpq"):
            by_carrier[str(bid.carrier)].append(bid)
    replacements: list[SubmittedRouteBid] = []
    components = jobs = 0
    for carrier, rows in sorted(by_carrier.items()):
        if components >= 2 or len(rows) < 2:
            continue
        component = tuple(sorted(rows, key=lambda bid: (-float(bid.quoted_cost_m), bid.bid_id))[:4])
        tokens = tuple(sorted(token for bid in component for token in bid.covered_tokens))
        if len(tokens) > 240 or len(set(tokens)) != len(tokens):
            continue
        bundles = quality_joint_multiroute_route_bundles(
            views[carrier],
            scenario,
            tokens,
            route_count=len(component),
            lane=f"amrpq2_joint_{components:02d}_{carrier}",
            config=QualityMultiRouteAlnsConfig(
                iterations=32,
                capacity=int(scenario.protocol_config.max_tasks_per_route),
                max_elites=2,
                route_method=str(config.route_method),
                diversity_weight=float(config.diversity_weight),
            ),
            route_pool=route_pool,
        )
        jobs += sum(bundle.local_alns_job_count for bundle in bundles)
        for bundle_index, bundle in enumerate(bundles[:2]):
            for bid_index, bid in enumerate(bundle.bids):
                replacements.append(
                    replace(
                        bid,
                        bid_id=f"amrpq2_joint_{components:02d}_{bundle_index:02d}_{bid_index:02d}__{bid.bid_id}",
                    )
                )
        components += 1
    return _unique_bids(replacements), int(components), int(jobs)


def run_amrp_quality_archive_dual_v3(
    scenario: CoalitionScenario,
    *,
    config: AmrpQualityConfig = FROZEN_AMRP_Q2_CONFIG,
    progress_callback: Callable[[Mapping[str, object]], None] | None = None,
    evaluate_hidden_truth: bool = True,
    route_pool: PersistentFlatRoutePool | None = None,
) -> AmrpQualityArchiveDualResult:
    """Run AMRP-Q2, optionally stopping after the coordinate-free plan freeze.

    ``evaluate_hidden_truth=False`` is intentionally for successor methods
    (AMRP-Q3) only.  It returns the frozen planning plans while leaving both
    execution fields as ``None``; the caller remains responsible for one final
    hidden-coordinate evaluation after its own selection is frozen.
    """
    started = perf_counter()
    stages: dict[str, float] = {}
    foundation = _build_protected_foundation(
        scenario,
        config,
        started=started,
        callback=progress_callback,
        route_pool=route_pool,
    )
    stages["protected_c3rd_incumbent"] = perf_counter() - started
    ranked = tuple(sorted(foundation.accepted_proposals, key=_proposal_rank))
    candidate_audit = tuple(
        {
            "proposal_index": i,
            "manager": str(p.manager),
            "contractor": str(p.contractor),
            "task_count": len(p.task_tokens),
            "proxy_gain_m": float(p.marginal_gain_m),
            "hidden_true_coordinate_used": False,
        }
        for i, p in enumerate(ranked)
    )
    admitted: list[_QualityBundleOption] = []
    all_generated: list[_QualityBundleOption] = []
    audit: list[dict[str, object]] = []
    raw_budget = 0
    l1: dict[int, tuple[_QualityBundleOption, ...]] = {}
    l2: dict[int, tuple[_QualityBundleOption, ...]] = {}
    conflict: list[_QualityBundleOption] = []

    def admit(option: _QualityBundleOption, origin: str) -> None:
        nonlocal raw_budget
        if option.planning_gain_m > 1e-8 and raw_budget + len(option.bids) <= int(
            config.candidate_route_bid_limit
        ):
            admitted.append(option)
            raw_budget += len(option.bids)
            audit.append(
                {
                    "proposal_index": option.proposal_index,
                    "level": option.level,
                    "origin": origin,
                    "decision": "admitted",
                    "planning_gain_m": option.planning_gain_m,
                    "route_count": len(option.bids),
                    "hidden_true_coordinate_used": False,
                }
            )

    # Retain valid local routes, including intermediate candidates from local search.
    archive = CarrierLocalRouteArchive(per_carrier_limit=512)

    def archive_sink(bids: tuple[SubmittedRouteBid, ...], origin: str) -> None:
        archive.add_many(bids, origin=origin)

    pool_context = (
        nullcontext(route_pool)
        if route_pool is not None
        else PersistentFlatRoutePool(int(config.pool_workers))
    )
    with pool_context as active_pool:
        stage = perf_counter()
        for index, proposal in enumerate(ranked[: int(config.l1_candidate_limit)]):
            try:
                options = _quality_multiroute_options(
                    scenario,
                    foundation,
                    proposal,
                    proposal_index=index,
                    level="L1",
                    expanded=False,
                    iterations=int(config.l1_iterations),
                    route_limit=int(config.l1_route_limit),
                    task_limit=int(config.l1_task_limit),
                    config=config,
                    route_pool=active_pool,
                    archive_sink=archive_sink,
                )
                l1[index] = options
                all_generated.extend(options)
                for item in options[: int(config.bundle_options_per_proposal)]:
                    admit(item, "L1")
            except (AssertionError, KeyError, ValueError) as error:
                audit.append(
                    {
                        "proposal_index": index,
                        "level": "L1",
                        "decision": "rejected",
                        "reason": f"{type(error).__name__}: {error}",
                        "hidden_true_coordinate_used": False,
                    }
                )
        stages["l1_quality_multiroute_alns"] = perf_counter() - stage
        l1_ranked = sorted(
            ((items[0], i) for i, items in l1.items() if items),
            key=lambda row: (-row[0].planning_gain_m, row[1]),
        )
        l2_indices = [index for _, index in l1_ranked[: int(config.l2_candidate_limit)]]
        stage = perf_counter()
        for index in l2_indices:
            try:
                options = _quality_multiroute_options(
                    scenario,
                    foundation,
                    ranked[index],
                    proposal_index=index,
                    level="L2",
                    expanded=True,
                    iterations=int(config.l2_iterations),
                    route_limit=int(config.l2_route_limit),
                    task_limit=int(config.l2_task_limit),
                    config=config,
                    route_pool=active_pool,
                    archive_sink=archive_sink,
                )
                l2[index] = options
                all_generated.extend(options)
                for item in options[: int(config.bundle_options_per_proposal)]:
                    admit(item, "L2")
            except (AssertionError, KeyError, ValueError) as error:
                audit.append(
                    {
                        "proposal_index": index,
                        "level": "L2",
                        "decision": "rejected",
                        "reason": f"{type(error).__name__}: {error}",
                        "hidden_true_coordinate_used": False,
                    }
                )
        stages["l2_quality_multiroute_alns"] = perf_counter() - stage
        stage = perf_counter()
        for _, index in sorted(
            ((items[0], i) for i, items in l2.items() if items and items[0].planning_gain_m > 1e-8),
            key=lambda row: (-row[0].planning_gain_m, row[1]),
        )[: int(config.l3_candidate_limit)]:
            try:
                legacy = _l3_full_carrier_option(
                    scenario,
                    foundation,
                    ranked[index],
                    proposal_index=index,
                    route_method=str(config.route_method),
                )
                item = _QualityBundleOption(
                    legacy.proposal_index,
                    legacy.level,
                    legacy.manager,
                    legacy.contractor,
                    tuple(replace(b, bid_id=f"amrpq_l3_{b.bid_id}") for b in legacy.bids),
                    legacy.planning_gain_m,
                    legacy.affected_route_count,
                    legacy.local_task_count,
                    legacy.local_alns_job_count,
                    legacy.signature,
                    0.0,
                    ("legacy_full_carrier_partition",),
                    {},
                    {},
                )
                all_generated.append(item)
                admit(item, "L3")
            except (AssertionError, KeyError, ValueError):
                pass
        stages["l3_streaming_full_reprice"] = perf_counter() - stage
        protected_selected = _selected_bids(foundation.protected_plan)
        base_selected = _selected_bids(foundation.contract_plan)
        candidates = _dedupe_candidate_bids(admitted)
        base_input = (
            tuple(foundation.owner_bids)
            + tuple(base_selected)
            + tuple(protected_selected)
            + tuple(candidates)
        )
        stage = perf_counter()
        first = _master(
            scenario, foundation, base_input, lane="amrpq2_coordinate_free_first_master"
        )
        stages["first_coordinate_free_master"] = perf_counter() - stage
        # Original AMRP-Q's bounded conflict round is the protected planning incumbent.
        targets = _select_conflict_targets(first, admitted, limit=int(config.conflict_target_limit))
        existing = {item.signature for item in admitted}
        stage = perf_counter()
        for target_rank, target in enumerate(targets):
            try:
                generated = _quality_multiroute_options(
                    scenario,
                    foundation,
                    ranked[target.proposal_index],
                    proposal_index=target.proposal_index,
                    level=f"IQ{target_rank}",
                    expanded=True,
                    iterations=int(config.conflict_iterations),
                    route_limit=int(config.l2_route_limit),
                    task_limit=int(config.l2_task_limit),
                    config=config,
                    route_pool=active_pool,
                    archive_sink=archive_sink,
                )
                all_generated.extend(generated)
                for item in generated[: int(config.bundle_options_per_proposal)]:
                    if (
                        item.planning_gain_m > 1e-8
                        and item.signature not in existing
                        and sum(len(x.bids) for x in conflict) + len(item.bids)
                        <= int(config.conflict_query_route_limit)
                    ):
                        conflict.append(item)
                        existing.add(item.signature)
            except (AssertionError, KeyError, ValueError):
                pass
        stages["protected_amrpq_conflict_reprice"] = perf_counter() - stage
        conflict_bids = _dedupe_candidate_bids(conflict)
        protected_amrpq = _master(
            scenario,
            foundation,
            base_input + tuple(conflict_bids),
            lane="amrpq2_coordinate_free_protected_amrpq_master",
        )
        # Archive every valid planning route generated above, including non-admitted elites.
        for item in all_generated:
            archive.add_many(item.bids, origin=item.level)
        # Local pricing can reuse deterministic bid IDs for the same coverage
        # request.  A central archive column needs an independent identity so
        # it is never silently coalesced with an incumbent column by ID.
        upload_archive = CarrierLocalRouteArchive(per_carrier_limit=512)
        for archive_index, bid in enumerate(archive.bids()):
            upload_archive.add(
                replace(bid, bid_id=f"amrpq2_archive_{archive_index:05d}__{bid.bid_id}"),
                origin="archived_intermediate_or_elite",
            )
        archive_bids = upload_archive.bids()
        archive_master = _master(
            scenario,
            foundation,
            tuple(protected_amrpq.submitted_bids) + archive_bids,
            lane="amrpq2_coordinate_free_archive_lp_master",
        )
        prices = solve_n_carrier_bid_cover_lp_prices(
            archive_master.central_bids,
            all_task_tokens=archive_master.all_task_tokens,
            carrier_resource_limits=archive_master.carrier_resource_limits,
        )
        by_id = {str(b.bid_id): b for b in archive_master.central_bids}
        bottlenecks = _bottlenecks(archive_master, prices)
        query = upload_archive.select_by_lp_prices(
            by_id, prices, bottleneck_tokens=bottlenecks, global_limit=8, per_target_limit=4
        )
        archive_query_bids = tuple(item.bid for item in query)
        stage = perf_counter()
        after_archive = _master(
            scenario,
            foundation,
            tuple(protected_amrpq.submitted_bids) + archive_query_bids,
            lane="amrpq2_coordinate_free_archive_query_master",
        )
        stages["archive_dual_query_master"] = perf_counter() - stage
        # Fresh pricing is deliberately a fallback: one target at most, and only when archived columns did not improve.
        fresh: list[_QualityBundleOption] = []
        if (
            not archive_query_bids
            or float(after_archive.selection.objective_value)
            >= float(protected_amrpq.selection.objective_value) - 1e-8
        ):
            for rank, target in enumerate(targets[:1]):
                try:
                    generated = _quality_multiroute_options(
                        scenario,
                        foundation,
                        ranked[target.proposal_index],
                        proposal_index=target.proposal_index,
                        level=f"Q2F{rank}",
                        expanded=True,
                        iterations=int(config.conflict_iterations),
                        route_limit=int(config.l2_route_limit),
                        task_limit=int(config.l2_task_limit),
                        config=config,
                        route_pool=active_pool,
                        archive_sink=archive_sink,
                    )
                    fresh.extend(generated[:1])
                except (AssertionError, KeyError, ValueError):
                    pass
        fresh_bids = _dedupe_candidate_bids(fresh)
        after_fresh = _master(
            scenario,
            foundation,
            tuple(after_archive.submitted_bids) + tuple(fresh_bids),
            lane="amrpq2_coordinate_free_fresh_fallback_master",
        )
        joint_bids, components, _ = _joint_repair(
            scenario, after_fresh, route_pool=active_pool, config=config
        )
        pool_backend = str(active_pool.backend)
        # Q2E supplies an equivalent coarse-chain pool with its own explicit
        # backend label.  Both labels represent an active bounded process pool;
        # only a documented serial fallback must be recorded as one worker.
        pool_workers = (
            int(active_pool.workers)
            if pool_backend in {"persistent_process_pool", "persistent_quality_chain_pool"}
            else 1
        )
        submitted = active_pool.submitted
        completed = active_pool.completed
        fallback_count = active_pool.fallback_count
    stage = perf_counter()
    final = _master(
        scenario,
        foundation,
        tuple(after_fresh.submitted_bids) + tuple(joint_bids),
        lane="amrpq2_coordinate_free_joint_final_master",
    )
    stages["joint_post_award_final_master"] = perf_counter() - stage
    use_protected = float(final.selection.objective_value) > float(
        protected_amrpq.selection.objective_value
    ) + float(config.planning_fallback_tolerance_m)
    chosen = protected_amrpq if use_protected else final
    _emit(
        progress_callback,
        "plan_frozen",
        started,
        planning_fallback_used=use_protected,
        final_objective=float(chosen.selection.objective_value),
    )
    owner_execution = None
    execution = None
    if evaluate_hidden_truth:
        stage = perf_counter()
        owner_execution = evaluate_coalition_plan(
            scenario, foundation.carriers, foundation.owner_plan
        )
        execution = evaluate_coalition_plan(scenario, foundation.carriers, chosen)
        stages["hidden_true_final_evaluation"] = perf_counter() - stage
        if not owner_execution.record.route_valid or not execution.record.route_valid:
            raise AssertionError("AMRP-Q2 returned invalid route")
    else:
        stages["hidden_true_final_evaluation"] = 0.0
    selected = set(map(str, chosen.selected_bid_ids))
    archive_ids = {item.bid.bid_id for item in query}
    joint_ids = {b.bid_id for b in joint_bids}
    payload = float(
        foundation.contract_payload
        + foundation.proposal_payload
        + sum(b.communication_payload_units for b in archive_query_bids + fresh_bids + joint_bids)
    )
    return AmrpQualityArchiveDualResult(
        method=str(config.method_id),
        execution=execution,
        owner_execution=owner_execution,
        chosen_plan=chosen,
        owner_plan=foundation.owner_plan,
        runtime_sec=float(perf_counter() - started),
        stage_runtime_sec=dict(stages),
        config=asdict(config),
        protected_amrpq_planning_objective=float(protected_amrpq.selection.objective_value),
        protected_c3rd_planning_objective=float(
            foundation.protected_plan.selection.objective_value
        ),
        final_planning_objective=float(chosen.selection.objective_value),
        planning_fallback_used=bool(use_protected),
        archive_audit=archive.audit(),
        archive_query_route_count=len(archive_query_bids),
        archive_selected_route_count=len(selected & archive_ids),
        archive_negative_reduced_cost_count=sum(
            (item.reduced_cost or 0.0) < -1e-8 for item in query
        ),
        fresh_fallback_query_count=len(fresh_bids),
        joint_repair_component_count=int(components),
        joint_repair_route_count=len(joint_bids),
        joint_repair_selected_route_count=len(selected & joint_ids),
        submitted_route_job_count=int(submitted),
        completed_route_job_count=int(completed),
        route_pool_fallback_count=int(fallback_count),
        pool_backend=str(pool_backend),
        pool_workers=int(pool_workers),
        total_protocol_payload_units=payload,
        candidate_audit=candidate_audit,
        bundle_audit=tuple(audit),
    )
