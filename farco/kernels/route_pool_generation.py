"""Select candidate route portfolios and identify conflicts among them."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product
import math
from farco.kernels.multiroute_pricing import (
    C3AdaptiveMultiRoutePricingConfig,
    _Foundation,
    _affected_ids,
    _signature,
)
from farco.kernels.route_decomposition import _selected_bids
from farco.kernels.coalition_runner import CoalitionScenario
from farco.kernels.local_multiroute_alns import PersistentFlatRoutePool
from farco.kernels.multiroute_search import (
    QualityMultiRouteAlnsConfig,
    _partition_distance,
    quality_joint_multiroute_route_bundles,
)
from farco.kernels.route_bids import SubmittedRouteBid

AMRP_Q_METHOD_ID = "n_carrier_amrp_quality_v2_20260725"


@dataclass(frozen=True)
class AmrpQualityConfig(C3AdaptiveMultiRoutePricingConfig):
    method_id: str = AMRP_Q_METHOD_ID
    l1_iterations: int = 24
    l2_iterations: int = 48
    local_elite_limit: int = 3
    bundle_options_per_proposal: int = 2
    diversity_weight: float = 0.08
    conflict_target_limit: int = 2
    conflict_iterations: int = 48

    def __post_init__(self) -> None:
        super().__post_init__()
        if int(self.local_elite_limit) <= 0 or int(self.bundle_options_per_proposal) <= 0:
            raise ValueError("AMRP-Q elite budgets must be positive")
        if int(self.conflict_target_limit) <= 0 or int(self.conflict_iterations) <= 0:
            raise ValueError("AMRP-Q conflict pricing budgets must be positive")
        if float(self.diversity_weight) < 0.0:
            raise ValueError("AMRP-Q diversity weight cannot be negative")


FROZEN_AMRP_Q_CONFIG = AmrpQualityConfig()


@dataclass(frozen=True)
class _QualityBundleOption:
    proposal_index: int
    level: str
    manager: str
    contractor: str
    bids: tuple[SubmittedRouteBid, ...]
    planning_gain_m: float
    affected_route_count: int
    local_task_count: int
    local_alns_job_count: int
    signature: tuple[tuple[str, ...], ...]
    partition_diversity: float
    start_modes: tuple[str, ...]
    operator_use_count: Mapping[str, int]
    operator_improvement_count: Mapping[str, int]


def _sum_counts(rows: Sequence[Mapping[str, int]]) -> dict[str, int]:
    result: dict[str, int] = defaultdict(int)
    for row in rows:
        for key, value in row.items():
            result[str(key)] += int(value)
    return dict(sorted(result.items()))


def _select_option_elites(
    options: Sequence[_QualityBundleOption],
    *,
    limit: int,
    diversity_weight: float,
) -> tuple[_QualityBundleOption, ...]:
    unique: list[_QualityBundleOption] = []
    seen: set[tuple[tuple[str, ...], ...]] = set()
    for option in sorted(options, key=lambda row: (-row.planning_gain_m, row.signature)):
        if option.signature in seen:
            continue
        seen.add(option.signature)
        unique.append(option)
    if not unique:
        return tuple()
    selected = [unique.pop(0)]
    best_cost = max(sum(float(bid.quoted_cost_m) for bid in selected[0].bids), 1.0)
    while unique and len(selected) < int(limit):
        chosen = min(
            unique,
            key=lambda row: (
                (sum(float(bid.quoted_cost_m) for bid in row.bids) - best_cost) / best_cost
                - float(diversity_weight)
                * min(_partition_distance(row.signature, item.signature) for item in selected),
                -row.planning_gain_m,
                row.signature,
            ),
        )
        selected.append(chosen)
        unique.remove(chosen)
    return tuple(selected)


def _quality_multiroute_options(
    scenario: CoalitionScenario,
    foundation: _Foundation,
    proposal: object,
    *,
    proposal_index: int,
    level: str,
    expanded: bool,
    iterations: int,
    route_limit: int,
    task_limit: int,
    config: AmrpQualityConfig,
    route_pool: PersistentFlatRoutePool,
    archive_sink: Callable[[tuple[SubmittedRouteBid, ...], str], None] | None = None,
) -> tuple[_QualityBundleOption, ...]:
    manager, contractor = str(proposal.manager), str(proposal.contractor)
    transferred = set(map(str, proposal.task_tokens))
    views, route_ids, affected_count = _affected_ids(
        scenario,
        foundation.contract_plan,
        foundation.incumbent_assignment,
        proposal,
        expanded=bool(expanded),
    )
    if affected_count > int(route_limit):
        raise ValueError("candidate exceeds affected-route cap")

    by_carrier: dict[str, list[SubmittedRouteBid]] = defaultdict(list)
    for bid in _selected_bids(foundation.contract_plan):
        by_carrier[bid.carrier].append(bid)
    capacity = int(scenario.protocol_config.max_tasks_per_route)
    carrier_tokens: dict[str, set[str]] = {}
    covered_old: set[str] = set()
    local_task_count = 0
    for carrier in (manager, contractor):
        affected = [bid for bid in by_carrier[carrier] if bid.bid_id in set(route_ids[carrier])]
        old_tokens = {str(token) for bid in affected for token in bid.covered_tokens}
        tokens = set(old_tokens)
        if carrier == manager:
            tokens.difference_update(transferred)
        else:
            tokens.update(transferred)
        covered_old.update(old_tokens)
        carrier_tokens[carrier] = tokens
        local_task_count += len(tokens)
    if local_task_count > int(task_limit):
        raise ValueError("candidate exceeds local task cap")

    per_carrier: dict[str, tuple[object, ...]] = {}
    for carrier in (manager, contractor):
        affected = [bid for bid in by_carrier[carrier] if bid.bid_id in set(route_ids[carrier])]
        tokens = carrier_tokens[carrier]
        route_count = int(math.ceil(len(tokens) / float(capacity))) if tokens else 0
        remaining = len(by_carrier[carrier]) - len(affected)
        if remaining + route_count > int(scenario.resource_limits_by_carrier[carrier].max_couriers):
            raise ValueError("candidate exceeds carrier courier capacity")
        if not tokens:
            per_carrier[carrier] = tuple()
            continue
        per_carrier[carrier] = quality_joint_multiroute_route_bundles(
            views[carrier],
            scenario,
            tuple(sorted(tokens)),
            route_count=route_count,
            lane=f"amrpq_{level.lower()}_{proposal_index:02d}_{carrier}",
            config=QualityMultiRouteAlnsConfig(
                iterations=int(iterations),
                capacity=capacity,
                max_elites=int(config.local_elite_limit),
                route_method=str(config.route_method),
                diversity_weight=float(config.diversity_weight),
            ),
            route_pool=route_pool,
            archive_sink=(
                None
                if archive_sink is None
                else lambda bids, stage, carrier=carrier: archive_sink(
                    bids,
                    f"{level}:{proposal_index}:{carrier}:{stage}",
                )
            ),
        )

    removed_cost = float(
        sum(
            bid.quoted_cost_m
            for carrier in (manager, contractor)
            for bid in by_carrier[carrier]
            if bid.bid_id in set(route_ids[carrier])
        )
    )
    choices = [per_carrier[manager] or (None,), per_carrier[contractor] or (None,)]
    options: list[_QualityBundleOption] = []
    for combination_index, combination in enumerate(product(*choices)):
        bids: list[SubmittedRouteBid] = []
        jobs = 0
        modes: list[str] = []
        use_rows: list[Mapping[str, int]] = []
        improvement_rows: list[Mapping[str, int]] = []
        for carrier, bundle in zip((manager, contractor), combination):
            if bundle is None:
                continue
            jobs += int(bundle.local_alns_job_count)
            modes.append(f"{carrier}:{bundle.start_mode}")
            use_rows.append(bundle.operator_use_count)
            improvement_rows.append(bundle.operator_improvement_count)
            for bid_index, bid in enumerate(bundle.bids):
                bids.append(
                    replace(
                        bid,
                        bid_id=(
                            f"amrpq_{level.lower()}_{proposal_index:02d}_"
                            f"{combination_index:02d}_{carrier}_{bid_index:02d}__{bid.bid_id}"
                        ),
                    )
                )
        covered_new = [str(token) for bid in bids for token in bid.covered_tokens]
        if len(covered_new) != len(covered_old) or set(covered_new) != covered_old:
            raise AssertionError("AMRP-Q replacement is not an exact affected-route cover")
        signature = _signature(tuple(bids))
        cost = float(sum(bid.quoted_cost_m for bid in bids))
        options.append(
            _QualityBundleOption(
                proposal_index=int(proposal_index),
                level=str(level),
                manager=manager,
                contractor=contractor,
                bids=tuple(bids),
                planning_gain_m=float(removed_cost - cost),
                affected_route_count=int(affected_count),
                local_task_count=int(local_task_count),
                local_alns_job_count=int(jobs),
                signature=signature,
                partition_diversity=0.0,
                start_modes=tuple(modes),
                operator_use_count=_sum_counts(use_rows),
                operator_improvement_count=_sum_counts(improvement_rows),
            )
        )

    selected = _select_option_elites(
        options,
        limit=int(config.local_elite_limit),
        diversity_weight=float(config.diversity_weight),
    )
    if not selected:
        return tuple()
    enriched: list[_QualityBundleOption] = []
    for index, option in enumerate(selected):
        diversity = (
            0.0
            if index == 0
            else min(
                _partition_distance(option.signature, previous.signature)
                for previous in selected[:index]
            )
        )
        enriched.append(replace(option, partition_diversity=float(diversity)))
    return tuple(enriched)


def _dedupe_candidate_bids(
    options: Sequence[_QualityBundleOption],
) -> tuple[SubmittedRouteBid, ...]:
    best: dict[tuple[str, tuple[str, ...]], SubmittedRouteBid] = {}
    for option in options:
        for bid in option.bids:
            key = (str(bid.carrier), tuple(sorted(map(str, bid.covered_tokens))))
            previous = best.get(key)
            if previous is None or (float(bid.quoted_cost_m), bid.bid_id) < (
                float(previous.quoted_cost_m),
                previous.bid_id,
            ):
                best[key] = bid
    return tuple(
        sorted(
            best.values(),
            key=lambda bid: (
                bid.carrier,
                tuple(sorted(map(str, bid.covered_tokens))),
                bid.quoted_cost_m,
                bid.bid_id,
            ),
        )
    )


def _safe_jaccard(left: Sequence[str], right: Sequence[str]) -> float:
    a, b = set(map(str, left)), set(map(str, right))
    return len(a & b) / max(len(a | b), 1)


def _select_conflict_targets(
    first_plan: object,
    admitted: Sequence[_QualityBundleOption],
    *,
    limit: int,
) -> tuple[_QualityBundleOption, ...]:
    selected_ids = set(map(str, first_plan.selected_bid_ids))
    central = tuple(
        bid
        for bid in first_plan.central_bids
        if bid.route_feasible and bid.continuous_route_feasible
    )
    selected = tuple(bid for bid in central if bid.bid_id in selected_ids)
    counts: dict[str, int] = defaultdict(int)
    for bid in central:
        for token in bid.covered_tokens:
            counts[str(token)] += 1

    best_by_proposal: dict[int, tuple[float, _QualityBundleOption]] = {}
    for option in admitted:
        if option.planning_gain_m <= 1e-8:
            continue
        if any(bid.bid_id in selected_ids for bid in option.bids):
            continue
        tokens = [str(token) for bid in option.bids for token in bid.covered_tokens]
        scarcity = sum(1.0 / max(counts[token], 1) for token in tokens) / max(len(tokens), 1)
        overlap = sum(
            max(
                (_safe_jaccard(bid.covered_tokens, chosen.covered_tokens) for chosen in selected),
                default=0.0,
            )
            for bid in option.bids
        ) / max(len(option.bids), 1)
        candidate_cost = max(sum(float(bid.quoted_cost_m) for bid in option.bids), 1.0)
        gain_ratio = float(option.planning_gain_m) / candidate_cost
        score = (
            gain_ratio + 0.20 * scarcity + 0.10 * overlap + 0.05 * float(option.partition_diversity)
        )
        previous = best_by_proposal.get(int(option.proposal_index))
        if previous is None or (score, option.planning_gain_m, option.signature) > (
            previous[0],
            previous[1].planning_gain_m,
            previous[1].signature,
        ):
            best_by_proposal[int(option.proposal_index)] = (float(score), option)
    ranked = sorted(
        best_by_proposal.values(),
        key=lambda row: (-row[0], -row[1].planning_gain_m, row[1].proposal_index),
    )
    return tuple(row[1] for row in ranked[: int(limit)])
