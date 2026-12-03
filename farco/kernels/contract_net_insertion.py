"""Generate task-transfer proposals from carrier route states."""

from __future__ import annotations

from dataclasses import dataclass
from farco.kernels.adapted_baselines import AdaptedBaselineResult, _assignment_views, _partner_map
from farco.kernels.method_parameters import C2_METHOD_ID
from farco.kernels.coalition_runner import CoalitionScenario
from farco.kernels.contract_net_safe_union_lite import _lite_stateful_config
from farco.kernels.multi_manager_contract_net import _assignment_from_plan, _carriers, _owner_map
from farco.kernels.stateful_marginal_bundle_pool import (
    StatefulProposal,
    _best_insertion,
    _manager_fragments,
    _removal_quote,
    _route_state,
)

SAFE_UNION_LITE_FAST_METHOD_ID = C2_METHOD_ID


@dataclass(frozen=True)
class ContractNetSafeUnionLiteFastConfig:
    method_id: str = SAFE_UNION_LITE_FAST_METHOD_ID
    stateful_rounds: int = 1
    partner_cap: int = 4
    min_bundle_size: int = 2
    max_bundle_size: int = 4
    max_fragments_per_manager_round: int = 4
    max_quoted_proposals_per_round: int = 60
    max_accepted_bundles_per_round: int = 12
    maximum_managers_per_contractor: int = 4
    targeted_incumbent_route_count: int = 2
    max_replacement_assignments: int = 4
    max_proposals_per_replacement: int = 3
    max_changed_carriers_per_replacement: int = 4
    exact_candidate_limit: int = 2
    alns_seeds: tuple[int, int] = (20260716, 20260817)
    second_seed_candidate_limit: int = 1
    diversity_boost: float = 0.25
    target_overlap_bonus: float = 0.05
    enable_no_entry_feedback: bool = True
    feedback_pricing_time_guard_sec: float = 8.0
    feedback_candidate_limit: int = 1
    enable_preview_ranking: bool = False
    preview_candidate_limit: int = 4
    preview_route_method: str = "nn_two_opt"
    second_seed_min_relative_gain: float = 0.0
    route_decomposition_count: int = 0
    pricing_route_method_override: str = ""
    post_award_route_method_override: str = ""
    reuse_contract_net_route_state_for_proposals: bool = False
    complete_bundle_route_bid_limit: int = 120
    minimum_complete_bundle_gain_m: float = 1e-8
    protocol_payload_multiplier_cap: float = 1.5
    planning_fallback_tolerance_m: float = 1e-8
    central_winner_determination: str = "coordinate_free_exact_cover"
    hidden_true_coordinate_usage: str = "final_evaluation_only_after_plan_freeze"

    def __post_init__(self) -> None:
        positive = (
            self.stateful_rounds,
            self.partner_cap,
            self.min_bundle_size,
            self.max_bundle_size,
            self.max_fragments_per_manager_round,
            self.max_quoted_proposals_per_round,
            self.max_accepted_bundles_per_round,
            self.maximum_managers_per_contractor,
            self.targeted_incumbent_route_count,
            self.max_replacement_assignments,
            self.max_proposals_per_replacement,
            self.max_changed_carriers_per_replacement,
            self.exact_candidate_limit,
            self.second_seed_candidate_limit,
            self.feedback_candidate_limit,
            self.preview_candidate_limit,
            self.complete_bundle_route_bid_limit,
        )
        if any(int(value) <= 0 for value in positive):
            raise ValueError("all Lite-Fast budgets must be positive")
        if int(self.exact_candidate_limit) > int(self.max_replacement_assignments):
            raise ValueError("exact candidate limit exceeds the nomination pool")
        if not 1 <= int(self.second_seed_candidate_limit) <= int(self.exact_candidate_limit):
            raise ValueError(
                "second-seed candidate limit must be between one and the exact shortlist"
            )
        if len(self.alns_seeds) != 2 or any(int(seed) < 0 for seed in self.alns_seeds):
            raise ValueError("Lite-Fast requires exactly two non-negative ALNS seeds")
        if not 0.0 <= float(self.diversity_boost) <= 1.0:
            raise ValueError("diversity boost must be in [0, 1]")
        if not 0.0 <= float(self.target_overlap_bonus) <= 0.25:
            raise ValueError("target overlap bonus must be in [0, 0.25]")
        if float(self.feedback_pricing_time_guard_sec) <= 0.0:
            raise ValueError("feedback time guard must be positive")
        if not 0.0 <= float(self.second_seed_min_relative_gain) <= 0.1:
            raise ValueError("second-seed relative gain must be in [0, 0.1]")
        if int(self.route_decomposition_count) < 0:
            raise ValueError("route decomposition count must be nonnegative")
        if self.preview_route_method != "nn_two_opt":
            raise ValueError("Lite-Fast preview is frozen to nn_two_opt")
        allowed_route_overrides = {"", "alns_over_5", "alns_quality_over_5"}
        if self.pricing_route_method_override not in allowed_route_overrides:
            raise ValueError("unsupported pricing route-method override")
        if self.post_award_route_method_override not in allowed_route_overrides:
            raise ValueError("unsupported post-award route-method override")
        if not 1.0 < float(self.protocol_payload_multiplier_cap) <= 2.0:
            raise ValueError("payload multiplier must be in (1, 2]")
        if self.central_winner_determination != "coordinate_free_exact_cover":
            raise ValueError("unsupported central winner determination")


FROZEN_SAFE_UNION_LITE_FAST_CONFIG = ContractNetSafeUnionLiteFastConfig()


def _contract_net_route_state_proposals(
    scenario: CoalitionScenario,
    contract_net: AdaptedBaselineResult,
    config: ContractNetSafeUnionLiteFastConfig,
) -> tuple[
    tuple[StatefulProposal, ...],
    tuple[dict[str, object], ...],
    float,
    int,
]:
    """Quote boundary fragments from already-awarded Contract-Net routes.

    Each executor derives fragments inside its authorized post-award local view.
    Only proposal summaries leave the executor; no planning coordinates are
    exposed to the central exact-cover solver.
    """

    base_plan = contract_net.execution.plan
    incumbent = _assignment_from_plan(scenario, base_plan)
    views = _assignment_views(scenario, incumbent)
    routes, xy = _route_state(views, base_plan)
    owners = _owner_map(scenario)
    stateful_config = _lite_stateful_config(config)
    partners = _partner_map(scenario, cap=int(config.partner_cap))
    quoted: list[StatefulProposal] = []
    for manager in _carriers(scenario):
        fragments = _manager_fragments(
            manager=manager,
            routes=routes,
            owners=owners,
            config=stateful_config,
            scenario=scenario,
            xy=xy,
        )
        for tokens in fragments:
            removal = _removal_quote(
                manager=manager,
                tokens=tokens,
                routes=routes,
                xy=xy,
                scenario=scenario,
            )
            if removal is None:
                continue
            for contractor in partners[manager]:
                if set(tokens) <= set(incumbent[contractor]):
                    continue
                insertion = _best_insertion(
                    contractor=contractor,
                    tokens=tokens,
                    routes=routes,
                    xy=xy,
                    scenario=scenario,
                )
                if insertion is None:
                    continue
                insertion_cost, _, _ = insertion
                quoted.append(
                    StatefulProposal(
                        round_id=1,
                        manager=str(manager),
                        contractor=str(contractor),
                        task_tokens=tuple(tokens),
                        removal_saving_m=float(removal),
                        insertion_cost_m=float(insertion_cost),
                        marginal_gain_m=float(removal - insertion_cost),
                    )
                )
    quoted.sort(
        key=lambda item: (
            -float(item.marginal_gain_m),
            item.manager,
            item.contractor,
            item.task_tokens,
        )
    )
    quoted = quoted[: int(config.max_quoted_proposals_per_round)]
    trial = {carrier: set(tokens) for carrier, tokens in incumbent.items()}
    capacity = {
        carrier: int(scenario.protocol_config.max_tasks_per_route)
        * int(scenario.resource_limits_by_carrier[carrier].max_couriers)
        for carrier in trial
    }
    managers_by_contractor: dict[str, set[str]] = {carrier: set() for carrier in trial}
    accepted: list[StatefulProposal] = []
    decisions: dict[tuple[str, str, tuple[str, ...]], tuple[str, str]] = {}
    for proposal in quoted:
        key = (proposal.manager, proposal.contractor, proposal.task_tokens)
        reason = "nonpositive_planning_marginal_gain"
        if float(proposal.marginal_gain_m) <= 1e-9:
            decisions[key] = ("removed", reason)
            continue
        if not set(proposal.task_tokens) <= set(trial[proposal.manager]):
            decisions[key] = ("removed", "fragment_no_longer_owned_by_manager")
            continue
        if (
            len(trial[proposal.contractor]) + len(proposal.task_tokens)
            > capacity[proposal.contractor]
        ):
            decisions[key] = ("removed", "contractor_capacity")
            continue
        managers = managers_by_contractor[proposal.contractor] | {proposal.manager}
        if len(managers) > int(config.maximum_managers_per_contractor):
            decisions[key] = ("removed", "manager_diversity_cap")
            continue
        trial[proposal.manager].difference_update(proposal.task_tokens)
        trial[proposal.contractor].update(proposal.task_tokens)
        managers_by_contractor[proposal.contractor] = managers
        accepted.append(proposal)
        decisions[key] = ("accepted", "positive_reused_route_state_quote")
        if len(accepted) >= int(config.max_accepted_bundles_per_round):
            break
    protocol = scenario.protocol_config
    quote_payload = sum(
        float(protocol.contract_request_base_payload_units)
        + len(row.task_tokens) * float(protocol.contract_request_payload_per_token_units)
        + float(protocol.contract_bid_base_payload_units)
        + len(row.task_tokens) * float(protocol.contract_bid_payload_per_token_units)
        for row in quoted
    )
    award_payload = sum(
        float(protocol.contract_award_base_payload_units)
        + len(row.task_tokens) * float(protocol.contract_award_payload_per_token_units)
        for row in accepted
    )
    audit = tuple(
        {
            "round_id": 1,
            "manager": row.manager,
            "contractor": row.contractor,
            "task_tokens": list(row.task_tokens),
            "removal_saving_m": float(row.removal_saving_m),
            "insertion_cost_m": float(row.insertion_cost_m),
            "marginal_gain_m": float(row.marginal_gain_m),
            "decision": decisions.get(
                (row.manager, row.contractor, row.task_tokens),
                ("removed", "accepted_budget_reached"),
            )[0],
            "reason": decisions.get(
                (row.manager, row.contractor, row.task_tokens),
                ("removed", "accepted_budget_reached"),
            )[1],
            "planning_source": "authorized_contract_net_route_state",
            "hidden_true_coordinate_used": False,
        }
        for row in quoted
    )
    return tuple(accepted), audit, float(quote_payload + award_payload), 1
