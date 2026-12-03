"""Contract-net settings for state-dependent task proposals."""

from __future__ import annotations

from dataclasses import dataclass, replace
from farco.kernels.stateful_marginal_bundle_pool import (
    DIVERSE_BUNDLE_CONFIG,
    StatefulMarginalBundlePoolConfig,
)

SAFE_UNION_METHOD_ID = "n_carrier_contract_net_safe_union_20260719"


@dataclass(frozen=True)
class ContractNetSafeUnionConfig:
    method_id: str = SAFE_UNION_METHOD_ID
    stateful_rounds: int = 2
    partner_cap: int = 4
    min_bundle_size: int = 2
    max_bundle_size: int = 4
    max_fragments_per_manager_round: int = 8
    max_quoted_proposals_per_round: int = 120
    max_accepted_bundles_per_round: int = 20
    maximum_managers_per_contractor: int = 4
    alternative_assignment_limit: int = 4
    alns_seeds: tuple[int, ...] = (20260716, 20260817, 20260918)
    max_admitted_complete_bundles: int = 3
    complete_bundle_route_bid_limit: int = 120
    minimum_complete_bundle_gain_m: float = 1e-8
    enable_strict_dual_query: bool = True
    dual_query_per_carrier_limit: int = 4
    dual_query_global_limit: int = 40
    dual_query_max_bundle_size: int = 40
    negative_reduced_cost_threshold_m: float = -1e-6
    price_payload_units_per_token: float = 0.5
    protocol_payload_multiplier_cap: float = 1.5
    planning_fallback_tolerance_m: float = 1e-8
    hidden_true_coordinate_usage: str = "final_evaluation_only_after_plan_freeze"
    central_winner_determination: str = "coordinate_free_exact_cover"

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
            self.alternative_assignment_limit,
            self.max_admitted_complete_bundles,
            self.complete_bundle_route_bid_limit,
            self.dual_query_per_carrier_limit,
            self.dual_query_global_limit,
            self.dual_query_max_bundle_size,
        )
        if any(int(value) <= 0 for value in positive):
            raise ValueError("all safe-union budgets must be positive")
        if not self.alns_seeds or any(int(seed) < 0 for seed in self.alns_seeds):
            raise ValueError("at least one non-negative ALNS seed is required")
        if int(self.min_bundle_size) > int(self.max_bundle_size):
            raise ValueError("minimum bundle size exceeds maximum")
        if not 1.0 < float(self.protocol_payload_multiplier_cap) <= 2.0:
            raise ValueError("payload multiplier cap must be in (1, 2]")
        if float(self.negative_reduced_cost_threshold_m) >= 0.0:
            raise ValueError("reduced-cost threshold must be negative")
        if self.central_winner_determination != "coordinate_free_exact_cover":
            raise ValueError("unsupported central winner determination")


FROZEN_SAFE_UNION_CONFIG = ContractNetSafeUnionConfig()


def _stateful_config(config: ContractNetSafeUnionConfig) -> StatefulMarginalBundlePoolConfig:
    return replace(
        DIVERSE_BUNDLE_CONFIG,
        stateful_rounds=int(config.stateful_rounds),
        partner_cap=int(config.partner_cap),
        min_bundle_size=int(config.min_bundle_size),
        max_bundle_size=int(config.max_bundle_size),
        max_fragments_per_manager_round=int(config.max_fragments_per_manager_round),
        max_quoted_proposals_per_round=int(config.max_quoted_proposals_per_round),
        max_accepted_bundles_per_round=int(config.max_accepted_bundles_per_round),
        maximum_managers_per_contractor=int(config.maximum_managers_per_contractor),
        alternative_assignment_limit=int(config.alternative_assignment_limit),
        minimum_diverse_assignment_count=min(4, int(config.alternative_assignment_limit)),
        complete_bundle_route_bid_limit=int(config.complete_bundle_route_bid_limit),
        protocol_payload_multiplier_cap=float(config.protocol_payload_multiplier_cap),
        minimum_complete_bundle_gain_m=float(config.minimum_complete_bundle_gain_m),
        enable_diverse_bundle_pool=True,
        enable_integer_conflict_repair=False,
    )
