"""Configure the bounded contract-net proposal pool."""

from __future__ import annotations

from dataclasses import dataclass, replace
from farco.kernels.contract_net_safe_union import FROZEN_SAFE_UNION_CONFIG, _stateful_config
from farco.kernels.stateful_marginal_bundle_pool import StatefulMarginalBundlePoolConfig

SAFE_UNION_LITE_METHOD_ID = "n_carrier_contract_net_safe_union_lite_20260719"


@dataclass(frozen=True)
class ContractNetSafeUnionLiteConfig:
    method_id: str = SAFE_UNION_LITE_METHOD_ID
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
    alns_seeds: tuple[int, ...] = (20260716, 20260817, 20260918)
    adaptive_near_gain_ratio: float = 0.002
    minimum_extra_seed_improvement_m: float = 1e-8
    max_admitted_complete_bundles: int = 3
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
            self.max_admitted_complete_bundles,
            self.complete_bundle_route_bid_limit,
        )
        if any(int(value) <= 0 for value in positive):
            raise ValueError("all Safe-Union Lite budgets must be positive")
        if not 2 <= int(self.max_changed_carriers_per_replacement) <= 4:
            raise ValueError("replacement assignments must involve at most 2--4 carriers")
        if not self.alns_seeds or len(self.alns_seeds) > 3:
            raise ValueError("Safe-Union Lite requires one to three ALNS seeds")
        if any(int(seed) < 0 for seed in self.alns_seeds):
            raise ValueError("ALNS seeds must be non-negative")
        if not 0.0 <= float(self.adaptive_near_gain_ratio) <= 0.02:
            raise ValueError("adaptive near-gain ratio must be in [0, 0.02]")
        if not 1.0 < float(self.protocol_payload_multiplier_cap) <= 2.0:
            raise ValueError("payload multiplier cap must be in (1, 2]")
        if self.central_winner_determination != "coordinate_free_exact_cover":
            raise ValueError("unsupported central winner determination")


def _lite_stateful_config(
    config: ContractNetSafeUnionLiteConfig,
) -> StatefulMarginalBundlePoolConfig:
    # Reuse the audited planning-only state update, but freeze a single smaller
    # round.  The diverse replay pool and old conflict query stay disabled.
    base = _stateful_config(
        replace(
            # Only overlapping fields are read by _stateful_config.
            FROZEN_SAFE_UNION_CONFIG,
            stateful_rounds=int(config.stateful_rounds),
            partner_cap=int(config.partner_cap),
            min_bundle_size=int(config.min_bundle_size),
            max_bundle_size=int(config.max_bundle_size),
            max_fragments_per_manager_round=int(config.max_fragments_per_manager_round),
            max_quoted_proposals_per_round=int(config.max_quoted_proposals_per_round),
            max_accepted_bundles_per_round=int(config.max_accepted_bundles_per_round),
            maximum_managers_per_contractor=int(config.maximum_managers_per_contractor),
            alternative_assignment_limit=4,
            complete_bundle_route_bid_limit=int(config.complete_bundle_route_bid_limit),
            minimum_complete_bundle_gain_m=float(config.minimum_complete_bundle_gain_m),
            protocol_payload_multiplier_cap=float(config.protocol_payload_multiplier_cap),
        )
    )
    return replace(
        base,
        stateful_rounds=int(config.stateful_rounds),
        max_fragments_per_manager_round=int(config.max_fragments_per_manager_round),
        max_quoted_proposals_per_round=int(config.max_quoted_proposals_per_round),
        max_accepted_bundles_per_round=int(config.max_accepted_bundles_per_round),
        enable_diverse_bundle_pool=False,
        enable_integer_conflict_repair=False,
    )
