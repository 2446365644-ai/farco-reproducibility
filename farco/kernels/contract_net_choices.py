"""Identifiers for the contract-net pricing configurations."""

from __future__ import annotations

from dataclasses import replace
from farco.kernels.contract_net_insertion import FROZEN_SAFE_UNION_LITE_FAST_CONFIG
from farco.kernels.method_parameters import C3_METHOD_ID

SAFE_UNION_LITE_FAST_RUNTIME_REUSE_METHOD_ID = C3_METHOD_ID
RUNTIME_REUSE_ABLATION_CONFIG = replace(
    FROZEN_SAFE_UNION_LITE_FAST_CONFIG,
    method_id=SAFE_UNION_LITE_FAST_RUNTIME_REUSE_METHOD_ID,
    max_quoted_proposals_per_round=30,
    max_accepted_bundles_per_round=8,
    enable_no_entry_feedback=False,
    second_seed_min_relative_gain=0.005,
    reuse_contract_net_route_state_for_proposals=True,
)
