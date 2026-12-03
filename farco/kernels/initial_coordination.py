"""Construct the feasible plan used before bilateral re-quotation."""

from __future__ import annotations

from time import perf_counter
from farco.kernels.preliminary_coordination import (
    FROZEN_AMRP_Q2_CONFIG,
    run_amrp_quality_archive_dual_v3,
)
from farco.kernels.initial_route_pool import (
    ScaleUnifiedRoutePool,
    _config_for_variant,
    _package_upgrade,
)
from farco.kernels.coalition_runner import CoalitionScenario


def _current_c_context(scenario: CoalitionScenario):
    """Recreate the frozen Scale-C line with its single shared route pool."""

    stages: dict[str, float] = {}
    scaled_config, scale_level = _config_for_variant(scenario, "scale_c")
    pool = ScaleUnifiedRoutePool(4)
    pool.__enter__()
    try:
        stage = perf_counter()
        base = run_amrp_quality_archive_dual_v3(
            scenario, config=FROZEN_AMRP_Q2_CONFIG, evaluate_hidden_truth=False, route_pool=pool
        )
        stages["frozen_q2_protected_incumbent"] = perf_counter() - stage
        stage = perf_counter()
        scaled = run_amrp_quality_archive_dual_v3(
            scenario, config=scaled_config, evaluate_hidden_truth=False, route_pool=pool
        )
        stages["scale_c_adaptive_route_pool"] = perf_counter() - stage
        stage = perf_counter()
        package_plan, _, package_audit = _package_upgrade(
            scenario,
            scaled.chosen_plan,
            route_pool=pool,
            variant="scale_c",
            candidate_audit=scaled.candidate_audit,
        )
        stages["scale_c_complete_bundle_integer_conflict"] = perf_counter() - stage
        choices = [
            ("frozen_q2", base.chosen_plan),
            ("scale_route_pool", scaled.chosen_plan),
            ("current_c", package_plan),
        ]
        source, c_plan = min(
            choices, key=lambda item: (float(item[1].selection.objective_value), str(item[0]))
        )
        if (
            float(c_plan.selection.objective_value)
            > float(base.chosen_plan.selection.objective_value) + 1e-8
        ):
            raise AssertionError("current C violated frozen-Q2 planning protection")
        return pool, stages, base, scaled, c_plan, source, scale_level, package_audit
    except BaseException:
        pool.__exit__(None, None, None)
        raise
