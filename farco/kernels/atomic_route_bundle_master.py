"""Select indivisible route packages subject to task and vehicle constraints."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Mapping, Sequence
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_array
from farco.kernels.route_bidding_protocol import CarrierResourceLimit, NCarrierCentralRouteBid
from farco.kernels.route_bids import SubmittedRouteBid


@dataclass(frozen=True)
class CentralBundleBid:
    """The strictly coordinate-free representation visible to the coordinator."""

    bundle_id: str
    covered_tokens: tuple[str, ...]
    quoted_cost_m: float
    courier_units_by_carrier: Mapping[str, int]
    communication_payload_units: float
    route_feasible: bool = True
    continuous_route_feasible: bool = True


@dataclass(frozen=True)
class AtomicRouteBundle:
    """A local package plus its separately transmissible central summary."""

    central: CentralBundleBid
    component_bids: tuple[SubmittedRouteBid, ...]


@dataclass(frozen=True)
class AtomicBundleSelectionResult:
    selected_route_bid_ids: tuple[str, ...]
    selected_bundle_ids: tuple[str, ...]
    objective_value: float
    solver_status: str
    optimal: bool
    timeout: bool
    failure_reason: str | None
    milp_solve_runtime_sec: float
    central_column_count: int
    selection_mode: str
    checkpoint_status: str


def build_atomic_route_bundle(
    bundle_id: str, component_bids: Sequence[SubmittedRouteBid]
) -> AtomicRouteBundle:
    """Create and validate one indivisible package from locally feasible routes."""
    components = tuple(component_bids)
    if not components:
        raise ValueError("atomic package needs at least one route")
    tokens = tuple(token for bid in components for token in bid.covered_tokens)
    if len(tokens) != len(set(tokens)):
        raise ValueError("atomic package components overlap on task tokens")
    if any(not bid.route_feasible or not bid.continuous_route_feasible for bid in components):
        raise ValueError("atomic package contains infeasible or discontinuous route")
    resources: dict[str, int] = {}
    for bid in components:
        resources[str(bid.carrier)] = resources.get(str(bid.carrier), 0) + 1
    central = CentralBundleBid(
        bundle_id=str(bundle_id),
        covered_tokens=tuple(sorted(tokens)),
        quoted_cost_m=float(sum(float(bid.quoted_cost_m) for bid in components)),
        courier_units_by_carrier=dict(sorted(resources.items())),
        communication_payload_units=float(
            sum(float(bid.communication_payload_units) for bid in components)
        ),
        route_feasible=True,
        continuous_route_feasible=True,
    )
    return AtomicRouteBundle(central=central, component_bids=components)


def _validate_column_tokens(tokens: Sequence[str], all_tokens: set[str], label: str) -> None:
    if not tokens or len(tokens) != len(set(tokens)):
        raise ValueError(f"{label} has empty or duplicate token coverage")
    if not set(tokens).issubset(all_tokens):
        raise ValueError(f"{label} covers unknown task token")


def validate_atomic_bundle(
    bundle: AtomicRouteBundle,
    *,
    all_task_tokens: Sequence[str],
    resource_limits: Mapping[str, CarrierResourceLimit],
) -> None:
    """Verify the local package and coordinate-free summary agree exactly."""
    central = bundle.central
    all_tokens = set(map(str, all_task_tokens))
    _validate_column_tokens(central.covered_tokens, all_tokens, f"bundle {central.bundle_id}")
    rebuilt = build_atomic_route_bundle(central.bundle_id, bundle.component_bids).central
    if tuple(central.covered_tokens) != tuple(rebuilt.covered_tokens):
        raise ValueError("bundle central coverage disagrees with its components")
    if abs(float(central.quoted_cost_m) - float(rebuilt.quoted_cost_m)) > 1e-7:
        raise ValueError("bundle central cost disagrees with its components")
    if dict(central.courier_units_by_carrier) != dict(rebuilt.courier_units_by_carrier):
        raise ValueError("bundle central resource vector disagrees with its components")
    for carrier, units in central.courier_units_by_carrier.items():
        if carrier not in resource_limits or int(units) < 0:
            raise ValueError("bundle has invalid carrier resource entry")


def validate_atomic_selection(
    result: AtomicBundleSelectionResult,
    *,
    normal_bids: Sequence[NCarrierCentralRouteBid],
    bundle_bids: Sequence[CentralBundleBid],
    all_task_tokens: Sequence[str],
    carrier_resource_limits: Mapping[str, CarrierResourceLimit],
) -> None:
    """Check exact coverage, resources and route validity from central data only."""
    normal_by_id = {str(bid.bid_id): bid for bid in normal_bids}
    bundle_by_id = {str(bid.bundle_id): bid for bid in bundle_bids}
    if len(normal_by_id) != len(normal_bids) or len(bundle_by_id) != len(bundle_bids):
        raise ValueError("duplicate normal route or atomic bundle id")
    chosen_routes = [normal_by_id[item] for item in result.selected_route_bid_ids]
    chosen_bundles = [bundle_by_id[item] for item in result.selected_bundle_ids]
    counts = {str(token): 0 for token in all_task_tokens}
    resources = {str(carrier): 0 for carrier in carrier_resource_limits}
    for bid in chosen_routes:
        if not bid.route_feasible or not bid.continuous_route_feasible:
            raise ValueError("selected invalid normal route")
        resources[str(bid.executor)] += int(bid.courier_units)
        for token in bid.covered_tokens:
            counts[str(token)] += 1
    for bid in chosen_bundles:
        if not bid.route_feasible or not bid.continuous_route_feasible:
            raise ValueError("selected invalid atomic package")
        for carrier, units in bid.courier_units_by_carrier.items():
            resources[str(carrier)] += int(units)
        for token in bid.covered_tokens:
            counts[str(token)] += 1
    if any(value != 1 for value in counts.values()):
        raise ValueError("atomic master did not produce exact task coverage")
    if any(
        resources[carrier] > int(limit.max_couriers)
        for carrier, limit in carrier_resource_limits.items()
    ):
        raise ValueError("atomic master exceeds a carrier resource limit")


def solve_atomic_bundle_cover_milp(
    normal_bids: Sequence[NCarrierCentralRouteBid],
    bundle_bids: Sequence[CentralBundleBid],
    *,
    all_task_tokens: Sequence[str],
    carrier_resource_limits: Mapping[str, CarrierResourceLimit],
    fallback_route_bid_ids: Sequence[str],
    time_limit_sec: float = 120.0,
) -> AtomicBundleSelectionResult:
    """Solve exact cover while treating each package as one binary decision."""
    started = perf_counter()
    tokens = tuple(map(str, all_task_tokens))
    token_index = {token: i for i, token in enumerate(tokens)}
    if len(token_index) != len(tokens):
        raise ValueError("all task tokens must be unique")
    carriers = tuple(sorted(map(str, carrier_resource_limits)))
    carrier_index = {carrier: i for i, carrier in enumerate(carriers)}
    normal = tuple(sorted(normal_bids, key=lambda bid: str(bid.bid_id)))
    bundles = tuple(sorted(bundle_bids, key=lambda bid: str(bid.bundle_id)))
    if len({str(bid.bid_id) for bid in normal}) != len(normal):
        raise ValueError("normal route bid ids must be unique")
    if len({str(bid.bundle_id) for bid in bundles}) != len(bundles):
        raise ValueError("atomic bundle ids must be unique")
    for bid in normal:
        _validate_column_tokens(bid.covered_tokens, set(tokens), f"route {bid.bid_id}")
        if str(bid.executor) not in carrier_index:
            raise ValueError("normal route has unknown executor")
    for bid in bundles:
        _validate_column_tokens(bid.covered_tokens, set(tokens), f"bundle {bid.bundle_id}")
        for carrier, units in bid.courier_units_by_carrier.items():
            if str(carrier) not in carrier_index or int(units) < 0:
                raise ValueError("atomic bundle has invalid resource vector")
    columns = tuple(normal) + tuple(bundles)
    n_rows = len(tokens) + len(carriers)
    n_cols = len(columns)
    matrix = np.zeros((n_rows, n_cols), dtype=float)
    costs = np.zeros(n_cols, dtype=float)
    for j, column in enumerate(columns):
        costs[j] = float(column.quoted_cost_m)
        for token in column.covered_tokens:
            matrix[token_index[str(token)], j] = 1.0
        if isinstance(column, NCarrierCentralRouteBid):
            matrix[len(tokens) + carrier_index[str(column.executor)], j] = float(
                column.courier_units
            )
        else:
            for carrier, units in column.courier_units_by_carrier.items():
                matrix[len(tokens) + carrier_index[str(carrier)], j] = float(units)
    lower = np.concatenate((np.ones(len(tokens)), np.full(len(carriers), -np.inf)))
    upper = np.concatenate(
        (
            np.ones(len(tokens)),
            np.asarray([float(carrier_resource_limits[c].max_couriers) for c in carriers]),
        )
    )
    fallback = tuple(map(str, fallback_route_bid_ids))
    normal_ids = {str(bid.bid_id) for bid in normal}
    if not set(fallback).issubset(normal_ids):
        raise ValueError("fallback must reference only normal central routes")
    try:
        solved = milp(
            c=costs,
            integrality=np.ones(n_cols, dtype=int),
            bounds=Bounds(np.zeros(n_cols), np.ones(n_cols)),
            constraints=LinearConstraint(csc_array(matrix), lower, upper),
            options={"time_limit": float(time_limit_sec)},
        )
        status = str(getattr(solved, "message", "unknown"))
        success = bool(getattr(solved, "success", False))
        vector = getattr(solved, "x", None)
        if vector is None:
            raise RuntimeError(status)
        selected = tuple(i for i, value in enumerate(vector) if float(value) >= 0.5)
        route_ids = tuple(str(normal[i].bid_id) for i in selected if i < len(normal))
        bundle_ids = tuple(
            str(bundles[i - len(normal)].bundle_id) for i in selected if i >= len(normal)
        )
        result = AtomicBundleSelectionResult(
            route_ids,
            bundle_ids,
            float(sum(costs[i] for i in selected)),
            status,
            success,
            not success,
            None if success else status,
            perf_counter() - started,
            n_cols,
            "atomic_milp",
            "atomic_milp_optimal" if success else "atomic_milp_incumbent",
        )
        validate_atomic_selection(
            result,
            normal_bids=normal,
            bundle_bids=bundles,
            all_task_tokens=tokens,
            carrier_resource_limits=carrier_resource_limits,
        )
        return result
    except Exception as error:
        fallback_result = AtomicBundleSelectionResult(
            fallback,
            (),
            float(
                sum(
                    float(next(b.quoted_cost_m for b in normal if str(b.bid_id) == item))
                    for item in fallback
                )
            ),
            "fallback",
            False,
            True,
            f"{type(error).__name__}: {error}",
            perf_counter() - started,
            n_cols,
            "owner_only_fallback",
            "atomic_owner_only_fallback",
        )
        validate_atomic_selection(
            fallback_result,
            normal_bids=normal,
            bundle_bids=bundles,
            all_task_tokens=tokens,
            carrier_resource_limits=carrier_resource_limits,
        )
        return fallback_result
