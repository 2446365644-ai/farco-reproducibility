"""Represent tasks, vehicles and complete route columns and calculate their costs."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from typing import Mapping

FIXED_ROUTE_COST_M = 80.0
RISK_WEIGHT = 0.10
DISCLOSURE_PER_FOREIGN_TASK_M = 28.0
COMMUNICATION_COST_M = 4.0
EXACT_ROUTE_ORDER_LIMIT = 5


@dataclass(frozen=True)
class Task:
    task_id: str
    owner: str
    planning_xy: tuple[float, float]
    true_xy: tuple[float, float]
    uncertainty_radius_m: float
    region: int


@dataclass(frozen=True)
class Agent:
    agent_id: str
    carrier: str
    region: int
    depot_xy: tuple[float, float]


@dataclass(frozen=True)
class RouteColumn:
    column_id: str
    agent_id: str
    covered_tasks: tuple[str, ...]
    planned_route: tuple[str, ...]
    planned_route_length_m: float
    true_route_length_m: float
    risk_cost_m: float
    disclosure_cost_m: float
    communication_cost_m: float
    reduced_cost_m: float
    planning_leakage: int
    fixed_route_cost_m: float = 0.0

    @property
    def total_planning_cost_m(self) -> float:
        return float(
            self.planned_route_length_m
            + self.fixed_route_cost_m
            + self.risk_cost_m
            + self.disclosure_cost_m
            + self.communication_cost_m
        )


@dataclass(frozen=True)
class MasterSolution:
    method: str
    selected_columns: tuple[RouteColumn, ...]
    planning_objective_m: float
    true_execution_length_m: float
    risk_cost_m: float
    disclosure_cost_m: float
    communication_cost_m: float
    route_valid: bool
    missing_task_count: int
    duplicate_task_count: int
    planning_leakage: int
    generated_column_count: int
    uploaded_column_count: int
    round_count: int
    accepted: bool
    risk_adjusted_saving_m: float


def xy_distance(left: tuple[float, float], right: tuple[float, float]) -> float:
    return float(math.hypot(float(left[0]) - float(right[0]), float(left[1]) - float(right[1])))


def _coord(task: Task, source: str) -> tuple[float, float]:
    if source == "planning":
        return task.planning_xy
    if source == "true":
        return task.true_xy
    raise ValueError(f"Unknown coordinate source: {source}")


def route_length_for_order(
    order: tuple[str, ...],
    tasks: dict[str, Task],
    depot_xy: tuple[float, float],
    source: str,
) -> float:
    if not order:
        return 0.0
    total = xy_distance(depot_xy, _coord(tasks[order[0]], source))
    for left, right in zip(order[:-1], order[1:]):
        total += xy_distance(_coord(tasks[left], source), _coord(tasks[right], source))
    total += xy_distance(_coord(tasks[order[-1]], source), depot_xy)
    return float(total)


def best_planning_order(
    task_ids: tuple[str, ...],
    tasks: dict[str, Task],
    depot_xy: tuple[float, float],
) -> tuple[str, ...]:
    if len(task_ids) <= 1:
        return tuple(task_ids)
    if len(task_ids) > EXACT_ROUTE_ORDER_LIMIT:
        return improve_order_two_opt(
            nearest_planning_order(task_ids, tasks, depot_xy), tasks, depot_xy
        )
    best_order: tuple[str, ...] | None = None
    best_length = math.inf
    for perm in itertools.permutations(task_ids):
        length = route_length_for_order(tuple(perm), tasks, depot_xy, source="planning")
        if length + 1e-9 < best_length:
            best_length = length
            best_order = tuple(perm)
    if best_order is None:
        raise ValueError("No route order generated")
    return best_order


def nearest_planning_order(
    task_ids: tuple[str, ...],
    tasks: dict[str, Task],
    depot_xy: tuple[float, float],
) -> tuple[str, ...]:
    remaining = set(task_ids)
    order: list[str] = []
    current = depot_xy
    while remaining:
        next_task = min(
            remaining,
            key=lambda task_id: (xy_distance(current, tasks[task_id].planning_xy), task_id),
        )
        order.append(next_task)
        remaining.remove(next_task)
        current = tasks[next_task].planning_xy
    return tuple(order)


def improve_order_two_opt(
    order: tuple[str, ...],
    tasks: dict[str, Task],
    depot_xy: tuple[float, float],
    max_passes: int = 4,
) -> tuple[str, ...]:
    best = list(order)
    best_length = route_length_for_order(tuple(best), tasks, depot_xy, "planning")
    n_tasks = len(best)
    for _ in range(max_passes):
        improved = False
        for left in range(n_tasks - 2):
            for right in range(left + 2, n_tasks):
                candidate = (
                    best[: left + 1]
                    + list(reversed(best[left + 1 : right + 1]))
                    + best[right + 1 :]
                )
                length = route_length_for_order(tuple(candidate), tasks, depot_xy, "planning")
                if length + 1e-9 < best_length:
                    best = candidate
                    best_length = length
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break
    return tuple(best)


def route_coverage_audit(
    selected_columns: tuple[RouteColumn, ...], all_task_ids: tuple[str, ...]
) -> tuple[bool, int, int]:
    required = set(all_task_ids)
    seen: list[str] = []
    for column in selected_columns:
        seen.extend(column.covered_tasks)
    seen_set = set(seen)
    missing = len(required - seen_set)
    duplicate = len(seen) - len(seen_set)
    return bool(missing == 0 and duplicate == 0 and seen_set == required), missing, duplicate


def make_route_column(
    agent: Agent,
    task_ids: tuple[str, ...],
    tasks: dict[str, Task],
    task_prices: dict[str, float] | None,
    column_index: int,
    fixed_route_cost_m: float = FIXED_ROUTE_COST_M,
    risk_weight: float = RISK_WEIGHT,
    disclosure_per_foreign_task_m: float = DISCLOSURE_PER_FOREIGN_TASK_M,
    communication_cost_m: float = COMMUNICATION_COST_M,
    planned_route_override: tuple[str, ...] | None = None,
    original_owner_by_token: Mapping[str, str] | None = None,
) -> RouteColumn:
    covered = tuple(task_ids)
    if planned_route_override is None:
        planned_route = best_planning_order(covered, tasks, agent.depot_xy)
    else:
        planned_route = tuple(map(str, planned_route_override))
        if (
            len(planned_route) != len(covered)
            or len(set(planned_route)) != len(planned_route)
            or set(planned_route) != set(covered)
        ):
            raise ValueError("planned_route_override must exactly cover task_ids")
    planned_length = route_length_for_order(planned_route, tasks, agent.depot_xy, "planning")
    true_length = route_length_for_order(planned_route, tasks, agent.depot_xy, "true")
    risk_cost = float(
        risk_weight
        * sum(
            float(tasks[task_id].uncertainty_radius_m)
            for task_id in covered
            if tasks[task_id].owner == "B"
        )
    )
    owner_map = original_owner_by_token or {task_id: tasks[task_id].owner for task_id in covered}
    foreign_count = sum(
        1
        for task_id in covered
        if str(owner_map.get(task_id, tasks[task_id].owner)) != str(agent.carrier)
    )
    disclosure_cost = float(disclosure_per_foreign_task_m * foreign_count)
    price_sum = float(sum((task_prices or {}).get(task_id, 0.0) for task_id in covered))
    temporary = RouteColumn(
        column_id="",
        agent_id=agent.agent_id,
        covered_tasks=covered,
        planned_route=planned_route,
        planned_route_length_m=float(planned_length),
        true_route_length_m=float(true_length),
        risk_cost_m=risk_cost,
        disclosure_cost_m=disclosure_cost,
        communication_cost_m=float(communication_cost_m),
        reduced_cost_m=0.0,
        planning_leakage=0,
        fixed_route_cost_m=float(fixed_route_cost_m),
    )
    reduced = float(temporary.total_planning_cost_m - price_sum)
    compact_tasks = "-".join(covered)
    return replace(
        temporary,
        column_id=f"{agent.agent_id}_c{column_index:04d}_{compact_tasks}",
        reduced_cost_m=reduced,
    )


def assign_regions(tasks: dict[str, Task], k_regions: int) -> dict[str, Task]:
    if k_regions <= 1:
        return {task_id: replace(task, region=0) for task_id, task in tasks.items()}
    xs = sorted(float(task.planning_xy[0]) for task in tasks.values())
    thresholds = [xs[int(len(xs) * r / k_regions)] for r in range(1, k_regions)]
    assigned: dict[str, Task] = {}
    for task_id, task in tasks.items():
        region = sum(float(task.planning_xy[0]) >= threshold for threshold in thresholds)
        assigned[task_id] = replace(task, region=int(min(region, k_regions - 1)))
    return assigned
