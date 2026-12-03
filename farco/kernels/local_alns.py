"""Order tasks within a vehicle route by local search."""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from functools import lru_cache
from typing import Mapping, Sequence


@dataclass(frozen=True)
class LocalAlnsConfig:
    iterations: int = 16
    random_seed: int = 20260716
    removal_fraction: float = 0.22
    min_removal_count: int = 1
    max_removal_count: int = 12
    initial_temperature_m: float = 600.0
    cooling_rate: float = 0.94

    def __post_init__(self) -> None:
        if int(self.iterations) < 0:
            raise ValueError("iterations must be nonnegative")
        if not 0.0 < float(self.removal_fraction) <= 1.0:
            raise ValueError("removal_fraction must be in (0, 1]")
        if int(self.min_removal_count) <= 0:
            raise ValueError("min_removal_count must be positive")
        if int(self.max_removal_count) < int(self.min_removal_count):
            raise ValueError("max_removal_count must be at least min_removal_count")
        if float(self.initial_temperature_m) <= 0.0:
            raise ValueError("initial_temperature_m must be positive")
        if not 0.0 < float(self.cooling_rate) < 1.0:
            raise ValueError("cooling_rate must be in (0, 1)")


def _stable_seed(*parts: object) -> int:
    payload = "|".join(map(str, parts)).encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:16], 16)


@lru_cache(maxsize=200_000)
def _distance(left: tuple[float, float], right: tuple[float, float]) -> float:
    return float(math.hypot(float(left[0]) - float(right[0]), float(left[1]) - float(right[1])))


def planning_route_length(
    order: Sequence[str],
    planning_xy: Mapping[str, tuple[float, float]],
    depot_xy: tuple[float, float],
) -> float:
    route = tuple(map(str, order))
    if not route:
        return 0.0
    total = _distance(depot_xy, planning_xy[route[0]])
    total += sum(
        _distance(planning_xy[left], planning_xy[right])
        for left, right in zip(route[:-1], route[1:])
    )
    total += _distance(planning_xy[route[-1]], depot_xy)
    return float(total)


def _best_insertion(
    partial: tuple[str, ...],
    token: str,
    planning_xy: Mapping[str, tuple[float, float]],
    depot_xy: tuple[float, float],
) -> tuple[str, ...]:
    ranked = []
    for index in range(len(partial) + 1):
        candidate = partial[:index] + (token,) + partial[index:]
        left = depot_xy if index == 0 else planning_xy[partial[index - 1]]
        right = depot_xy if index == len(partial) else planning_xy[partial[index]]
        insertion_delta = (
            _distance(left, planning_xy[token])
            + _distance(planning_xy[token], right)
            - _distance(left, right)
        )
        ranked.append((float(insertion_delta), candidate))
    return min(ranked, key=lambda item: (item[0], item[1]))[1]


def _construct_from_empty(
    tokens: tuple[str, ...],
    planning_xy: Mapping[str, tuple[float, float]],
    depot_xy: tuple[float, float],
    rng: random.Random,
) -> tuple[str, ...]:
    shuffled = list(tokens)
    rng.shuffle(shuffled)
    route: tuple[str, ...] = ()
    for token in shuffled:
        route = _best_insertion(route, token, planning_xy, depot_xy)
    return route


def _destroy_repair(
    route: tuple[str, ...],
    planning_xy: Mapping[str, tuple[float, float]],
    depot_xy: tuple[float, float],
    config: LocalAlnsConfig,
    rng: random.Random,
) -> tuple[str, ...]:
    if len(route) <= 2:
        return route
    removal_count = max(
        int(config.min_removal_count),
        int(round(len(route) * float(config.removal_fraction))),
    )
    removal_count = min(int(config.max_removal_count), removal_count, len(route) - 1)
    removed = set(rng.sample(list(route), removal_count))
    partial = tuple(token for token in route if token not in removed)
    removed_order = sorted(removed)
    rng.shuffle(removed_order)
    repaired = partial
    for token in removed_order:
        repaired = _best_insertion(repaired, token, planning_xy, depot_xy)
    return repaired


def alns_planning_order(
    task_ids: Sequence[str],
    planning_xy: Mapping[str, tuple[float, float]],
    depot_xy: tuple[float, float],
    config: LocalAlnsConfig = LocalAlnsConfig(),
    *,
    route_seed: object,
) -> tuple[str, ...]:
    """Return a complete deterministic route using planning coordinates only."""

    tokens = tuple(sorted({str(task_id) for task_id in task_ids}))
    if set(tokens) != set(map(str, planning_xy)):
        missing = sorted(set(tokens).difference(planning_xy))
        if missing:
            raise ValueError(f"missing planning coordinates: {missing}")
    if len(tokens) <= 1:
        return tokens
    rng = random.Random(_stable_seed(config.random_seed, route_seed, tokens))
    current = _construct_from_empty(tokens, planning_xy, depot_xy, rng)
    current_length = planning_route_length(current, planning_xy, depot_xy)
    best = current
    best_length = current_length
    temperature = float(config.initial_temperature_m)
    for _ in range(int(config.iterations)):
        candidate = _destroy_repair(current, planning_xy, depot_xy, config, rng)
        candidate_length = planning_route_length(candidate, planning_xy, depot_xy)
        delta = candidate_length - current_length
        if delta <= 1e-9 or rng.random() < math.exp(-delta / max(temperature, 1e-9)):
            current = candidate
            current_length = candidate_length
        if candidate_length + 1e-9 < best_length:
            best = candidate
            best_length = candidate_length
        temperature *= float(config.cooling_rate)
    if len(best) != len(tokens) or len(set(best)) != len(tokens) or set(best) != set(tokens):
        raise AssertionError("ALNS returned an invalid route permutation")
    return tuple(best)
