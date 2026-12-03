"""Dispatch carrier pricing requests to a persistent process pool."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import sha256
from multiprocessing import get_context
import os
import pickle
from time import perf_counter
from typing import Sequence


def _initialize_worker() -> None:
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"


@dataclass
class EngineeringPoolAudit:
    chain_request_count: int = 0
    logical_route_request_count: int = 0
    physical_route_evaluation_count: int = 0
    cache_hit_count: int = 0
    request_payload_bytes: int = 0
    result_payload_bytes: int = 0
    chain_wall_sec: float = 0.0
    fallback_reason: str | None = None
    backend: str = "unknown"
    chain_cache_hit_count: int = 0
    chain_cache_miss_count: int = 0
    route_cache_hit_count: int = 0
    route_cache_miss_count: int = 0

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["cache_hit_ratio"] = (
            float(self.cache_hit_count) / float(self.logical_route_request_count)
            if self.logical_route_request_count
            else 0.0
        )
        return data


class EngineeringQualityChainPool:
    """One bounded, non-nested process pool for a complete Q2E scene."""

    def __init__(self, workers: int = 4, *, allow_serial_fallback: bool = False) -> None:
        if int(workers) <= 0:
            raise ValueError("workers must be positive")
        self.workers = int(workers)
        self.allow_serial_fallback = bool(allow_serial_fallback)
        self.executor: ProcessPoolExecutor | None = None
        self.thread_executor: ThreadPoolExecutor | None = None
        self.backend = "persistent_quality_chain_pool"
        self.submitted = 0
        self.completed = 0
        self.fallback_count = 0
        self._chain_cache: dict[object, object] = {}
        # Keep view objects alive while their per-object semantic signatures are
        # cached; this also prevents object-id reuse from invalidating a cache.
        self._view_refs: dict[int, object] = {}
        self._view_keys: dict[int, object] = {}
        self.audit = EngineeringPoolAudit()

    def __enter__(self) -> "EngineeringQualityChainPool":
        try:
            self.executor = ProcessPoolExecutor(
                max_workers=self.workers,
                initializer=_initialize_worker,
                mp_context=get_context("spawn"),
            )
        except (OSError, PermissionError, RuntimeError) as error:
            self.executor = None
            self.backend = "thread_fallback"
            self.audit.fallback_reason = f"{type(error).__name__}: {error}"
            if not self.allow_serial_fallback:
                raise RuntimeError(
                    f"Q2E process-pool startup failed: {self.audit.fallback_reason}"
                ) from error
            self.thread_executor = ThreadPoolExecutor(max_workers=self.workers)
        self.audit.backend = self.backend
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=False)
            self.executor = None
        if self.thread_executor is not None:
            self.thread_executor.shutdown(wait=True, cancel_futures=False)
            self.thread_executor = None
        self._chain_cache.clear()
        self._view_refs.clear()
        self._view_keys.clear()

    @staticmethod
    def _size(value: object) -> int:
        return len(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))

    def _request_key(self, value: object) -> object:
        view = getattr(value, "view", None)
        if view is not None:
            view_id = id(view)
            self._view_refs.setdefault(view_id, view)
            view_key = self._view_keys.get(view_id)
            if view_key is None:
                own = tuple(
                    (
                        str(token),
                        str(getattr(task, "owner", "")),
                        tuple(map(float, getattr(task, "planning_xy", (0.0, 0.0)))),
                        float(getattr(task, "uncertainty_radius_m", 0.0)),
                        int(getattr(task, "region", -1)),
                    )
                    for token, task in sorted(getattr(view, "own_private_tasks", {}).items())
                )
                foreign = tuple(
                    (
                        str(token),
                        str(getattr(offer, "owner", "")),
                        tuple(map(float, getattr(offer, "coarse_xy", (0.0, 0.0)))),
                        float(getattr(offer, "uncertainty_radius_m", 0.0)),
                        int(getattr(offer, "coarse_region", -1)),
                    )
                    for token, offer in sorted(getattr(view, "foreign_public_offers", {}).items())
                )
                owners = tuple(
                    sorted(
                        (
                            str(token),
                            str(owner),
                        )
                        for token, owner in (
                            getattr(view, "original_owner_by_token", {}) or {}
                        ).items()
                    )
                )
                view_key = (
                    "view",
                    str(getattr(view, "carrier", "")),
                    tuple(map(float, getattr(view, "depot_xy", (0.0, 0.0)))),
                    own,
                    foreign,
                    owners,
                )
                self._view_keys[view_id] = view_key
            if hasattr(value, "start_mode"):
                return (
                    "quality_chain",
                    view_key,
                    getattr(value, "protocol_config", None),
                    tuple(getattr(value, "tokens", tuple())),
                    int(getattr(value, "route_count", 0)),
                    str(getattr(value, "lane", "")),
                    getattr(value, "config", None),
                    str(getattr(value, "start_mode", "")),
                )
            return (
                "route_request",
                view_key,
                getattr(value, "config", None),
                tuple(getattr(value, "covered_tokens", tuple())),
                int(getattr(value, "column_index", 0)),
                bool(getattr(value, "rejection_is_error", False)),
                tuple(getattr(value, "initial_route_tokens", tuple())),
            )
        return sha256(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)).hexdigest()

    def evaluate_quality_chains(self, requests: Sequence[object]) -> tuple[object, ...]:
        """Run independent start-mode chains and preserve caller order."""
        if not requests:
            return tuple()
        from farco.kernels.multiroute_search import _run_quality_start_mode_chain

        requests = tuple(requests)
        keys = tuple(self._request_key(item) for item in requests)
        cached: dict[str, object] = {
            key: self._chain_cache[key] for key in keys if key in self._chain_cache
        }
        missing_by_key: dict[str, object] = {}
        for item, key in zip(requests, keys):
            if key not in cached:
                missing_by_key.setdefault(key, item)
        missing_keys = tuple(missing_by_key)
        missing = tuple(missing_by_key[key] for key in missing_keys)
        self.audit.chain_request_count += len(requests)
        self.audit.chain_cache_hit_count += sum(key in cached for key in keys)
        self.audit.chain_cache_miss_count += len(missing)
        self.audit.request_payload_bytes += sum(self._size(item) for item in missing)
        started = perf_counter()
        computed: tuple[object, ...]
        if not missing:
            computed = tuple()
        elif self.executor is None and self.thread_executor is not None:
            futures = [
                self.thread_executor.submit(_run_quality_start_mode_chain, item) for item in missing
            ]
            try:
                computed = tuple(future.result() for future in futures)
            except (OSError, PermissionError, RuntimeError) as error:
                self.backend = "serial_fallback"
                self.fallback_count += len(missing)
                self.audit.fallback_reason = f"{type(error).__name__}: {error}"
                computed = tuple(_run_quality_start_mode_chain(item) for item in missing)
        elif self.executor is None:
            self.backend = "serial_fallback"
            self.fallback_count += len(missing)
            if not self.allow_serial_fallback:
                raise RuntimeError(
                    "Q2E process-pool is unavailable: "
                    f"{self.audit.fallback_reason or 'no executor was created'}"
                )
            computed = tuple(_run_quality_start_mode_chain(item) for item in missing)
        else:
            try:
                futures = [
                    self.executor.submit(_run_quality_start_mode_chain, item) for item in missing
                ]
                computed = tuple(future.result() for future in futures)
            except (OSError, PermissionError, RuntimeError) as error:
                self.backend = "serial_fallback"
                self.fallback_count += len(missing)
                self.audit.fallback_reason = f"{type(error).__name__}: {error}"
                if not self.allow_serial_fallback:
                    raise RuntimeError(
                        "Q2E quality-chain worker failed; serial fallback is disabled: "
                        f"{self.audit.fallback_reason}"
                    ) from error
                computed = tuple(_run_quality_start_mode_chain(item) for item in missing)
        self.audit.backend = self.backend
        for key, row in zip(missing_keys, computed):
            self._chain_cache[key] = row
        rows = tuple(self._chain_cache[key] for key in keys)
        self.audit.chain_wall_sec += float(perf_counter() - started)
        self.audit.result_payload_bytes += sum(self._size(item) for item in computed)
        self.audit.logical_route_request_count += sum(
            int(item.logical_route_request_count) for item in rows
        )
        self.audit.physical_route_evaluation_count += sum(
            int(item.physical_route_evaluation_count) for item in computed
        )
        self.audit.cache_hit_count += sum(int(item.cache_hit_count) for item in computed)
        self.submitted += sum(int(item.logical_route_request_count) for item in rows)
        self.completed += sum(int(item.physical_route_evaluation_count) for item in computed)
        return rows
