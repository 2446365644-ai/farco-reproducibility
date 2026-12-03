"""Store distinct feasible routes and their quoted costs for a carrier."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence
from farco.kernels.route_bidding_protocol import NCarrierCentralRouteBid
from farco.kernels.route_bidding_selection import LpPriceResult, reduced_cost_from_lp_prices
from farco.kernels.route_bids import SubmittedRouteBid


@dataclass(frozen=True)
class ArchiveCandidate:
    bid: SubmittedRouteBid
    origin: str
    reduced_cost: float | None = None
    bottleneck_score: float = 0.0


class CarrierLocalRouteArchive:
    """Dedupe and dominance-prune planning bids by carrier and coverage set."""

    def __init__(self, *, per_carrier_limit: int = 512) -> None:
        self.per_carrier_limit = int(per_carrier_limit)
        self._best: dict[tuple[str, tuple[str, ...]], ArchiveCandidate] = {}
        self.raw_count = 0
        self.invalid_count = 0
        self.deduped_count = 0
        self.dominated_count = 0

    @staticmethod
    def _key(bid: SubmittedRouteBid) -> tuple[str, tuple[str, ...]]:
        return str(bid.carrier), tuple(sorted(map(str, bid.covered_tokens)))

    @staticmethod
    def _valid(bid: SubmittedRouteBid) -> bool:
        return bool(
            bid.route_feasible
            and bid.continuous_route_feasible
            and bid.covered_tokens
            and len(set(map(str, bid.covered_tokens))) == len(bid.covered_tokens)
        )

    def add(self, bid: SubmittedRouteBid, *, origin: str) -> None:
        self.raw_count += 1
        if not self._valid(bid):
            self.invalid_count += 1
            return
        key = self._key(bid)
        previous = self._best.get(key)
        candidate = ArchiveCandidate(bid=bid, origin=str(origin))
        if previous is None:
            self._best[key] = candidate
            return
        self.deduped_count += 1
        if (float(candidate.bid.quoted_cost_m), candidate.bid.bid_id) < (
            float(previous.bid.quoted_cost_m),
            previous.bid.bid_id,
        ):
            self._best[key] = candidate
        else:
            self.dominated_count += 1

    def add_many(self, bids: Iterable[SubmittedRouteBid], *, origin: str) -> None:
        for bid in bids:
            self.add(bid, origin=origin)

    def _pruned(self) -> tuple[ArchiveCandidate, ...]:
        by_carrier: dict[str, list[ArchiveCandidate]] = defaultdict(list)
        for item in self._best.values():
            by_carrier[str(item.bid.carrier)].append(item)
        rows: list[ArchiveCandidate] = []
        for carrier in sorted(by_carrier):
            rows.extend(
                sorted(
                    by_carrier[carrier],
                    key=lambda item: (
                        float(item.bid.quoted_cost_m) / max(len(item.bid.covered_tokens), 1),
                        -len(item.bid.covered_tokens),
                        item.bid.bid_id,
                    ),
                )[: self.per_carrier_limit]
            )
        return tuple(rows)

    def bids(self) -> tuple[SubmittedRouteBid, ...]:
        return tuple(
            item.bid
            for item in sorted(
                self._pruned(),
                key=lambda item: (
                    item.bid.carrier,
                    tuple(sorted(item.bid.covered_tokens)),
                    item.bid.bid_id,
                ),
            )
        )

    def snapshot(self) -> tuple[ArchiveCandidate, ...]:
        """Return all per-coverage winners for compact worker IPC.

        This intentionally does not apply ``per_carrier_limit``.  The parent
        archive applies the same final limit after merging all workers, so no
        candidate that could enter the global archive is discarded early.
        """

        return tuple(
            sorted(
                self._best.values(),
                key=lambda item: (
                    item.bid.carrier,
                    tuple(sorted(item.bid.covered_tokens)),
                    item.bid.bid_id,
                ),
            )
        )

    def merge_worker_snapshot(
        self,
        snapshot: Iterable[ArchiveCandidate],
        *,
        raw_count: int,
        invalid_count: int,
        deduped_count: int,
        dominated_count: int,
    ) -> None:
        """Merge a worker's deduplicated archive without losing audit counts."""

        rows = tuple(snapshot)
        for item in rows:
            self.add(item.bid, origin=item.origin)
        # ``add`` counted each snapshot row as raw.  Replace those counts with
        # the worker's full event counters while retaining cross-worker
        # duplicate decisions made by this parent archive.
        self.raw_count += max(0, int(raw_count) - len(rows))
        self.invalid_count += int(invalid_count)
        self.deduped_count += int(deduped_count)
        self.dominated_count += int(dominated_count)

    def select_by_lp_prices(
        self,
        central_by_id: Mapping[str, NCarrierCentralRouteBid],
        prices: LpPriceResult,
        *,
        bottleneck_tokens: Sequence[str],
        global_limit: int = 8,
        per_target_limit: int = 4,
    ) -> tuple[ArchiveCandidate, ...]:
        """Return a bounded, deterministic archive query with no coordinates."""
        targets = tuple(map(str, bottleneck_tokens))
        ranked: list[ArchiveCandidate] = []
        for item in self._pruned():
            central = central_by_id.get(str(item.bid.bid_id))
            if central is None:
                continue
            rc = reduced_cost_from_lp_prices(central, prices)
            hit = sum(token in set(map(str, item.bid.covered_tokens)) for token in targets)
            if rc < -1e-8 or hit:
                ranked.append(
                    ArchiveCandidate(
                        bid=item.bid,
                        origin=item.origin,
                        reduced_cost=float(rc),
                        bottleneck_score=float(hit),
                    )
                )
        selected: list[ArchiveCandidate] = []
        used: set[str] = set()
        for target in targets:
            choices = [row for row in ranked if target in set(map(str, row.bid.covered_tokens))]
            for row in sorted(
                choices,
                key=lambda item: (
                    item.reduced_cost if item.reduced_cost is not None else 0.0,
                    -item.bottleneck_score,
                    item.bid.bid_id,
                ),
            )[: int(per_target_limit)]:
                if row.bid.bid_id not in used and len(selected) < int(global_limit):
                    selected.append(row)
                    used.add(row.bid.bid_id)
        for row in sorted(
            ranked,
            key=lambda item: (
                item.reduced_cost if item.reduced_cost is not None else 0.0,
                -item.bottleneck_score,
                item.bid.bid_id,
            ),
        ):
            if len(selected) >= int(global_limit):
                break
            if row.bid.bid_id not in used:
                selected.append(row)
                used.add(row.bid.bid_id)
        return tuple(selected)

    def audit(self) -> dict[str, int]:
        return {
            "raw_route_count": int(self.raw_count),
            "valid_route_count": int(len(self._best)),
            "invalid_route_count": int(self.invalid_count),
            "deduped_route_count": int(self.deduped_count),
            "dominated_route_count": int(self.dominated_count),
            "retained_route_count": int(len(self.bids())),
            "per_carrier_limit": int(self.per_carrier_limit),
        }
