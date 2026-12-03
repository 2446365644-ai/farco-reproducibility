"""Construct carrier views from completion-based planning inputs."""

from dataclasses import dataclass
import hashlib
import json
from farco.kernels.coalition_runner import CoalitionScenario
from farco.kernels.route_bidding_selection import CarrierResourceLimit
from farco.kernels.route_bids import PrivateTask, PublicOffer, ProgressiveBiddingConfig
from farco.kernels.route_columns import assign_regions


@dataclass(frozen=True)
class PlanningTask:
    task_id: str
    owner: str
    planning_xy: tuple
    uncertainty_radius_m: float = 120.0
    region: int = 0

    @property
    def true_xy(self):
        raise AssertionError("no true coordinates in planning-only task")


def make_scenario(c, metadata_root, decoder):
    protocol = ProgressiveBiddingConfig(**c["protocol_config"])
    tasks = assign_regions(
        {
            t: PlanningTask(t, c["owners"][t], tuple(c["planning_xy"][t]))
            for t in sorted(c["owners"])
        },
        protocol.k_regions,
    )
    carriers = sorted(c["depots"])
    private = {a: {} for a in carriers}
    offers = {a: {} for a in carriers}
    for t, x in tasks.items():
        private[x.owner][t] = PrivateTask(t, x.owner, x.planning_xy, 120.0, x.region)
        for a in carriers:
            if a != x.owner:
                # Match the formal builder's positional PublicOffer constructor.
                offers[a][t] = PublicOffer(
                    t,
                    x.owner,
                    x.region,
                    tuple(c["public_xy"][t]),
                    120.0,
                    float(protocol.public_offer_payload_per_task),
                )
    key = hashlib.sha256(
        json.dumps([c["source_id"], "farco"], separators=(",", ":")).encode()
    ).hexdigest()
    row = json.loads(
        (metadata_root / "planning_rows" / (key + ".json")).read_text(encoding="utf-8")
    )
    # PlanningTask exposes only the owner's planning position.
    return CoalitionScenario(
        c["source_id"] + "__unified_" + decoder,
        tasks,
        private,
        offers,
        {a: tuple(c["depots"][a]) for a in carriers},
        {a: CarrierResourceLimit(protocol.max_couriers_per_carrier) for a in carriers},
        "owner_source_foreign_finite_hint_" + decoder,
        protocol,
        float(row["outer_timeout_sec"]),
    )


def assert_hidden_guard(scenario):
    for task in scenario.evaluation_tasks.values():
        assert "true_xy" not in vars(task)
    try:
        _ = next(iter(scenario.evaluation_tasks.values())).true_xy
    except AssertionError as error:
        assert "true coordinates" in str(error)
    else:
        raise AssertionError("hidden geometry was exposed")
