"""Publish coarse task reports and decode authorised location hints."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import secrets
import threading
from pathlib import Path

OFFER_PROTOCOL = "source_hint_release_v1"
CANDIDATE_PROTOCOL = "public_grid_5x5_step70_v1"
CERTIFICATE_TYPE = "quantized_source_position_hint"
FEASIBILITY_MODE = "planning_source_only_no_road_verification"
RADIUS_M, REPORT_NOISE_M, HINT_NOISE_M, GRID_STEP_M = 200.0, 160.0, 14.0, 70.0
COARSE_GRID_M, MAX_RECEIVERS = 400.0, 2
DETAIL_FIELDS = frozenset(
    {
        "offer_id",
        "task_token",
        "offer_epoch",
        "owner_id",
        "reported_x",
        "reported_y",
        "radius_m",
        "certificate_type",
        "certificate_payload",
        "candidate_protocol",
        "feasibility_mode",
        "offer_protocol",
    }
)
AUTHORIZED_FIELDS = DETAIL_FIELDS | {"receiver_id", "detailed_offer_authorized"}
COARSE_FIELDS = frozenset(
    {
        "offer_id",
        "task_token",
        "offer_epoch",
        "owner_id",
        "grid_x",
        "grid_y",
        "radius_band_m",
        "candidate_protocol",
        "offer_protocol",
    }
)
OFFSETS = tuple(
    (GRID_STEP_M * dx, GRID_STEP_M * dy) for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)
)
ROOT = Path(__file__).resolve().parent
TABLE = ROOT / "assets/conditional_offsets.json"
ANALYSIS = ROOT / "assets/observation_model.json"
TABLE_SHA = "81b6af4a3aa7a67f9771778cdf78f4e0225987bda1fb135c52184f8ffbe7fa1c"
ANALYSIS_SHA = "6467e9f19b7df1338370108831bc85f7b8a39afd17d546d4669a7de35db05371"


def identifier(value):
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value) is None:
        raise ValueError("Carrier identifiers must be short opaque ASCII identifiers")
    return value


def epoch_value(value):
    if type(value) is not int or not 0 <= value <= 2**31 - 1:
        raise ValueError("An explicit nonnegative integer epoch is required")
    return value


def numeric(value):
    if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e7:
        raise ValueError("Finite numeric local-metre coordinate within +/-1e7 required")
    return float(value)


def point(value):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError("Two-dimensional local-metre position required")
    return tuple(numeric(x) for x in value)


def _disk(rng, radius):
    angle, radial = rng.random(), rng.random()
    if not (0 <= angle < 1 and 0 <= radial < 1):
        raise ValueError("Private random source must produce uniforms in [0,1)")
    t, r = angle * 2 * math.pi, math.sqrt(radial) * radius
    return r * math.cos(t), r * math.sin(t)


class OwnerPublisher:
    """Owner-local memory cache; caller identity/authenticated transport external.

    Private test sources are injectable only for synthetic tests. Default uses
    OS-backed random numbers and independent opaque identifiers, not fine-rank
    derived seeds. Cache persistence, restart handling and cross-epoch privacy
    are not implemented. Do not instantiate a new publisher to refresh a task.
    """

    def __init__(self, owner_id, offer_epoch, *, _test_random=None, _test_token_factory=None):
        self.owner_id, self.offer_epoch = identifier(owner_id), epoch_value(offer_epoch)
        self._rng = secrets.SystemRandom() if _test_random is None else _test_random
        self._token_factory = (
            (lambda: secrets.token_hex(10)) if _test_token_factory is None else _test_token_factory
        )
        self._cache, self._offers, self._lock = {}, {}, threading.RLock()

    def _receivers(self, values):
        if isinstance(values, str):
            raise ValueError("Receiver collection must not be a string")
        result = frozenset(identifier(x) for x in values)
        if self.owner_id in result or len(result) > MAX_RECEIVERS:
            raise ValueError("At most two distinct foreign receivers are permitted")
        return result

    def register(self, private_task_key, source_xy, *, approved_receivers=()):
        """Register once; repeat is idempotent, conflicting source/approval fails."""
        if not isinstance(private_task_key, str) or not private_task_key:
            raise ValueError("Owner-local nonempty task key required")
        z, receivers = point(source_xy), self._receivers(approved_receivers)
        if any(abs(x) > 1e7 - RADIUS_M for x in z):
            raise ValueError("Source must leave the declared report-range margin")
        with self._lock:
            if private_task_key in self._cache:
                stored = self._cache[private_task_key]
                if stored["source"] != z or stored["receivers"] != receivers:
                    raise ValueError(
                        "Same task/epoch cannot change source or approval; no re-randomization"
                    )
                return copy.deepcopy(stored["coarse"])
            # Coin and identifier generation depend on no source ordering, ID or seed.
            suffix = self._token_factory()
            if not isinstance(suffix, str) or re.fullmatch("[0-9a-f]{20}", suffix) is None:
                raise ValueError("Opaque token fixture must return twenty lowercase hex characters")
            token = "tok_" + suffix
            offer_id = f"offer_{self.owner_id}_{token}_e{self.offer_epoch}"
            if offer_id in self._offers:
                raise ValueError("Identifier collision; no silent task overwrite")
            b, v = _disk(self._rng, REPORT_NOISE_M), _disk(self._rng, HINT_NOISE_M)
            r, a = (z[0] + b[0], z[1] + b[1]), (z[0] + v[0], z[1] + v[1])
            distances = [math.hypot(r[0] + u[0] - a[0], r[1] + u[1] - a[1]) for u in OFFSETS]
            # Ascending native grid identifier resolves exact ties.
            j = min(range(25), key=lambda k: (distances[k], k))
            detail = {
                "offer_id": offer_id,
                "task_token": token,
                "offer_epoch": self.offer_epoch,
                "owner_id": self.owner_id,
                "reported_x": r[0],
                "reported_y": r[1],
                "radius_m": RADIUS_M,
                "certificate_type": CERTIFICATE_TYPE,
                "certificate_payload": json.dumps([f"g_{j:02d}"], separators=(",", ":")),
                "candidate_protocol": CANDIDATE_PROTOCOL,
                "feasibility_mode": FEASIBILITY_MODE,
                "offer_protocol": OFFER_PROTOCOL,
            }
            coarse = {
                k: detail[k]
                for k in (
                    "offer_id",
                    "task_token",
                    "offer_epoch",
                    "owner_id",
                    "candidate_protocol",
                    "offer_protocol",
                )
            }
            coarse.update(
                grid_x=math.floor(r[0] / COARSE_GRID_M),
                grid_y=math.floor(r[1] / COARSE_GRID_M),
                radius_band_m=200,
            )
            self._cache[private_task_key] = {
                "source": z,
                "receivers": receivers,
                "detail": detail,
                "coarse": coarse,
            }
            self._offers[offer_id] = private_task_key
            return copy.deepcopy(coarse)

    def coarse_registry(self):
        with self._lock:
            return [
                copy.deepcopy(self._cache[self._offers[k]]["coarse"]) for k in sorted(self._offers)
            ]

    def authorized_view(self, offer_id, receiver_id):
        """Logical default-deny boundary; authenticated caller binding external."""
        receiver_id = identifier(receiver_id)
        with self._lock:
            if offer_id not in self._offers:
                raise PermissionError("No authorized detailed offer")
            stored = self._cache[self._offers[offer_id]]
            if receiver_id not in stored["receivers"]:
                raise PermissionError("No authorized detailed offer")
            row = copy.deepcopy(stored["detail"])
            row.update(receiver_id=receiver_id, detailed_offer_authorized=True)
            return row


def validate_authorized(row):
    """Schema validation, NOT verification of a cryptographic authorization."""
    if not isinstance(row, dict) or set(row) != AUTHORIZED_FIELDS:
        raise ValueError("Exactly one authorized source-hint row, no private/history/cohort fields")
    owner, receiver = identifier(row["owner_id"]), identifier(row["receiver_id"])
    if owner == receiver or row["detailed_offer_authorized"] is not True:
        raise PermissionError("Foreign authorized record required")
    epoch_value(row["offer_epoch"])
    if (
        row["offer_protocol"],
        row["candidate_protocol"],
        row["certificate_type"],
        row["feasibility_mode"],
    ) != (OFFER_PROTOCOL, CANDIDATE_PROTOCOL, CERTIFICATE_TYPE, FEASIBILITY_MODE):
        raise ValueError("Unsupported protocol; never silently apply this table to another channel")
    if type(row["radius_m"]) not in (int, float) or row["radius_m"] != RADIUS_M:
        raise ValueError("Unsupported radius")
    token = row["task_token"]
    if not isinstance(token, str) or re.fullmatch("tok_[0-9a-f]{20}", token) is None:
        raise ValueError("Invalid opaque identifier")
    if row["offer_id"] != f"offer_{owner}_{token}_e{row['offer_epoch']}":
        raise ValueError("Inconsistent offer identity")
    r = point([row["reported_x"], row["reported_y"]])
    if not isinstance(row["certificate_payload"], str):
        raise ValueError("Serialized one-label payload required")
    try:
        labels = json.loads(row["certificate_payload"])
    except (ValueError, TypeError) as exc:
        raise ValueError("Invalid JSON label payload") from exc
    if (
        not isinstance(labels, list)
        or len(labels) != 1
        or labels[0] not in [f"g_{i:02d}" for i in range(25)]
    ):
        raise ValueError("One valid public candidate label required")
    return r, int(labels[0][2:])


class SourceHintDecoder:
    """Estimate a planning location from an authorised report and its offset index."""

    def __init__(self):
        raw = TABLE.read_bytes()
        if hashlib.sha256(raw).hexdigest() != TABLE_SHA:
            raise ValueError("Frozen public decoder table hash mismatch")
        analysis_raw = ANALYSIS.read_bytes()
        if hashlib.sha256(analysis_raw).hexdigest() != ANALYSIS_SHA:
            raise ValueError("Frozen public mechanism analysis hash mismatch")
        table, analysis = json.loads(raw), json.loads(analysis_raw)
        self._offset = tuple(tuple(x) for x in table["offsets"]["nominal_bayes"])
        self._rms = tuple(analysis["conditional_rms_m"]["nominal_bayes"])
        self._radius = tuple(analysis["conservative_radius_m"]["nominal_bayes"])
        if len(self._offset) != 25 or len(self._rms) != 25 or len(self._radius) != 25:
            raise ValueError("Twenty-five-label mechanism required")

    def decode(self, row):
        r, j = validate_authorized(row)
        u = self._offset[j]
        return {
            "planning_x": r[0] + u[0],
            "planning_y": r[1] + u[1],
            "method": "nominal_bayes",
            "protocol": OFFER_PROTOCOL,
            "label": j,
            "conditional_model_rms_m": self._rms[j],
            "conservative_model_radius_m": self._radius[j],
            "uncertainty_scope": "public_release_channel_not_true_entrance_or_DP",
        }
