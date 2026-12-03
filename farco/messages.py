"""JSON message schemas for the coordinator and carriers."""

import json
import math

NORMAL_FIELDS = {
    "bid_id",
    "executor",
    "covered_tokens",
    "owner_set",
    "quoted_cost_m",
    "courier_units",
    "communication_payload_units",
    "route_feasible",
    "continuous_route_feasible",
}
BUNDLE_FIELDS = {
    "bundle_id",
    "covered_tokens",
    "quoted_cost_m",
    "courier_units_by_carrier",
    "communication_payload_units",
    "route_feasible",
    "continuous_route_feasible",
}
FORBIDDEN = {
    "xy",
    "planning_xy",
    "true_xy",
    "coarse_xy",
    "depot_xy",
    "node_coordinates",
    "planned_route_tokens",
    "routes",
    "distance_matrix",
    "private_tasks_by_carrier",
    "evaluation_tasks",
    "scenario",
    "own_private_tasks",
    "foreign_public_offers",
    "component_bids",
    "view",
}


def exact(value, fields):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError("message field allowlist violated")


def scalar(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("finite scalar required")


def ids(value):
    if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
        raise ValueError("string identifiers required")
    if len(value) != len(set(value)):
        raise ValueError("duplicate identifiers")


def scan(value):
    if isinstance(value, dict):
        if FORBIDDEN.intersection(value):
            raise ValueError("private field forbidden on coordinator channel")
        for key, val in value.items():
            if not isinstance(key, str):
                raise ValueError("string mapping key required")
            scan(val)
    elif isinstance(value, (list, tuple)):
        for item in value:
            scan(item)
    elif isinstance(value, float):
        scalar(value)
    elif value is not None and not isinstance(value, (str, int, bool)):
        raise ValueError("JSON value required")


def normal(value):
    exact(value, NORMAL_FIELDS)
    ids(value["covered_tokens"])
    ids(value["owner_set"])
    scalar(value["quoted_cost_m"])
    scalar(value["communication_payload_units"])
    if not isinstance(value["bid_id"], str) or not isinstance(value["executor"], str):
        raise ValueError("route identifiers required")
    if type(value["courier_units"]) is not int or value["courier_units"] < 0:
        raise ValueError("resource units required")
    if (
        type(value["route_feasible"]) is not bool
        or type(value["continuous_route_feasible"]) is not bool
    ):
        raise ValueError("feasibility flags required")


def bundle(value):
    exact(value, BUNDLE_FIELDS)
    ids(value["covered_tokens"])
    scalar(value["quoted_cost_m"])
    scalar(value["communication_payload_units"])
    if not isinstance(value["bundle_id"], str):
        raise ValueError("bundle identifier required")
    if not isinstance(value["courier_units_by_carrier"], dict) or any(
        type(v) is not int or v < 0 for v in value["courier_units_by_carrier"].values()
    ):
        raise ValueError("resource vector required")


def master(op, value):
    extra = {"time_limit_sec", "fallback_ids"} if op != "lp" else set()
    fields = {"normal", "all_task_tokens", "resource_limits"} | extra
    if op == "atomic":
        fields.add("bundles")
    exact(value, fields)
    for row in value["normal"]:
        normal(row)
    if op == "atomic":
        for row in value["bundles"]:
            bundle(row)
    ids(value["all_task_tokens"])
    if not isinstance(value["resource_limits"], dict) or any(
        type(v) is not int or v <= 0 for v in value["resource_limits"].values()
    ):
        raise ValueError("positive resource limits required")
    if op != "lp":
        ids(value["fallback_ids"])
        scalar(value["time_limit_sec"])


def command(op, value):
    scan(value)
    if op in ("milp", "lp", "atomic"):
        master(op, value)
    elif op == "suffix":
        exact(
            value,
            {
                "normal",
                "all_task_tokens",
                "resource_limits",
                "fallback_ids",
                "selected_ids",
                "objective_value",
                "deadline",
                "capacity",
            },
        )
        master(
            "milp",
            {k: value[k] for k in ("normal", "all_task_tokens", "resource_limits", "fallback_ids")}
            | {"time_limit_sec": 10.0},
        )
        ids(value["selected_ids"])
        scalar(value["objective_value"])
        scalar(value["deadline"])
        if type(value["capacity"]) is not int or value["capacity"] <= 0:
            raise ValueError("capacity required")
    elif op in ("hello", "stop", "test_read_denial"):
        exact(value, ())
    else:
        raise ValueError("unknown command")


def rpc_request(op, value):
    scan(value)
    if op == "catalog":
        exact(value, ())
    elif op in ("shortlist", "insert"):
        exact(value, {"tokens"})
        ids(value["tokens"])
    elif op == "cheap":
        exact(value, {"rows"})
        for row in value["rows"]:
            exact(row, {"token", "proxy_m"})
            if not isinstance(row["token"], str):
                raise ValueError("token required")
            scalar(row["proxy_m"])
    elif op == "quote":
        exact(value, {"tokens", "reference"})
        ids(value["tokens"])
        if value["reference"] not in ("entry", "U"):
            raise ValueError("unknown reference")
    elif op == "activate":
        exact(value, {"route_ids", "reference"})
        ids(value["route_ids"])
        if value["reference"] != "U":
            raise ValueError("unknown reference")
    elif op == "register_bundle":
        exact(value, {"summary", "route_ids"})
        bundle(value["summary"])
        ids(value["route_ids"])
    elif op == "checkpoint":
        exact(
            value,
            {
                "phase",
                "selection",
                "fallback",
                "selected_ids",
                "objective_value",
                "nominations",
                "proposals",
                "audit",
            },
        )
        ids(value["selected_ids"])
        scalar(value["objective_value"])
        if value["phase"] not in ("U", "batch_1", "batch_2"):
            raise ValueError("unknown phase")
    else:
        raise ValueError("unknown RPC")


def rpc_response(op, value):
    scan(value)
    if op in ("catalog", "activate"):
        exact(value, {"tokens", "assigned_tokens", "version"})
        ids(value["tokens"])
        ids(value["assigned_tokens"])
        if not isinstance(value["version"], str) or len(value["version"]) != 64:
            raise ValueError("opaque version required")
    elif op == "shortlist":
        rpc_request("cheap", value)
    elif op == "cheap":
        exact(value, {"rows"})
        for row in value["rows"]:
            exact(row, {"tokens", "removal_m", "cheap_gain_m"})
            ids(row["tokens"])
            scalar(row["removal_m"])
            scalar(row["cheap_gain_m"])
    elif op == "insert":
        exact(value, {"feasible", "incremental_m"})
        if type(value["feasible"]) is not bool:
            raise ValueError("feasibility required")
        if value["feasible"]:
            scalar(value["incremental_m"])
        elif value["incremental_m"] is not None:
            raise ValueError("infeasible insertion must have no price")
    elif op == "quote":
        exact(value, {"bids", "problem_key", "cold_cache_hit"})
        for row in value["bids"]:
            normal(row)
        if value["problem_key"] is not None and (
            not isinstance(value["problem_key"], str) or len(value["problem_key"]) != 64
        ):
            raise ValueError("opaque quote key required")
        if type(value["cold_cache_hit"]) is not bool:
            raise ValueError("cache flag required")
    elif op in ("register_bundle", "checkpoint"):
        exact(value, {"ok"})
        if value["ok"] is not True:
            raise ValueError("acknowledgement required")
    else:
        raise ValueError("unknown RPC response")


def dumps(value):
    scan(value)
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
