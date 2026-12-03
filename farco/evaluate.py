"""Evaluate a sealed plan at held-out stop locations in a separate, post-routing process."""

from collections import Counter
import json
import math

from farco.files import DATA, file_sha256, gzip_bytes, read_json, save_json


def evaluate(case, work):
    seal = read_json(work / "route_seal.json")
    if file_sha256(work / "routes.json") != seal["routes_sha256"]:
        raise ValueError("Route signature mismatch")
    plan = read_json(work / "routes.json")
    family = case["master_family_id"]
    expected = read_json(DATA / "index.json")["evaluation_parents"][family]["sha256"]
    xy = json.loads(gzip_bytes(DATA / "evaluation" / (family + ".json.gz"), expected))
    context = read_json(work / "inputs/contexts" / (case["case_id"] + ".json"))
    covered = Counter()
    lengths = []
    for route in plan["routes"]:
        order = route["task_order"]
        depot = context["depots"][route["carrier"]]
        points = [depot, *(xy[t] for t in order), depot]
        lengths.append(math.fsum(math.dist(a, b) for a, b in zip(points, points[1:])))
        covered.update(order)
    if covered != Counter(context["owners"].keys()):
        raise ValueError("Unexpected route coverage")
    save_json(
        work / "evaluation.json",
        dict(
            case_id=case["case_id"],
            routes_sha256=seal["routes_sha256"],
            evaluation_source="stop-based locations, fixed routes",
            evaluated_distance_m=math.fsum(lengths),
            route_valid=True,
            missing=0,
            duplicates=0,
            evaluated_routes=len(lengths),
        ),
    )
