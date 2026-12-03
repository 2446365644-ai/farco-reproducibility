"""Recompute the published accounting independently of live, time-limited routing."""

import gzip
import json
from collections import Counter

from farco.files import ROOT
from farco import loo, settlement


def replay_settlements(case_id=None):
    with gzip.open(ROOT / "reference/settlement-inputs.json.gz", "rt", encoding="utf8") as stream:
        records = json.load(stream)
    if case_id and case_id not in records:
        raise ValueError("Unknown reference case identifier")
    cases = [case_id] if case_id else sorted(records)
    counts = Counter()
    for key in cases:
        record = records[key]
        rule, out = settlement.settle(record["ledger"], record["coalition_costs"])
        if rule == "original_loo":
            loo.verify(record["ledger"], record["coalition_costs"], out)
        settlement.verify_payments(out)
        assert rule == record["expected_rule"]
        for i in out["carriers"]:
            loo._close(out["net_cost"][i], record["expected_net_cost"][i])
            loo._close(out["net_transfer"][i], record["expected_transfer"][i])
        counts["settled"] += 1
        counts["budget_balanced"] += int(out["metrics"]["budget_balanced"])
        counts["cost_covered"] += int(out["metrics"]["cost_coverage_all"])
        counts["individually_rational"] += int(out["metrics"]["IR_b"])
        counts["with_profitable_tested_deviation"] += int(
            not out["metrics"]["tested_loo_groups_no_exit_gain"]
        )
        counts["equal_fallback"] += int(rule == settlement.FALLBACK)
        if case_id:
            print(json.dumps(out, indent=2))
    if not case_id:
        assert (
            counts["settled"],
            counts["with_profitable_tested_deviation"],
            counts["equal_fallback"],
        ) == (240, 50, 1)
    print(json.dumps(dict(counts), indent=2))
