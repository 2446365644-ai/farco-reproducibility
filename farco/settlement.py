"""Paper settlement policy, including the equal-savings fallback and direct economic checks."""

import math
from farco import loo

FALLBACK = "equal_savings_zero_loo_weight"
ACCOUNTING_CHECKS = ("budget_balanced", "IR_b", "IR_d", "cost_coverage_all")


def settle(ledger, costs):
    """Use the original LOO payment when defined and share nonnegative savings otherwise."""
    result = loo.settle(ledger, costs)
    if result["status"] != "undefined_LOO" or result["G"] < 0:
        return "original_loo", result

    ids = result["carriers"]
    b, c, d = (result[field] for field in ("b", "c", "d"))
    reward = result["G"] / len(ids)
    net = {i: b[i] - reward for i in ids}
    transfer = {i: c[i] - net[i] for i in ids}
    total_saving = {i: d[i] - net[i] for i in ids}
    carrier_rows, exits = [], []
    for position, i in enumerate(ids):
        burden = max(0.0, c[i] - b[i])
        carrier_rows.append(
            dict(
                carrier=i,
                original_solo_cost=d[i],
                legal_solo_cost=b[i],
                actual_delivery_cost=c[i],
                self_improvement=d[i] - b[i],
                cooperation_reward=reward,
                total_saving=total_saving[i],
                net_transfer_received=transfer[i],
                net_settlement_cost=net[i],
                extra_burden=burden,
                cost_covered=burden <= loo.TOL or transfer[i] + loo.TOL >= burden,
                IR_b=reward >= -loo.TOL,
                IR_d=total_saving[i] >= -loo.TOL,
                cooperation_saving_rate=reward / b[i] if b[i] > 0 else None,
                original_saving_rate=total_saving[i] / d[i] if d[i] > 0 else None,
            )
        )
        mask = ((1 << len(ids)) - 1) ^ (1 << position)
        members = [j for j in ids if j != i]
        exit_cost = result["required_coalition_costs"][str(mask)]
        opportunity = math.fsum(b[j] for j in members) - exit_cost
        received = math.fsum(reward for _ in members)
        exits.append(
            dict(
                mask=mask,
                excluded_carrier=i,
                members=members,
                opportunity=opportunity,
                received=received,
                exit_gain=opportunity - received,
            )
        )

    max_exit_gain = max(0.0, *(row["exit_gain"] for row in exits))
    budget_residual = math.fsum(reward for _ in ids) - result["G"]
    transfer_residual = math.fsum(transfer.values())
    metrics = dict(
        budget_residual=budget_residual,
        transfer_residual=transfer_residual,
        net_cost_residual=math.fsum(net.values()) - result["A"],
        budget_balanced=abs(budget_residual) <= loo.TOL and abs(transfer_residual) <= loo.TOL,
        IR_b=all(row["IR_b"] for row in carrier_rows),
        IR_d=all(row["IR_d"] for row in carrier_rows),
        cost_coverage_all=all(row["cost_covered"] for row in carrier_rows),
        max_exit_gain=max_exit_gain,
        violating_loo_coalitions=sum(row["exit_gain"] > loo.TOL for row in exits),
        tested_loo_groups_no_exit_gain=max_exit_gain <= loo.TOL,
    )
    metrics["participation_and_balance_pass"] = all(metrics[key] for key in ACCOUNTING_CHECKS)
    result.update(
        policy="cond_vbq_loo_with_equal_savings_fallback",
        status="ok",
        cooperation_reward=dict.fromkeys(ids, reward),
        net_cost=net,
        net_transfer=transfer,
        total_saving=total_saving,
        carrier_rows=carrier_rows,
        loo_exit_rows=exits,
        metrics=metrics,
    )
    return FALLBACK, result


def verify_payments(result):
    """Verify payments and exits directly in net cost space."""
    ids = result["carriers"]
    net = result["net_cost"]
    metrics = result["metrics"]
    loo._close(math.fsum(net.values()), result["A"])
    loo._close(math.fsum(result["net_transfer"].values()), 0.0)
    loo._close(math.fsum(result["cooperation_reward"].values()), result["G"])
    assert [row["carrier"] for row in result["carrier_rows"]] == ids
    for row in result["carrier_rows"]:
        i = row["carrier"]
        b, c, d = (result[field][i] for field in ("b", "c", "d"))
        reward, transfer, total = (
            result[field][i] for field in ("cooperation_reward", "net_transfer", "total_saving")
        )
        for actual, expected in (
            (reward, b - net[i]),
            (transfer, c - net[i]),
            (total, d - net[i]),
            (row["cooperation_reward"], reward),
            (row["net_transfer_received"], transfer),
            (row["total_saving"], total),
            (row["net_settlement_cost"], net[i]),
        ):
            loo._close(actual, expected)
        assert row["IR_b"] and net[i] <= b + loo.TOL
        assert row["IR_d"] and net[i] <= d + loo.TOL
        assert row["cost_covered"] and (c - b <= loo.TOL or transfer + loo.TOL >= c - b)

    gains = []
    assert [row["excluded_carrier"] for row in result["loo_exit_rows"]] == ids
    for mask, row in zip(loo.required_masks(ids)[len(ids) :], result["loo_exit_rows"], strict=True):
        assert row["mask"] == mask
        members = [i for i in ids if i != row["excluded_carrier"]]
        assert row["members"] == members
        gain = math.fsum(net[i] for i in members) - result["required_coalition_costs"][str(mask)]
        loo._close(row["exit_gain"], gain)
        gains.append(gain)
    worst = max(0.0, *gains)
    loo._close(metrics["max_exit_gain"], worst)
    assert metrics["violating_loo_coalitions"] == sum(gain > loo.TOL for gain in gains)
    assert metrics["tested_loo_groups_no_exit_gain"] == (worst <= loo.TOL)
    assert metrics["participation_and_balance_pass"] and all(
        metrics[key] for key in ACCOUNTING_CHECKS
    )
