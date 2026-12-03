"""Last-in marginal contributions and transfers at the fixed grand-coalition cost."""

from collections.abc import Mapping
import math

TOL = 1e-6
POLICY = "cond_vbq_current_loo"


def required_masks(carriers):
    """Return singleton masks first, followed by the complements in carrier order."""
    ids = tuple(carriers)
    if len(ids) < 3 or len(set(ids)) != len(ids):
        raise ValueError("Expected at least three distinct carriers")
    singleton = tuple(1 << i for i in range(len(ids)))
    full = (1 << len(ids)) - 1
    return singleton + tuple(full ^ mask for mask in singleton)


def _cost(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"Invalid cost: {value!r}")
    return float(value)


def _inputs(ledger, proper_costs):
    ids = tuple(ledger["carriers"])
    masks = required_masks(ids)
    if set(ids) != set(ledger["c"]) or set(ids) != set(ledger["d"]):
        raise ValueError("Execution and self-service costs must name the frozen carriers")
    if not isinstance(proper_costs, Mapping):
        raise TypeError("Expected a mask-to-cost mapping")
    parsed = {int(mask): _cost(cost) for mask, cost in proper_costs.items()}
    if len(parsed) != len(proper_costs) or not set(masks) <= parsed.keys():
        raise ValueError("Duplicate mask aliases or missing singleton/LOO cost")
    # Larger archived games may be passed for replay. Only these 2N masks are consumed.
    b = {carrier: parsed[1 << i] for i, carrier in enumerate(ids)}
    c = {carrier: _cost(ledger["c"][carrier]) for carrier in ids}
    d = {carrier: _cost(ledger["d"][carrier]) for carrier in ids}
    actual = math.fsum(c.values())
    if abs(_cost(ledger["A_actual_grand_budget"]) - actual) > TOL:
        raise ValueError("Execution costs do not agree with the saved grand budget")
    return ids, masks, parsed, b, c, d, actual


def settle(ledger, proper_costs):
    """Apply allocate27's LOO formula without enumerating unrelated proper masks."""
    ids, masks, costs, b, c, d, actual = _inputs(ledger, proper_costs)
    n = len(ids)
    G = math.fsum(b.values()) - actual
    opportunities = {
        carrier: math.fsum(b[member] for member in ids if member != carrier) - costs[mask]
        for carrier, mask in zip(ids, masks[n:], strict=True)
    }
    # Keep allocate27's arithmetic order and its two failure statuses.
    raw_marginal = {carrier: G - opportunities[carrier] for carrier in ids}
    clipped = {carrier: max(0.0, raw_marginal[carrier]) for carrier in ids}
    denominator = math.fsum(clipped.values())
    result = dict(
        case=ledger.get("case_id"),
        policy=POLICY,
        carriers=list(ids),
        A=actual,
        G=G,
        b=b,
        c=c,
        d=d,
        required_coalition_costs={str(mask): costs[mask] for mask in masks},
        loo_marginal=raw_marginal,
        loo_positive_weight=clipped,
        loo_weight_sum=denominator,
        exit_test_scope="leave_one_out_coalitions",
        status="ok",
        metrics=None,
        net_cost=None,
    )
    if G < -TOL:
        result["status"] = "IR_budget_infeasible"
    elif denominator <= TOL:
        result["status"] = "undefined_LOO"
    if result["status"] != "ok":
        return result

    reward = {carrier: G * clipped[carrier] / denominator for carrier in ids}
    net_cost = {carrier: b[carrier] - reward[carrier] for carrier in ids}
    transfer = {carrier: c[carrier] - net_cost[carrier] for carrier in ids}
    total_saving = {carrier: d[carrier] - net_cost[carrier] for carrier in ids}
    carrier_rows = []
    for carrier in ids:
        burden = max(0.0, c[carrier] - b[carrier])
        carrier_rows.append(
            dict(
                carrier=carrier,
                original_solo_cost=d[carrier],
                legal_solo_cost=b[carrier],
                actual_delivery_cost=c[carrier],
                self_improvement=d[carrier] - b[carrier],
                cooperation_reward=reward[carrier],
                total_saving=total_saving[carrier],
                net_transfer_received=transfer[carrier],
                net_settlement_cost=net_cost[carrier],
                extra_burden=burden,
                cost_covered=burden <= TOL or transfer[carrier] + TOL >= burden,
                IR_b=reward[carrier] >= -TOL,
                IR_d=total_saving[carrier] >= -TOL,
                cooperation_saving_rate=reward[carrier] / b[carrier] if b[carrier] > 0 else None,
                original_saving_rate=total_saving[carrier] / d[carrier] if d[carrier] > 0 else None,
            )
        )
    exits = []
    for carrier, mask in zip(ids, masks[n:], strict=True):
        members = [member for member in ids if member != carrier]
        received = math.fsum(reward[member] for member in members)
        exits.append(
            dict(
                mask=mask,
                excluded_carrier=carrier,
                members=members,
                opportunity=opportunities[carrier],
                received=received,
                exit_gain=opportunities[carrier] - received,
            )
        )

    budget_residual = math.fsum(reward.values()) - G
    transfer_residual = math.fsum(transfer.values())
    net_cost_residual = math.fsum(net_cost.values()) - actual
    max_exit_gain = max(0.0, *(row["exit_gain"] for row in exits))
    metrics = dict(
        budget_residual=budget_residual,
        transfer_residual=transfer_residual,
        net_cost_residual=net_cost_residual,
        budget_balanced=abs(budget_residual) <= TOL and abs(transfer_residual) <= TOL,
        IR_b=all(row["IR_b"] for row in carrier_rows),
        IR_d=all(row["IR_d"] for row in carrier_rows),
        cost_coverage_all=all(row["cost_covered"] for row in carrier_rows),
        max_exit_gain=max_exit_gain,
        violating_loo_coalitions=sum(row["exit_gain"] > TOL for row in exits),
        tested_loo_groups_no_exit_gain=max_exit_gain <= TOL,
    )
    metrics["participation_and_balance_pass"] = all(
        metrics[k] for k in ("budget_balanced", "IR_b", "IR_d", "cost_coverage_all")
    )
    result.update(
        cooperation_reward=reward,
        net_cost=net_cost,
        net_transfer=transfer,
        total_saving=total_saving,
        carrier_rows=carrier_rows,
        loo_exit_rows=exits,
        metrics=metrics,
    )
    return result


def _close(actual, expected):
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=TOL):
        raise ValueError(f"Settlement identity differs: {actual!r} vs {expected!r}")


def verify(ledger, proper_costs, result):
    """Check saved economics using direct cost-space identities and a full field replay."""
    ids, masks, costs, b, c, d, actual = _inputs(ledger, proper_costs)
    assert settle(ledger, proper_costs) == result, "Saved LOO fields differ from replay"
    G = math.fsum(b.values()) - actual
    _close(result["G"], G)
    # Work directly with cost savings of adding the missing carrier.
    weights = [
        max(0.0, b[carrier] + costs[mask] - actual)
        for carrier, mask in zip(ids, masks[len(ids) :], strict=True)
    ]
    weight_total = math.fsum(weights)
    for carrier, weight in zip(ids, weights, strict=True):
        _close(result["loo_positive_weight"][carrier], weight)
    if result["status"] != "ok":
        expected = "IR_budget_infeasible" if G < -TOL else "undefined_LOO"
        assert (
            result["status"] == expected
            and result["metrics"] is None
            and result["net_cost"] is None
        )
        if expected == "undefined_LOO":
            assert weight_total <= TOL * (len(ids) + 1)
        return True
    y = result["net_cost"]
    # The subtraction order can lose digits when normalized weights approach
    # zero. Verify exact per-carrier rewards by replay above and check the
    # direct formula's cross-multiplied identity at the money tolerance.
    for carrier, weight, exit_row in zip(ids, weights, result["loo_exit_rows"], strict=True):
        reward = result["cooperation_reward"][carrier]
        _close(reward, result["loo_positive_weight"][carrier] * G / result["loo_weight_sum"])
        scaled_difference = reward * weight_total - G * weight
        if abs(scaled_difference) > TOL * max(1.0, abs(G), weight_total) * len(ids):
            raise ValueError("Independent cost-space LOO reward identity differs")
        _close(y[carrier], b[carrier] - reward)
        _close(result["net_transfer"][carrier], c[carrier] - y[carrier])
        _close(result["total_saving"][carrier], d[carrier] - y[carrier])
        members = [member for member in ids if member != carrier]
        assert exit_row["members"] == members and exit_row["excluded_carrier"] == carrier
        _close(
            exit_row["exit_gain"],
            math.fsum(y[member] for member in members) - costs[exit_row["mask"]],
        )
    _close(math.fsum(y.values()), actual)
    _close(math.fsum(result["net_transfer"].values()), 0.0)
    return True
