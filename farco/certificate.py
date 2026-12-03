"""Independent exact-cover certificate and replay of every accepted carrier quote."""

from collections import Counter, defaultdict
from decimal import Decimal
from functools import lru_cache
import math
import pickle
from farco.coalition import (
    bridge,
    read,
    sha,
    restrict,
    attest,
    verify_quote,
    normal_column,
    LocalFrozen,
)


def _choice_components(column_masks, choices, size):
    # Join equivalent exact-cover rows whenever a column contains both.
    parents = list(range(size))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for bits in column_masks:
        first = (bits & -bits).bit_length() - 1
        rest = bits ^ (1 << first)
        while rest:
            low = rest & -rest
            parents[root(low.bit_length() - 1)] = root(first)
            rest ^= low
    for _, mask in choices:
        first = (mask & -mask).bit_length() - 1
        rest = mask ^ (1 << first)
        while rest:
            low = rest & -rest
            parents[root(low.bit_length() - 1)] = root(first)
            rest ^= low
    component = defaultdict(int)
    for i in range(size):
        component[root(i)] |= 1 << i
    return tuple(component.values())


def independent_optimum(columns, required, limits):
    """Independently enumerate the same finite menu after exact row reduction.

    First prove the resource-relaxed value on independent token components. If
    one minimum solution meets every courier limit, its value is also exact
    with resources. Otherwise join components coupled by a possibly binding
    resource and rerun enumeration with the original resource capacities.
    """
    resources = tuple(sorted(limits))
    capacities = tuple(limits[c] for c in resources)
    original_rows = {t: [] for t in required}
    uses_and_costs = []
    for i, column in enumerate(columns):
        assert set(column["resources"]) <= set(limits)
        assert column["tokens"] and len(column["tokens"]) == len(set(column["tokens"]))
        for token in column["tokens"]:
            original_rows[token].append(i)
        uses_and_costs.append(
            (tuple(column["resources"].get(c, 0) for c in resources), Decimal(str(column["cost"])))
        )
    # Exact-cover equalities with the same incident columns are identical.
    incidence = sorted(
        {tuple(row) for row in original_rows.values()}, key=lambda row: (len(row), row)
    )
    assert incidence and incidence[0]
    column_masks = [0] * len(columns)
    for i, row in enumerate(incidence):
        for j in row:
            column_masks[j] |= 1 << i
    assert all(column_masks)
    zero = (0,) * len(capacities)
    infinity = Decimal("Infinity")

    def options(bits, remaining):
        pivot = (bits & -bits).bit_length() - 1
        for j in incidence[pivot]:
            cover = column_masks[j]
            if cover & bits == cover:
                uses, cost = uses_and_costs[j]
                if remaining is None or all(use <= cap for use, cap in zip(uses, remaining)):
                    yield cover, uses, cost

    @lru_cache(maxsize=None)
    def relaxed(bits):
        if not bits:
            return Decimal(0), zero
        best = (infinity, zero)
        for cover, uses, cost in options(bits, None):
            value, consumed = relaxed(bits ^ cover)
            candidate = cost + value, tuple(a + b for a, b in zip(uses, consumed))
            if candidate < best:
                best = candidate
        return best

    components = _choice_components(column_masks, (), len(incidence))
    relaxed_results = [relaxed(component) for component in components]
    relaxed_count = relaxed.cache_info().currsize
    if all(sum(uses[k] for _, uses in relaxed_results) <= cap for k, cap in enumerate(capacities)):
        return float(sum(cost for cost, _ in relaxed_results)), relaxed_count
    relaxed.cache_clear()

    active = []
    for k, cap in enumerate(capacities):
        relevant = [
            (mask, uses[k]) for mask, (uses, _) in zip(column_masks, uses_and_costs) if uses[k]
        ]
        if sum(uses for _, uses in relevant) > cap:
            support = 0
            for mask, _ in relevant:
                support |= mask
            active.append((k, support))
    linked = _choice_components(column_masks, active, len(incidence))

    @lru_cache(maxsize=None)
    def constrained(bits, remaining):
        if not bits:
            return Decimal(0)
        best = infinity
        for cover, uses, cost in options(bits, remaining):
            after = tuple(a - b for a, b in zip(remaining, uses))
            best = min(best, cost + constrained(bits ^ cover, after))
        return best

    value = sum(constrained(component, capacities) for component in linked)
    return float(value), relaxed_count + constrained.cache_info().currsize


def verify_world(prepared, folder, row, solo, cost_verifier=independent_optimum):
    members, mask = row["members"], row["mask"]
    _, frozen, expected_views = restrict(prepared, members)
    permission = read(folder / "PERMISSIONS.json")
    assert sha(folder / "PERMISSIONS.json") == row["permission_sha256"]
    assert permission["members"] == members and permission["views"] == expected_views
    assert permission["new_disclosures"] == 0 and not permission["evaluation_geometry_access"]
    nominated = read(folder / "NOMINATION.json")["assigned"]
    assert Counter(t for ts in nominated.values() for t in ts) == Counter(frozen.owners.keys())
    local = {c: LocalFrozen(c, frozen) for c in members}
    expected_columns = {
        col["id"]: col for col in prepared.saved["columns"] if set(col["support"]) <= set(members)
    }
    fallback = [k for c in members for k in prepared.saved["fallback_ids"][c]]
    if len(members) > 1:
        fallback = [col["id"] for c in members for col in solo[c]]
        expected_columns.update((col["id"], col) for c in members for col in solo[c])
    private = {}
    count = 0
    for c, tokens in nominated.items():
        q = read(folder / f"quote_{c}.json")
        if not tokens:
            assert q["status"] == "empty_assignment"
            continue
        qp = folder / f"quote_{c}_PRIVATE.pkl"
        private[qp.name] = sha(qp)
        with qp.open("rb") as inp:
            data = pickle.load(inp)
        for phase, bids in (("native_seed", data["seed"]), ("native_V", data["record"]["bids"])):
            for i, bid in enumerate(bids):
                key = f"fresh:{mask:02d}:{c}:{phase}:{i:02d}"
                expected_columns[key] = normal_column(bid, key, frozen.owners, phase)
        attestation = verify_quote(data["record"], data["record"]["bids"], local[c], set(tokens))
        assert all(q[k] == value for k, value in attestation.items())
        bridge.same_cost(attest(data["seed"], local[c], set(tokens)), q["seed_cost"])
        count += 1
    assert count == row["local_quote_count"] and 4 * count == row["fresh_chains"]

    menu_path = folder / "MENU.json"
    menu = read(menu_path)
    assert sha(menu_path) == row["menu_sha256"]
    assert len(menu["columns"]) == len(expected_columns)
    assert {col["id"]: col for col in menu["columns"]} == expected_columns
    assert menu["fallback"] == fallback and set(menu["required"]) == set(frozen.owners)
    assert set(menu["limits"]) == set(members)
    master_path = folder / "MASTER.json"
    master = read(master_path)
    assert sha(master_path) == row["master_sha256"]
    assert (
        master["solver_status"] == 0
        and master["menu_optimality_certified"]
        and not master["timeout"]
    )
    assert master["public_validation"]["route_valid"] and master["failure_reason"] is None
    optimum, states = cost_verifier(menu["columns"], set(menu["required"]), menu["limits"])
    bridge.same_cost(optimum, row["cost"])
    bridge.same_cost(optimum, master["planning_cost"])
    chosen = [expected_columns[k] for k in row["selected_ids"]]
    assert row["selected_ids"] == master["selected_ids"]
    assert Counter(t for col in chosen for t in col["tokens"]) == Counter(menu["required"])
    used = Counter()
    for col in chosen:
        used.update(col["resources"])
    assert all(used[c] <= menu["limits"][c] for c in members)
    bridge.same_cost(optimum, math.fsum(col["cost"] for col in chosen))
    if len(members) == 1:
        solo[members[0]] = chosen
    return dict(
        mask=mask,
        states=states,
        quotes=count,
        master_sha256=row["master_sha256"],
        menu_sha256=row["menu_sha256"],
        permissions_sha256=row["permission_sha256"],
        private_witnesses_sha256=private,
        checkpoint_sha256=sha(folder / "STATUS.json"),
    )
