"""Price and check the paper's fixed-permission coalition menus, then settle the sealed plan."""

import csv
import math
import time

from farco.files import file_sha256, read_json, save_json
from farco.runtime import route_job
from farco.files import check_inputs


def settle_case(case, work):
    check_inputs(case, work)
    from farco import certificate, coalition, ledger, loo, offer_menu, settlement, pool_start
    from farco.kernels.quote_workers import EngineeringQualityChainPool
    from farco import process_accounting

    process_accounting.apply_environment()

    seal = read_json(work / "route_seal.json")
    if (
        file_sha256(work / "ledger.json") != seal["ledger_sha256"]
        or file_sha256(work / "routes.json") != seal["routes_sha256"]
    ):
        raise ValueError("The signed-off route or ledger changed.")
    ledger.FORMAL = work
    data = read_json(work / "ledger.json")
    from farco import coalition_master as master

    job = route_job(case, work)
    folder = work / "coalitions"
    folder.mkdir()
    menu = folder / "saved_menu.json"
    save_json(menu, offer_menu.saved_columns(job, data))
    prepared = coalition.prepare(job, work / "ledger.json", menu)
    carriers = data["carriers"]
    required = (
        range(1, (1 << len(carriers)) - 1) if len(carriers) == 5 else loo.required_masks(carriers)
    )
    masks = sorted(required, key=lambda m: (m.bit_count(), m))
    costs, certified_solo, offered_solo = {}, {}, {}
    with EngineeringQualityChainPool(4) as pool:
        if len(carriers) in (10, 15):
            pool_start.bootstrap_pool(pool, folder)
        for mask in masks:
            world = folder / f"mask_{mask:05d}"
            world.mkdir()
            members = [c for i, c in enumerate(carriers) if mask & (1 << i)]
            save_json(world / "BEGIN.json", {"mask": mask, "members": members})
            started = time.monotonic()
            try:
                row = coalition.coalition(
                    prepared, mask, members, world, pool, master, offered_solo
                )
                save_json(world / "STATUS.json", row)
                if row["status"] != "certified":
                    raise RuntimeError(f"Uncertified coalition: {row['failure_reason']}")
                certifier = certificate.independent_optimum
                if case["case_id"] == "N15_F06_m400" and mask == 32511:
                    # Verify this large menu with the recorded LP dual certificate when it is tight.
                    from farco.dual_certificate import dual_bound

                    def certifier(columns, required_tasks, limits):
                        try:
                            dual = dual_bound(columns, required_tasks, limits, row["selected_ids"])
                        except ValueError:
                            return certificate.independent_optimum(columns, required_tasks, limits)
                        save_json(world / "DUAL.json", dual)
                        return float(dual["upper"]), 0

                proof = certificate.verify_world(prepared, world, row, certified_solo, certifier)
                save_json(world / "CERTIFICATE.json", proof)
                costs[mask] = row["cost"]
            except Exception as exc:
                save_json(
                    world / "FAILURE.json",
                    {
                        "error": repr(exc),
                        "completed_masks": sorted(costs),
                        "elapsed_sec": time.monotonic() - started,
                    },
                )
                raise
            print(f"Certified coalition {len(costs)}/{len(masks)}", flush=True)
    policy, result = settlement.settle(data, costs)
    if policy == "original_loo":
        loo.verify(data, costs, result)
    if result["status"] == "ok":
        settlement.verify_payments(result)
    record = dict(
        case_id=case["case_id"],
        rule=policy,
        route_seal=seal,
        certified_coalitions=len(costs),
        coalition_costs={str(k): v for k, v in costs.items()},
        settlement=result,
    )
    if result["status"] == "ok" and len(carriers) == 5:
        # The paper also inspects all nonempty proper coalitions for five carriers.
        net = result["net_cost"]
        record["all_proper_coalition_exit_gain"] = {
            str(mask): math.fsum(net[c] for i, c in enumerate(carriers) if mask & (1 << i)) - v
            for mask, v in costs.items()
        }
    save_json(work / "settlement.json", record)
    if result["status"] == "ok":
        rows = result["carrier_rows"]
        with (work / "carriers.csv").open("x", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    assert file_sha256(work / "routes.json") == seal["routes_sha256"]
    print("Settlement", result["status"], policy, flush=True)
