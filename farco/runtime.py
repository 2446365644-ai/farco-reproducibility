"""Run and seal a routing condition before cost allocation or independent evaluation."""

from farco.files import check_inputs, file_sha256, save_json


def route(case, work):
    from farco import authorized_views as views, coordination
    from farco.process_accounting import apply_environment

    check_inputs(case, work)
    apply_environment()
    case_id = case["case_id"]
    folder = work / "routing"
    session, adapter = views.load_case(case_id, work)
    views.install(adapter)
    try:
        coordination.coordinate(case, work, session, adapter, folder)
        save_json(folder / "HINT_RELEASE_AUDIT.json", adapter.report())
        save_json(
            folder / "UNIFIED_BINDING.json",
            {
                "case_id": case_id,
                "decoder": "Cond",
                "coarse_grid_m": 400.0,
                "owner_source_coordinates": True,
                "foreign_awarded_source_coordinates": False,
                "context_sha256": file_sha256(work / "inputs/contexts" / (case_id + ".json")),
                "release_sha256": file_sha256(work / "inputs/releases" / (case_id + ".json")),
            },
        )
    finally:
        views.uninstall()


def verify_routes(case, work):
    from farco.route_verification import verify
    from farco.kernels.route_decomposition import _selected_bids

    verify(case, work / "routing", work)
    from farco import ledger
    from farco.files import save_json

    ledger.FORMAL = work
    job = route_job(case, work)
    row, _, context, private, _ = ledger.load(job)
    bills = ledger.extract(job, case)
    save_json(work / "ledger.json", bills)
    bids = _selected_bids(private["plan"])
    routes = [
        dict(
            carrier=bid.carrier,
            task_order=list(bid.planned_route_tokens),
            planning_distance=bid.local_route_length_m,
            planning_cost=bid.quoted_cost_m,
        )
        for bid in bids
    ]
    plan = dict(
        case_id=case["case_id"],
        route_valid=True,
        tasks=len(context["owners"]),
        routes=routes,
        total_planning_cost=bills["A_actual_grand_budget"],
        plan_signature=row["plan_signature"],
        context_sha256=case["context_sha256"],
        reports_sha256=case["reports_sha256"],
    )
    save_json(work / "routes.json", plan)
    save_json(
        work / "route_seal.json",
        dict(
            case_id=case["case_id"],
            routes_sha256=file_sha256(work / "routes.json"),
            ledger_sha256=file_sha256(work / "ledger.json"),
        ),
    )


def route_job(case, work):
    return {
        "case_id": case["case_id"],
        "status": "verified",
        "rep": "0",
        "result_folder": str(work / "routing"),
    }
