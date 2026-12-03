"""Coordinate carrier routes through bounded queries, bilateral quotes and summary selection."""

import gzip
import json
import time
from farco import requested_tasks, route_exchange, route_state
from farco.coordinator_client import Client, MasterBridge
from farco.files import file_sha256, save_json, save_pickle, check_inputs
from farco.initial_disclosure import Broker
from farco.permissions import ViewAudit
from farco.process_accounting import WorkerCPU
from farco.worker_views import Scoped
from farco.kernels import initial_coordination as frontier


def save_query_records(folder, channel, detail):
    with gzip.open(folder / "MESSAGES.jsonl.gz", "wt", encoding="utf-8") as f:
        for e in channel.messages:
            f.write(json.dumps(e, ensure_ascii=False, allow_nan=False) + "\n")
    save_pickle(folder / "QUERY_PRIVATE.pkl", detail)
    save_pickle(folder / "OWNER_INDEX_PRIVATE.pkl", detail["indexes"])


def coordinate(case_info, work, session, adapter, folder, arm="V-BQ"):
    """Construct a preliminary plan and coordinate two batches of route quotes."""
    check_inputs(case_info, work)
    context = session.context
    case = 0  # Each worker handles one condition; the formal case ID is stored in the route seal.
    workers, central = WorkerCPU(), WorkerCPU()
    client = Client(folder, central)
    bridge = MasterBridge(client)
    pool = broker = audit = channel = None
    Scoped.install()
    started, cpu_started = time.perf_counter(), time.process_time()

    def checkpoint(phase, plan, packages=None):
        save_pickle(folder / f"checkpoint_{phase}_PRIVATE.pkl", plan)
        save_json(
            folder / f"checkpoint_{phase}.json",
            dict(
                case=case,
                arm=arm,
                phase=phase,
                cost=plan.selection.objective_value,
                signature=route_state.digest(route_state.signatures(plan)),
                packages=packages,
            ),
        )
        print(
            dict(case=case, arm=arm, phase=phase, cost=plan.selection.objective_value), flush=True
        )

    try:
        original = session.make_scenario(context)
        try:
            next(iter(original.evaluation_tasks.values())).true_xy
            raise RuntimeError("truth guard missing")
        except AssertionError as e:
            assert "true coordinates" in str(e)
        audit = ViewAudit(original, adapter)
        audit.install()
        broker = Broker(original, "V-SUM" if arm == "V-SUM" else "V-REQ")
        broker.activate()
        if arm != "V-SUM":
            requested_tasks.install()
        client.start()
        bridge.install()
        pstart = time.perf_counter()
        prefix = frontier._current_c_context(broker.scenario)
        pool, parent = prefix[0], prefix[4]
        workers.attach(pool)
        prefix_wall = time.perf_counter() - pstart
        prefix_disclosure = broker.prefix_done()
        checkpoint("prefix", parent)
        requested_tasks.uninstall()
        audit.phase = "suffix"
        (plan, evidence, stats), host, channel, detail = route_exchange.run(
            broker.scenario, parent, pool, checkpoint, client, original, broker, arm, audit
        )
        assert len(broker.events) == len(detail["loaded_metadata"]["prefix_events"]), (
            "suffix bypassed channel"
        )
        scopes = []
        for c, a in host.actors.items():
            assert set(a.scenario.private_tasks_by_carrier) == {c}
            assert set(a.scenario.public_offers_by_recipient) == {c}
            assert not hasattr(a.scenario, "evaluation_tasks")
            if arm != "V-SUM":
                assert not a.frozen.entry[c].foreign_public_offers
                assert a.query is None or set(a.query.local) == {c}
            scopes.append(
                dict(
                    carrier=c,
                    sparse_store_exact=True,
                    evaluation_container_present=False,
                    eager_foreign_copy_removed=arm != "V-SUM",
                    received_coarse_records=len(channel.cache[c]),
                )
            )
        auditrow = dict(pool.audit.as_dict())
    finally:
        requested_tasks.uninstall()
        bridge.restore()
        if pool is not None:
            pool.__exit__(None, None, None)
        client.close()
        if broker is not None:
            broker.stop()
        if audit is not None:
            audit.restore()
        wall, parent_cpu = time.perf_counter() - started, time.process_time() - cpu_started
        Scoped.uninstall()
        wt, ct = workers.finish(), central.finish()
        if broker is not None:
            save_json(folder / "PREFIX_PERMISSIONS.json", broker.report())
        if audit is not None:
            save_json(folder / "FINE_VIEW_AUDIT.json", audit.report())
    assert len(wt) == 4 and len(ct) == 1 and all(r["exit_code"] == 0 for r in wt + ct)
    worker_cpu = sum(r["user_cpu_sec"] + r["kernel_cpu_sec"] for r in wt)
    coord_cpu = sum(r["user_cpu_sec"] + r["kernel_cpu_sec"] for r in ct)
    save_query_records(folder, channel, detail)
    permissions = dict(
        arm=arm,
        owner_hash=route_state.digest(broker.owners),
        unique_task_recipient_pairs=channel.report()["cumulative_record_pairs"],
        unique_fine_view_pairs=audit.report()["unique_fine_view_pairs"],
        prefix=broker.report(),
        suffix=channel.report(),
        fine=audit.report(),
        region_gate=False,
        new_precision=False,
        formal_privacy=False,
    )
    save_json(folder / "PERMISSIONS.json", permissions)
    save_pickle(folder / "planning_PRIVATE.pkl", dict(plan=plan, parent=parent, evidence=evidence))
    row = dict(
        status="completed_needs_verification",
        case=case,
        study_arm=arm,
        arm="G",
        n=context["carrier_count"],
        m=context["tasks_per_carrier"],
        source_id=context["source_id"],
        master_family_id=context["master_family_id"],
        cost_m=plan.selection.objective_value,
        prefix=dict(
            signature=route_state.digest(route_state.signatures(parent)),
            cost_m=parent.selection.objective_value,
        ),
        prefix_metrics=dict(wall_sec=prefix_wall, stages=prefix[1], selected_source=prefix[5]),
        prefix_disclosure=prefix_disclosure,
        suffix=stats,
        end_to_end_wall_sec=wall,
        parent_cpu_sec=parent_cpu,
        worker_cpu_sec=worker_cpu,
        coordinator_cpu_sec=coord_cpu,
        total_cpu_sec=parent_cpu + worker_cpu + coord_cpu,
        worker_times=wt,
        coordinator_times=ct,
        pool_audit=auditrow,
        central_interface=client.summary(),
        local_actor_scope=scopes,
        original_owner_hash=route_state.digest(context["owners"]),
        plan_signature=route_state.digest(route_state.signatures(plan)),
        private_sha256=file_sha256(folder / "planning_PRIVATE.pkl"),
        permissions_sha256=file_sha256(folder / "PERMISSIONS.json"),
        query_sha256=file_sha256(folder / "QUERY_PRIVATE.pkl"),
        messages_sha256=file_sha256(folder / "MESSAGES.jsonl.gz"),
        index_sha256=file_sha256(folder / "OWNER_INDEX_PRIVATE.pkl"),
        original_rules_and_fees_preserved=True,
        hidden_evaluation=False,
        timing_scope="scenario construction through pool/coordinator shutdown; includes information acquisition/index; excludes final serialization/offline verification",
    )
    save_json(folder / "row.json", row)
    check_inputs(case_info, work)
    print(
        dict(
            case=case,
            arm=arm,
            cost=row["cost_m"],
            wall=wall,
            CPU=row["total_cpu_sec"],
            coarse_pairs=permissions["unique_task_recipient_pairs"],
            position_upper=permissions["suffix"]["cumulative_position_pairs_upper"],
        ),
        flush=True,
    )
