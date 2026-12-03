"""Run a sealed FARCO instance or replay a archived fixed-route settlement."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from farco.files import ROOT, case_index, protect_evaluation, read_json, save_json, unpack_planning

if os.environ.get("FARCO_RELEASE_STAGE") in {"route", "verify", "settle"}:
    sys.addaudithook(protect_evaluation)


def stage(name, case, work):
    if name == "route":
        from farco.runtime import route

        route(case, work)
    elif name == "verify":
        from farco.runtime import verify_routes

        verify_routes(case, work)
    elif name == "settle":
        from farco.pricing import settle_case

        settle_case(case, work)
    elif name == "evaluate":
        from farco.evaluate import evaluate

        evaluate(case, work)


def subprocess_stage(name, case, work, timeout):
    env = dict(
        os.environ,
        PYTHONHASHSEED="0",
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        FARCO_RELEASE_STAGE=name,
        FARCO_RELEASE_RUN=str(work),
    )
    # Do not pick up development modules from a user's PYTHONPATH or old project affinity settings.
    env.pop("PYTHONPATH", None)
    env.pop("FARCO_R94_CPU_IDS", None)
    if os.name == "nt" and name in {"route", "settle"}:
        import ctypes

        available, system = ctypes.c_size_t(), ctypes.c_size_t()
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.GetProcessAffinityMask.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        if not kernel.GetProcessAffinityMask(
            kernel.GetCurrentProcess(), ctypes.byref(available), ctypes.byref(system)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        ids = [i for i in range(8 * ctypes.sizeof(available)) if available.value & (1 << i)]
        recorded = read_json(ROOT / "instances/resources.json")[case["case_id"]][name]
        # Route workers and their children inherit the same available subset on another machine.
        cpu_ids = recorded if set(recorded) <= set(ids) else ids[: len(recorded)]
        env["FARCO_R94_CPU_IDS"] = json.dumps(cpu_ids)
    command = [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        str(ROOT / "run.py"),
        "_stage",
        name,
        case["case_id"],
        str(work),
    ]
    start = time.monotonic()
    print(f"{name}: {case['case_id']} (limit {timeout} s)", flush=True)
    with (work / (name + ".log")).open("x", encoding="utf8") as log:
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            rc = proc.wait(timeout=timeout)
            expired = False
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            rc = proc.wait(timeout=30)
            expired = isinstance(exc, subprocess.TimeoutExpired)
            if not expired:
                save_json(
                    work / (name + "-interrupted.json"),
                    dict(stage=name, exit_code=rc, interrupted=True),
                )
                raise
    elapsed = time.monotonic() - start
    status = dict(stage=name, exit_code=rc, hard_timeout=expired, outer_wall_sec=elapsed)
    if name in {"route", "settle"}:
        status.update(original_cpu_ids=recorded, actual_cpu_ids=cpu_ids)
    if name == "route":
        save_json(work / "routing/PROCESS_STATUS.json", status)
    save_json(work / (name + "-status.json"), status)
    if expired or rc != 0:
        raise RuntimeError(
            f"{name} failed. See {work / (name + '.log')}; partial checkpoints are retained."
        )
    return status


def solve(case, destination, with_evaluation):
    if os.name != "nt" or sys.maxsize <= 2**32:
        raise SystemExit(
            "The formal solver's process-accounting backend requires 64-bit Windows. Settlement replay is platform independent."
        )
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise SystemExit("Run using ordinary Python with assertions enabled.")
    work = destination.resolve()
    work.mkdir(parents=True, exist_ok=False)
    (work / "routing").mkdir()
    steps = []
    try:
        unpack_planning(case, work)
        for name, timeout in (("route", 600), ("verify", 300), ("settle", 3600)):
            steps.append(subprocess_stage(name, case, work, timeout))
        if with_evaluation:
            steps.append(subprocess_stage("evaluate", case, work, 300))
        result = read_json(work / "settlement.json")
        rule = result["settlement"]
        summary = dict(
            case_id=case["case_id"],
            tasks=case["tasks"],
            verified_routes=len(read_json(work / "routes.json")["routes"]),
            budget=rule["A"],
            cooperative_savings=rule["G"],
            coalitions_certified=result["certified_coalitions"],
            allocation_rule=result["rule"],
            settlement_status=rule["status"],
            checks=rule["metrics"],
            route_valid=True,
            stage_records=steps,
        )
        save_json(work / "result.json", summary)
        print(json.dumps(summary, indent=2))
    except Exception as exc:
        save_json(
            work / "incomplete.json",
            dict(case_id=case["case_id"], error=str(exc), completed_stages=steps),
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("Run with Python assertions enabled for scientific verification.")
    command = parser.add_subparsers(dest="command", metavar="{list,run,replay}", required=True)
    command.add_parser("list", help="List the 240 frozen planning conditions")
    run = command.add_parser("run", help="Compute new routes, coalition costs and transfers")
    run.add_argument("--case", default="N5_F01_m50")
    run.add_argument("--output", type=Path, help="New directory, defaults to runs/CASE")
    run.add_argument(
        "--skip-evaluation", action="store_true", help="Omit post-routing scoring at held-out stops"
    )
    replay = command.add_parser(
        "replay", help="Reproduce settlements from the archived coalition costs"
    )
    replay.add_argument("--case", help="Case identifier; default is all 240 cases")
    internal = command.add_parser("_stage")
    internal.add_argument("name", choices=["route", "verify", "settle", "evaluate"])
    internal.add_argument("case")
    internal.add_argument("work", type=Path)
    args = parser.parse_args()
    if args.command == "replay":
        from farco.replay import replay_settlements

        replay_settlements(args.case)
        return
    entries = case_index()
    if args.command == "list":
        for row in entries.values():
            print(row["case_id"], row["topology"], row["tasks"])
        return
    if args.case not in entries:
        parser.error("Unknown case. Use 'list' to see the available identifiers.")
    if args.command == "_stage":
        if not __debug__:
            parser.error("Assertions must be enabled.")
        stage(args.name, entries[args.case], args.work.resolve())
    else:
        solve(
            entries[args.case], args.output or ROOT / "runs" / args.case, not args.skip_evaluation
        )


if __name__ == "__main__":
    main()
