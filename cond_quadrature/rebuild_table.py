"""Recompute the public decoder table by numerical quadrature and compare its offsets."""

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    if not args.worker:
        out.mkdir(parents=True, exist_ok=False)
        started = time.monotonic()
        with (
            (out / "stdout.txt").open("x", encoding="utf-8") as stdout,
            (out / "stderr.txt").open("x", encoding="utf-8") as stderr,
        ):
            command = [
                sys.executable,
                "-B",
                "-X",
                "utf8",
                str(Path(__file__).resolve()),
                "--worker",
                "--output",
                str(out),
            ]
            child = subprocess.Popen(command, stdout=stdout, stderr=stderr, cwd=HERE)
            print(json.dumps({"pid": child.pid, "timeout_seconds": 900}), flush=True)
            try:
                code = child.wait(timeout=900)
                timeout = False
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
                code = child.returncode
                timeout = True
        save(
            out / "STATUS.json",
            {
                "passed": code == 0 and not timeout,
                "returncode": code,
                "timeout": timeout,
                "elapsed_seconds": time.monotonic() - started,
                "command": command,
                "partial_outputs_retained": True,
            },
        )
        raise SystemExit(code if code else int(timeout))
    import numpy as np
    import scipy
    from core import build_table

    manifest = json.loads((HERE / "MANIFEST.json").read_text(encoding="utf-8"))
    for name in ("core.py", "../farco/assets/conditional_offsets.json"):
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == manifest[name]["sha256"]
    expected = json.loads(
        (HERE / "../farco/assets/conditional_offsets.json").read_text(encoding="utf-8")
    )

    def checkpoint(key, offsets, diagnostics):
        save(
            out / f"orbit_{key.replace(',', '_')}.json",
            {"offsets": offsets, "diagnostics": diagnostics},
        )
        print("Completed orbit " + key, flush=True)

    rebuilt = build_table(tuple(expected["resolution"]), checkpoint)
    save(out / "REBUILT_TABLE.json", rebuilt)
    diffs = {
        method: float(
            np.max(np.abs(np.array(rebuilt["offsets"][method]) - expected["offsets"][method]))
        )
        for method in expected["methods"]
    }
    result = {
        "passed": max(diffs.values()) == 0.0,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "resolution": expected["resolution"],
        "maximum_coordinate_difference_m_by_method": diffs,
        "old_recorded_build_seconds": expected["build_seconds"],
        "fresh_build_seconds": rebuilt["build_seconds"],
        "old_timing_reproducibility_claimed": False,
        "source_or_private_data_used": False,
        "tables_replaced": False,
        "timing_fields_excluded_from_numerical_comparison": True,
    }
    save(out / "REBUILD_VERIFICATION.json", result)
    assert result["passed"], (
        "Frozen numeric actions not exactly reproduced; preserve outputs and investigate"
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
