"""Confirm the four quotation processes are ready before large-case pricing."""

import os
import time
from farco.files import save_json as save


def ready_worker(markers, workers):
    path = markers / f"{os.getpid()}.ready"
    path.touch(exist_ok=False)
    deadline = time.monotonic() + 60
    while len(list(markers.glob("*.ready"))) < workers:
        if time.monotonic() >= deadline:
            raise TimeoutError("V quote workers did not become ready")
        time.sleep(0.025)
    return os.getpid()


def bootstrap_pool(pool, folder):
    markers = folder / "ready"
    markers.mkdir()
    jobs = [pool.executor.submit(ready_worker, markers, pool.workers) for _ in range(pool.workers)]
    pids = sorted(job.result(timeout=65) for job in jobs)
    assert len(set(pids)) == len(pids) == 4 and pids == sorted(pool.executor._processes)
    save(folder / "READY.json", dict(quote_worker_pids=pids, before_pricing=True))
