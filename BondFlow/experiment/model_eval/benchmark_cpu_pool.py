"""Dispatch ready CPU metric jobs under one weighted worker budget."""
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class CPUJob:
    key: object
    run: Callable
    args: tuple
    slots: int = 1


def run_cpu_pool(queues, workers, pair_workers, completed):
    """Take ready work from each queue in turn; completed can append new jobs."""
    workers, pair_workers = max(1, workers), max(1, pair_workers)
    order = deque(queues)
    for kind, jobs in queues.items():
        queues[kind] = deque(jobs)
    pending = {}
    available, active_pairs = workers, 0
    pool = ProcessPoolExecutor(max_workers=workers)
    try:
        try:
            while pending or any(queues.values()):
                while available:
                    selected = None
                    for _ in range(len(order)):
                        kind = order[0]
                        order.rotate(-1)
                        if not queues[kind] or (kind == 'pair' and active_pairs >= pair_workers):
                            continue
                        job = queues[kind][0]
                        if not 1 <= job.slots <= workers:
                            raise ValueError(f'{kind} job requires {job.slots} of {workers} CPU slots')
                        if job.slots <= available:
                            selected = kind, job
                            break
                    if selected is None:
                        break
                    kind, job = selected
                    queues[kind].popleft()
                    pending[pool.submit(job.run, *job.args)] = kind, job
                    available -= job.slots
                    active_pairs += kind == 'pair'
                if pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        kind, job = pending.pop(future)
                        available += job.slots
                        active_pairs -= kind == 'pair'
                        completed(kind, job.key, future)
        finally:
            for future in pending:
                future.cancel()
    finally:
        # PyRosetta can leave forked workers alive after their last future.  A
        # context manager calls shutdown(wait=True), which then blocks forever.
        # Every submitted future has been consumed above, so terminate only the
        # idle worker processes before non-blocking shutdown. Thread executors
        # used by tests do not expose _processes and still shut down normally.
        processes = getattr(pool, '_processes', None)
        if processes:
            for process in list(processes.values()):
                if process.is_alive():
                    process.terminate()
            pool.shutdown(wait=False, cancel_futures=True)
        else:
            pool.shutdown(wait=True, cancel_futures=True)
