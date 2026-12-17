"""Dynamically dispatch independent generation jobs across configured GPUs."""
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import time
from typing import Any, Callable, Iterable, Optional


@dataclass(frozen=True)
class GPUOutcome:
    job: Any
    gpu: str
    result: Any = None
    error: Optional[Exception] = None
    elapsed_seconds: float = 0.0


def run_gpu_pool(jobs: Iterable[Any], devices: Iterable[Any], run: Callable[[Any, str], Any]):
    """Run jobs on exclusive GPU slots; return outcomes in input order."""
    pending_jobs = deque(enumerate(jobs))
    if not pending_jobs:
        return []
    gpu_ids = list(dict.fromkeys(str(device).removeprefix('cuda:') for device in devices))
    if not gpu_ids:
        raise ValueError('GPU pool requires at least one configured device')

    outcomes = []
    available = deque(gpu_ids)
    futures = {}
    with ThreadPoolExecutor(max_workers=min(len(gpu_ids), len(pending_jobs))) as executor:
        while pending_jobs or futures:
            while pending_jobs and available:
                index, job = pending_jobs.popleft()
                gpu = available.popleft()
                futures[executor.submit(_timed_run, run, job, gpu)] = (index, job, gpu)
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                index, job, gpu = futures.pop(future)
                try:
                    result, elapsed = future.result()
                    outcomes.append((index, GPUOutcome(job, gpu, result=result,
                                                       elapsed_seconds=elapsed)))
                except Exception as exc:
                    outcomes.append((index, GPUOutcome(job, gpu, error=exc,
                                                       elapsed_seconds=getattr(exc, 'elapsed_seconds', 0.0))))
                available.append(gpu)
    return [outcome for _, outcome in sorted(outcomes, key=lambda item: item[0])]


def _timed_run(run, job, gpu):
    started = time.perf_counter()
    try:
        return run(job, gpu), time.perf_counter() - started
    except Exception as exc:
        exc.elapsed_seconds = time.perf_counter() - started
        raise
