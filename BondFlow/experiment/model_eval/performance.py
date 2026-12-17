"""Optional stage profiling and aggregation of single-design task timings."""

import json
import math
import statistics
import time
from pathlib import Path


class StageTimings:
    """Synchronize CUDA only at measured stage boundaries, never at each step."""

    def __init__(self, device="cpu", enabled=False):
        self.device = device
        self.enabled = enabled
        self.seconds = {}
        self.metadata = {}

    def _synchronize(self):
        if str(self.device).startswith("cuda"):
            import torch
            torch.cuda.synchronize(self.device)

    def start(self):
        if not self.enabled:
            return None
        self._synchronize()
        return time.perf_counter()

    def stop(self, name, started):
        if started is not None:
            self._synchronize()
            elapsed = time.perf_counter() - started
            self.seconds[name] = self.seconds.get(name, 0.0) + elapsed
            return elapsed
        return None


def aggregate_task_timings(path):
    """Read the actual JSONL field; invalid/missing durations are not zeroes."""
    durations = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        value = record.get("generation_task_seconds")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if math.isfinite(value) and value >= 0:
                durations.append(float(value))
    return {
        "generation_task_seconds_n": len(durations),
        "generation_task_seconds_mean": statistics.mean(durations) if durations else None,
        "generation_task_seconds_median": statistics.median(durations) if durations else None,
    }
