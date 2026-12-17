"""Wall-clock generation measurements, independent of model-specific packages."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

from .benchmark_state import atomic_json, file_hash

TIMING_FILE = 'generation_timing.json'
SCOPE = 'model_pipeline_wall'


def imports_designs(dataset, model_id, model):
    return (model.get('mode') == 'import' or model_id in dataset.get('design_roots', {})
            or (model_id == 'boltzgen' and bool(model.get('ranked_run_root'))))


@contextmanager
def measure_generation(output_dir, model_id, gpus, *, imported=False):
    """Measure the synchronous runner, including its built-in postprocessing.

    Atomic diagnostic timing survives a runner exception. Results and denominators
    are bound separately, after the caller validates the generated manifest.
    """
    configured = list(gpus)
    gpu_ids = [str(g).removeprefix('cuda:') for g in configured
               if str(g).lower() not in {'cpu', '-1'}]
    measurement = dict(schema_version=1, status='imported' if imported else 'running',
                       scope=SCOPE, started_at=datetime.now(timezone.utc).isoformat(),
                       gpu_ids=[] if imported else gpu_ids, wall_seconds=None)
    path = Path(output_dir) / TIMING_FILE
    if imported:
        try:
            yield
        finally:
            atomic_json(path, measurement)
        return
    started = time.perf_counter()
    try:
        yield
    except BaseException:
        measurement['status'] = 'failed'
        raise
    else:
        measurement['status'] = 'measured'
    finally:
        measurement['wall_seconds'] = time.perf_counter() - started
        atomic_json(path, measurement)


def bind_generation_timing(output_dir, manifest, records):
    """Attach actual output counts; failed closure does not reject a structure."""
    path = Path(output_dir) / TIMING_FILE
    measurement = json.loads(path.read_text())
    if measurement['status'] == 'imported':
        return
    generated = sum(r.get('status') == 'ok' for r in records)
    task_times = []
    for record in records:
        try:
            elapsed = float(record.get('generation_task_seconds'))
            if math.isfinite(elapsed) and elapsed >= 0:
                task_times.append(elapsed)
        except (TypeError, ValueError):
            pass
    measurement.update(status='measured' if generated == len(records) else 'partial',
                       n_records=len(records), n_generated=generated,
                       manifest_sha256=file_hash(manifest))
    measurement['generation_task_seconds_n'] = len(task_times)
    measurement['generation_task_seconds_mean'] = (
        sum(task_times) / len(task_times) if task_times else None)
    measurement['generation_task_seconds_median'] = (
        sorted(task_times)[len(task_times) // 2] if len(task_times) % 2 else
        (sorted(task_times)[len(task_times) // 2 - 1] + sorted(task_times)[len(task_times) // 2]) / 2
        if task_times else None)
    atomic_json(path, measurement)


def generation_timing_summary(output_dir, *, imported=False):
    """Return scalar CSV columns; absent/mismatched measurements stay null."""
    result = dict(generation_timing_status='imported' if imported else 'unavailable',
                  generation_timing_scope=SCOPE, generation_wall_seconds=None,
                  generation_seconds_per_design=None, generation_designs_per_hour=None,
                  generation_task_seconds_mean=None, generation_task_seconds_median=None,
                  generation_n_records=None, generation_n_generated=None,
                  generation_gpu_ids=None, generation_configured_gpu_count=None)
    if imported:
        return result
    out = Path(output_dir)
    try:
        measurement = json.loads((out / TIMING_FILE).read_text())
        if measurement.get('schema_version') != 1 or measurement.get('scope') != SCOPE:
            return result
        status = measurement['status']
        if status == 'imported':
            return dict(result, generation_timing_status='imported')
        elapsed = float(measurement['wall_seconds'])
        if not math.isfinite(elapsed) or elapsed < 0:
            return result
        gpu_ids = measurement['gpu_ids']
        if not isinstance(gpu_ids, list):
            return result
        if status == 'failed':
            return dict(result, generation_timing_status='failed', generation_wall_seconds=elapsed,
                        generation_gpu_ids=gpu_ids, generation_configured_gpu_count=len(gpu_ids))
        if status not in {'measured', 'partial'}:
            return result
        if measurement['manifest_sha256'] != file_hash(out / 'manifest.jsonl'):
            return result
        generated, count = measurement['n_generated'], measurement['n_records']
        if type(generated) is not int or type(count) is not int or not 0 <= generated <= count:
            return result
        result.update(generation_timing_status=status, generation_wall_seconds=elapsed,
                      generation_n_records=count, generation_n_generated=generated,
                      generation_gpu_ids=gpu_ids, generation_configured_gpu_count=len(gpu_ids))
        task_mean = measurement.get('generation_task_seconds_mean')
        task_median = measurement.get('generation_task_seconds_median')
        try:
            task_mean = float(task_mean)
            if not math.isfinite(task_mean) or task_mean < 0:
                task_mean = None
        except (TypeError, ValueError):
            task_mean = None
        try:
            task_median = float(task_median)
            if not math.isfinite(task_median) or task_median < 0:
                task_median = None
        except (TypeError, ValueError):
            task_median = None
        result['generation_task_seconds_mean'] = task_mean
        result['generation_task_seconds_median'] = task_median
        if elapsed > 0:
            result['generation_designs_per_hour'] = 3600 * generated / elapsed
            if generated:
                result['generation_seconds_per_design'] = elapsed / generated
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return result
