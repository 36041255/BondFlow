"""Run paired, single-design experiments using persistent GPU workers.

This standalone profiler calls the existing sample.py entry point. It does not
depend on the optional integrated multi-model benchmark runner.
"""

import argparse
import contextlib
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback

from BondFlow.experiment.model_eval.performance import aggregate_task_timings


def _gpu_worker(gpu_id, tasks, results, root, cache_models, debug_output, threads):
    # Use logical cuda:0 on every worker so assignment never changes task seeds.
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    os.environ['OMP_NUM_THREADS'] = str(threads)
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    imported = time.perf_counter()
    from omegaconf import OmegaConf
    import torch
    from BondFlow.sample import run_sampling_worker
    from BondFlow.experiment.model_eval.performance import StageTimings
    import_seconds = time.perf_counter() - imported
    cache = {} if cache_models else None
    while True:
        task = tasks.get()
        if task is None:
            return
        folder = Path(root) / task['task_id']
        folder.mkdir(parents=True, exist_ok=True)
        record = dict(task, gpu_id=str(gpu_id), worker_pid=os.getpid(),
                      worker_import_seconds=import_seconds, error='')
        started = time.perf_counter()
        try:
            cfg = OmegaConf.load(task['base_config'])
            cfg.inference.num_designs = 1
            cfg.inference.num_cycle = 1
            cfg.inference.seed = task['seed']
            cfg.inference.inference_step = task['sampling_points']
            cfg.inference.sidechain_refine_steps = task['refine_steps']
            cfg.inference.write_trajectory = False
            cfg.inference.output_prefix = str(folder / 'structures') + '/'
            cfg.inference.debug_tensors = debug_output
            cfg.inference.debug_clash_pairs = debug_output
            cfg.inference.debug_refinement = debug_output
            OmegaConf.save(cfg, folder / 'config.yaml')
            profiler = StageTimings(device='cuda:0', enabled=True)
            with (folder / 'generation.log').open('w') as log:
                with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    record.update(run_sampling_worker(
                        'cuda:0', str(folder / 'config.yaml'), 1, 1,
                        task['sampling_points'], False, str(folder / 'structures'),
                        bool(cfg.design_config.use_partial_diffusion), (0, 1),
                        model_cache=cache, profiler=profiler))
            torch.cuda.synchronize()
            record['peak_gpu_memory_bytes'] = torch.cuda.max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            record['error'] = traceback.format_exc()
        record['generation_task_seconds'] = time.perf_counter() - started
        (folder / 'timing.json').write_text(json.dumps(record, indent=2) + '\n')
        results.put(record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configs', nargs='+', required=True)
    parser.add_argument('--gpu-ids', nargs='+', required=True)
    parser.add_argument('--output-root', required=True)
    parser.add_argument('--sampling-points', type=int, nargs='+', default=[200, 100])
    parser.add_argument('--refine-steps', type=int, nargs='+', default=[50, 25])
    parser.add_argument('--seeds', type=int, nargs='+', default=[20261120])
    parser.add_argument('--repeats', type=int, default=1,
                        help='Repeat identical seed/input to test reuse determinism')
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--disable-model-cache', action='store_true')
    parser.add_argument('--debug-output', action='store_true')
    args = parser.parse_args()
    if (len(set(args.gpu_ids)) != len(args.gpu_ids) or args.repeats < 1
            or min(args.sampling_points) < 2 or min(args.refine_steps) < 1):
        parser.error('GPU IDs must be unique; repeats/steps must be positive (sampling >= 2)')
    root = Path(args.output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    timing_path = root / 'generation_task_timing.jsonl'
    if timing_path.exists():
        parser.error(f'Results already exist: {timing_path}; use a new output root')
    jobs = []
    for config, seed, repeat, sample, refine in itertools.product(
            args.configs, args.seeds, range(args.repeats), args.sampling_points, args.refine_steps):
        path = Path(config).resolve()
        if not path.is_file():
            parser.error(f'Config not found: {path}')
        target = path.stem
        jobs.append(dict(task_id=f'{target}/s{sample}_r{refine}/seed{seed}_repeat{repeat}',
                         target_id=target, base_config=str(path), seed=seed,
                         sampling_points=sample, refine_steps=refine, repeat=repeat))
    if len({job['task_id'] for job in jobs}) != len(jobs):
        parser.error('Config stems and settings must identify unique tasks')
    (root / 'tasks.json').write_text(json.dumps(jobs, indent=2) + '\n')
    (root / 'arguments.json').write_text(json.dumps(vars(args), indent=2) + '\n')
    context = mp.get_context('spawn')
    queue, results = context.Queue(), context.Queue()
    for job in jobs:
        queue.put(job)
    for _ in args.gpu_ids:
        queue.put(None)
    workers = [context.Process(target=_gpu_worker, args=(
        gpu, queue, results, str(root), not args.disable_model_cache,
        args.debug_output, args.cpu_threads)) for gpu in args.gpu_ids]
    started = time.perf_counter()
    for worker in workers:
        worker.start()
    received = []
    try:
        import queue as queue_module
        with timing_path.open('w') as log:
            while len(received) < len(jobs):
                try:
                    result = results.get(timeout=5)
                except queue_module.Empty:
                    if all(not worker.is_alive() for worker in workers):
                        raise RuntimeError('Workers exited before all tasks returned; inspect worker logs')
                    continue
                received.append(result)
                log.write(json.dumps(result) + '\n')
                log.flush()
                status = 'FAILED' if result['error'] else 'OK'
                print(f"{len(received)}/{len(jobs)} {status} GPU {result['gpu_id']} "
                      f"{result['task_id']}: {result['generation_task_seconds']:.2f}s", flush=True)
    finally:
        for worker in workers:
            if len(received) < len(jobs) and worker.is_alive():
                worker.terminate()
            worker.join()
    summary = dict(wall_seconds=time.perf_counter() - started, n_records=len(received),
                   n_generated=sum(not r['error'] for r in received),
                   **aggregate_task_timings(timing_path))
    (root / 'generation_timing.json').write_text(json.dumps(summary, indent=2) + '\n')
    if any(r['error'] for r in received):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
