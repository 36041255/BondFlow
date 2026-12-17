"""Queue one BondFlow design from every benchmark target on the configured GPUs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import re
from threading import local
import time

import yaml

PARTIAL_FAILURE = 3
_worker = local()


@dataclass(frozen=True)
class DesignJob:
    config: Path
    design_index: int
    seed_offset: int
    seed: int
    designs_per_cycle: int = 1


def design_jobs(configs):
    targets = set()
    requested = list(configs)
    configs = []
    max_designs = 0
    for config in requested:
        config = Path(config).resolve()
        if config.stem in targets:
            raise ValueError(f'Duplicate target config: {config.stem}')
        targets.add(config.stem)
        inference = yaml.safe_load(config.read_text())['inference']
        cycles = int(inference['num_cycle'])
        designs = int(inference.get('num_designs', 1))
        if cycles < 1 or designs < 1:
            raise ValueError(f'{config}: num_cycle and num_designs must be positive')
        configured_seed = inference.get('seed')
        configs.append((config, cycles * designs,
                        int(configured_seed) if configured_seed is not None else 0))
        max_designs = max(max_designs, cycles * designs)
    jobs = []
    for index in range(max_designs):
        for config, count, base_seed in configs:
            if index >= count:
                continue
            digest = hashlib.sha256(f'{config.stem}:design:{index}'.encode()).digest()
            offset = int.from_bytes(digest[:4], 'big')
            jobs.append(DesignJob(config, index, offset, (base_seed + offset) % (2 ** 32)))
    return jobs


def _initialize(slots):
    _worker.device = slots.get()


def _sample_batch(job, device):
    import torch
    from omegaconf import OmegaConf
    from BondFlow.sample import run_sampling_worker

    if device == 'auto':
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    from .site_conditions import materialize_site_conditions
    effective_config = materialize_site_conditions(job.config, job.design_index, job.seed)
    cfg = OmegaConf.load(effective_config)
    return run_sampling_worker(
        device, str(effective_config), 1,
        int(cfg.inference.num_cycle), int(cfg.interpolant.sampling.num_timesteps),
        cfg.inference.write_trajectory, None, cfg.design_config.use_partial_diffusion,
        (job.design_index, job.design_index + 1), pool_seed_offset=job.seed_offset,
    )


def _run_batch(job):
    device = _worker.device
    print(f'[sampling pool] {device} start {job.config.stem} design {job.design_index}', flush=True)
    started = time.perf_counter()
    error = ''
    try:
        _sample_batch(job, device)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    elapsed = time.perf_counter() - started
    print(f'[sampling pool] {device} {"failed" if error else "done"} {job.config.stem} '
          f'design {job.design_index} elapsed={elapsed:.3f}s', flush=True)
    return {'generation_task_seconds': elapsed, 'error': error}


def run_pool(jobs, devices, timing_path=None):
    devices = [d.strip() for d in devices]
    devices = ['cuda:0' if d == 'cuda' else d for d in devices]
    if not devices or any(d not in {'cpu', 'auto'} and not re.fullmatch(r'cuda:\d+', d) for d in devices):
        raise ValueError(f'Invalid devices: {devices}')
    if len(devices) > 1 and any(d in {'cpu', 'auto'} for d in devices):
        raise ValueError('Use explicit CUDA IDs for a multi-device sampling pool')
    if not jobs:
        return []
    devices = list(dict.fromkeys(devices))[:len(jobs)]
    ctx = mp.get_context('spawn')
    slots = ctx.SimpleQueue()
    for device in devices:
        slots.put(device)
    failures = []
    timings = []
    print(f'[sampling pool] {len(jobs)} single-design jobs on {", ".join(devices)}', flush=True)
    try:
        with ProcessPoolExecutor(max_workers=len(devices), mp_context=ctx,
                                 initializer=_initialize, initargs=(slots,)) as pool:
            pending = {pool.submit(_run_batch, job): job for job in jobs}
            try:
                for future in as_completed(pending):
                    job = pending[future]
                    try:
                        result = future.result()
                        timings.append({'target_id': job.config.stem,
                                        'design_index': job.design_index, 'seed': job.seed,
                                        'generation_task_seconds': result['generation_task_seconds'],
                                        'error': result['error']})
                        if result['error']:
                            error = f'{job.config.stem}/design_{job.design_index}: {result["error"]}'
                            print(f'[sampling pool] failed {error}', flush=True)
                            failures.append(error)
                    except Exception as exc:
                        error = f'{job.config.stem}/design_{job.design_index}: {exc}'
                        print(f'[sampling pool] failed {error}', flush=True)
                        timings.append({'target_id': job.config.stem,
                                        'design_index': job.design_index, 'seed': job.seed,
                                        'generation_task_seconds': None, 'error': str(exc)})
                        failures.append(error)
            finally:
                for future in pending:
                    future.cancel()
    finally:
        slots.close()
    if timing_path is not None:
        path = Path(timing_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(row) + '\n' for row in sorted(
            timings, key=lambda row: (row['target_id'], row['design_index']))))
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--devices', required=True, help='Comma separated CUDA device IDs')
    parser.add_argument('--timing-output', type=Path,
                        help='Optional per-design task timing JSONL output')
    parser.add_argument('configs', nargs='+', type=Path)
    args = parser.parse_args()
    timing_path = args.timing_output
    if timing_path is None:
        timing_path = args.configs[0].resolve().parent.parent / 'generation_task_timing.jsonl'
    failures = run_pool(design_jobs(args.configs), args.devices.split(','), timing_path)
    return PARTIAL_FAILURE if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
