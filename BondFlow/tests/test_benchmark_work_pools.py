from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import threading

from omegaconf import OmegaConf
import yaml


def test_bondflow_gpu_pool_dispatches_single_designs_across_all_targets(tmp_path, monkeypatch):
    from BondFlow.experiment.model_eval.bondflow_cyc import sample_pool

    paths = [tmp_path / f'{target}.yaml' for target in ('a', 'b', 'c', 'd')]
    for path in paths:
        path.write_text(yaml.safe_dump({'inference': {'num_cycle': 2, 'num_designs': 5}}))
    jobs = sample_pool.design_jobs(paths)
    assert len(jobs) == 40
    assert [(job.config.stem, job.design_index) for job in jobs[:8]] == [
        ('a', 0), ('b', 0), ('c', 0), ('d', 0),
        ('a', 1), ('b', 1), ('c', 1), ('d', 1),
    ]
    assert all(job.designs_per_cycle == 1 for job in jobs)
    assert len({job.seed_offset for job in jobs}) == len(jobs)

    def thread_executor(**kwargs):
        kwargs.pop('mp_context', None)
        return ThreadPoolExecutor(**kwargs)

    next_target_started = threading.Event()
    slow_job_started = threading.Event()
    initial_jobs_started = threading.Barrier(4)
    busy = set()
    seen = []
    lock = threading.Lock()

    def sample(job, device):
        with lock:
            assert device not in busy
            busy.add(device)
            seen.append((job.config.stem, job.design_index, device))
        try:
            if job.design_index == 0:
                initial_jobs_started.wait(timeout=5)
            if job.config.stem == 'a' and job.design_index == 0:
                slow_job_started.set()
                assert next_target_started.wait(5), 'No GPU pulled work from the next target'
            if job.config.stem == 'b' and job.design_index == 0:
                assert slow_job_started.wait(5)
                next_target_started.set()
        finally:
            with lock:
                busy.remove(device)

    monkeypatch.setattr(sample_pool, 'ProcessPoolExecutor', thread_executor)
    monkeypatch.setattr(sample_pool, '_sample_batch', sample)
    assert sample_pool.run_pool(jobs, ['cuda:5', 'cuda:6', 'cuda:7', 'cuda:4']) == []
    assert set(device for _, _, device in seen) == {'cuda:5', 'cuda:6', 'cuda:7', 'cuda:4'}
    assert Counter((target, index) for target, index, _ in seen) == Counter(
        (job.config.stem, job.design_index) for job in jobs
    )


def test_generation_gpu_pool_reports_one_elapsed_time_per_dispatched_job():
    from BondFlow.experiment.model_eval.benchmark_gpu_pool import run_gpu_pool

    outcomes = run_gpu_pool([{'design_id': 'one'}, {'design_id': 'two'}], ['5'],
                            lambda job, gpu: job['design_id'])

    assert [outcome.result for outcome in outcomes] == ['one', 'two']
    assert all(outcome.elapsed_seconds >= 0 for outcome in outcomes)


def test_bondflow_single_design_jobs_support_null_template_seed(tmp_path):
    from BondFlow.experiment.model_eval.bondflow_cyc.sample_pool import design_jobs

    config = tmp_path / 'target.yaml'
    config.write_text(yaml.safe_dump({'inference': {'num_cycle': 1, 'num_designs': 2,
                                                     'seed': None}}))

    jobs = design_jobs([config])

    assert [job.design_index for job in jobs] == [0, 1]
    assert len({job.seed for job in jobs}) == 2


def test_sampling_pool_seed_offset_supports_null_template_seed():
    from BondFlow.sample import configure_sampling_seed

    config = OmegaConf.create({'inference': {'seed': None}})
    seed = configure_sampling_seed(
        config, device_type='cpu', gpu_id=None, batch_range=(3, 4), pool_seed_offset=17,
    )

    assert seed == 17
    assert config.inference.seed == 17


def test_cpu_pool_runs_ready_pairs_before_unrelated_energy_finishes(tmp_path, monkeypatch):
    from BondFlow.experiment.analysis import evaluate_benchmark_designs as evaluation
    from BondFlow.experiment.model_eval import benchmark_cpu_pool

    pair_finished = threading.Event()
    reference_started = threading.Event()
    other_design_started = threading.Event()
    files = {}
    for name in ('a1', 'a2', 'b1'):
        p = tmp_path / f'{name}.pdb'
        p.touch()
        files[name] = str(p)
    tasks = [
        {'benchmark_name': name[0], 'design_path': path, 'task_types': {'all'},
         'compute_energy': True}
        for name, path in files.items()
    ]

    def geometry(task):
        return {'Benchmark': task['benchmark_name'], 'Design_Path': task['design_path'],
                'Ligand_PDB': task['design_path']}

    def reference(meta):
        if meta['Benchmark_Path'] == 'a':
            reference_started.set()
            assert pair_finished.wait(5), 'Pairwise TM waited for a reference score it does not need'
        return -8.0, ''

    def energy(task):
        if task['design_path'] == files['b1']:
            other_design_started.set()
            assert pair_finished.wait(5), 'Pairwise TM waited for another target'
        return -10.0, ''

    def pair(path1, path2, binary):
        assert reference_started.wait(5)
        assert other_design_started.wait(5)
        assert {path1, path2} == {files['a1'], files['a2']}
        pair_finished.set()
        return path1, path2, 0.0, 0.8, 0.6

    monkeypatch.setattr(benchmark_cpu_pool, 'ProcessPoolExecutor', ThreadPoolExecutor)
    monkeypatch.setattr(evaluation, '_prepare_design_ligand', lambda task: {
        'peptide_chain': 'A', 'ligand_length': 2, 'ligand_path': task['design_path'],
    })
    monkeypatch.setattr(evaluation, '_evaluate_design_task', geometry)
    monkeypatch.setattr(evaluation, '_score_reference_energy', reference)
    monkeypatch.setattr(evaluation, '_score_design_energy', lambda task: (*energy(task), 'declared'))
    monkeypatch.setattr(evaluation, 'run_usalign', pair)
    meta = {name: {'Benchmark_Path': name} for name in ('a', 'b')}
    rows, pairs = evaluation._score_pooled(
        tasks, tasks, None, meta, workers=4, pair_workers=4, usalign='USalign',
        compute_energy=True, pairwise=True, novelty_jobs=[],
    )

    assert len(rows) == 3 and len(pairs['a']) == 1
    assert all(row['Binding_Energy_dG'] == -10.0 for row in rows)
    assert all(row['Benchmark_Binding_Energy_dG'] == -8.0 for row in rows)
    assert all(row['Binding_Energy_Delta_vs_Ref'] == -2.0 for row in rows)


def test_pairwise_tm_is_ready_when_peptide_files_exist_not_after_geometry_finishes(tmp_path, monkeypatch):
    from BondFlow.experiment.analysis import evaluate_benchmark_designs as evaluation

    paths = {}
    for name in ('a1', 'a2', 'a3'):
        path = tmp_path / f'{name}.pdb'
        path.touch()
        paths[name] = str(path)
    pair_done = threading.Event()
    slow_geometry_started = threading.Event()

    def prepare(task):
        return {'peptide_chain': 'A', 'ligand_length': 3, 'ligand_path': task['design_path']}

    def geometry(task):
        if task['design_path'] == paths['a3']:
            slow_geometry_started.set()
            assert pair_done.wait(5), 'Pairwise TM waited for all target geometry jobs'
        return {'Benchmark': 'a', 'Design_Path': task['design_path'],
                'Ligand_PDB': task['design_path']}

    def pair(path_a, path_b, binary):
        if {path_a, path_b} == {paths['a1'], paths['a2']}:
            pair_done.set()
        return path_a, path_b, 0.0, 0.8, 0.6

    monkeypatch.setattr(evaluation, '_prepare_design_ligand', prepare)
    from BondFlow.experiment.model_eval import benchmark_cpu_pool
    monkeypatch.setattr(benchmark_cpu_pool, 'ProcessPoolExecutor', ThreadPoolExecutor)
    monkeypatch.setattr(evaluation, '_evaluate_design_task', geometry)
    monkeypatch.setattr(evaluation, 'run_usalign', pair)
    tasks = [
        {'benchmark_name': 'a', 'design_path': paths[name], 'task_types': {'tm'},
         'compute_energy': False, 'eval_source': 'bondflow', 'tmp_dir': str(tmp_path)}
        for name in ('a1', 'a2', 'a3')
    ]

    rows, pairs = evaluation._score_pooled(
        tasks, tasks, None, {'a': {}}, workers=3, pair_workers=3, usalign='USalign',
        compute_energy=False, pairwise=True, novelty_jobs=[],
    )

    assert slow_geometry_started.is_set()
    assert pair_done.is_set()
    assert len(rows) == 3 and len(pairs['a']) == 3


def test_cpu_pool_reuses_foldseek_slots_as_soon_as_search_finishes(monkeypatch):
    from BondFlow.experiment.model_eval import benchmark_cpu_pool as cpu

    search_started = threading.Event()
    scoring_started = threading.Event()
    all_scoring_slots = threading.Barrier(4)
    seen = []
    slot_lock = threading.Lock()
    active_slots = 0
    max_slots = 0

    def search():
        nonlocal active_slots, max_slots
        with slot_lock:
            active_slots += 3
            max_slots = max(max_slots, active_slots)
            assert active_slots <= 4
        search_started.set()
        try:
            assert scoring_started.wait(5)
        finally:
            with slot_lock:
                active_slots -= 3

    def score(index):
        nonlocal active_slots, max_slots
        assert search_started.wait(5)
        with slot_lock:
            active_slots += 1
            max_slots = max(max_slots, active_slots)
            assert active_slots <= 4
        try:
            if index == 0:
                scoring_started.set()
            all_scoring_slots.wait(5)
        finally:
            with slot_lock:
                active_slots -= 1

    monkeypatch.setattr(cpu, 'ProcessPoolExecutor', ThreadPoolExecutor)
    pool_jobs = {
        'novelty': [cpu.CPUJob('foldseek', search, (), slots=3)],
        'energy': [cpu.CPUJob(i, score, (i,)) for i in range(4)],
    }

    def complete(kind, key, future):
        future.result()
        seen.append((kind, key))

    cpu.run_cpu_pool(pool_jobs, 4, 4, complete)
    assert set(seen) == {('novelty', 'foldseek'), *(('energy', i) for i in range(4))}
    assert max_slots == 4


def test_cpu_pool_skips_task_that_does_not_fit_and_runs_ready_work(monkeypatch):
    from BondFlow.experiment.model_eval import benchmark_cpu_pool as cpu

    first_started = threading.Event()
    small_started = threading.Event()
    large_started = threading.Event()
    completed = []

    def hold_one_slot():
        first_started.set()
        assert small_started.wait(5)

    def require_all_slots():
        assert small_started.wait(5)
        large_started.set()

    def run_small():
        assert first_started.wait(5)
        assert not large_started.is_set()
        small_started.set()

    def thread_executor(**kwargs):
        kwargs.pop('mp_context', None)
        return ThreadPoolExecutor(**kwargs)

    monkeypatch.setattr(cpu, 'ProcessPoolExecutor', thread_executor)

    def done(kind, key, future):
        future.result()
        completed.append((kind, key))

    cpu.run_cpu_pool({
        'hold': [cpu.CPUJob('one', hold_one_slot, ())],
        'novelty': [cpu.CPUJob('wide', require_all_slots, (), slots=4)],
        'energy': [cpu.CPUJob('small', run_small, ())],
    }, 4, 4, done)
    assert large_started.is_set()
    assert set(completed) == {('hold', 'one'), ('novelty', 'wide'), ('energy', 'small')}


def test_bondflow_partial_sampling_failure_keeps_successful_designs(tmp_path, monkeypatch):
    import subprocess
    from BondFlow.experiment.model_eval import benchmark_models

    monkeypatch.setattr(benchmark_models, 'validate_model_topology_plan', lambda *args: None)
    monkeypatch.setattr(benchmark_models, 'selected_dataset', lambda dataset, out: dataset)
    monkeypatch.setattr(benchmark_models, 'build_command', lambda *args: ['sample-pool'])
    monkeypatch.setattr(benchmark_models.subprocess, 'run', lambda *args, **kwargs: (
        (_ for _ in ()).throw(subprocess.CalledProcessError(3, ['sample-pool']))
    ))
    monkeypatch.setattr(benchmark_models, 'normalize_legacy', lambda *args: ['valid', 'failed'])

    result = benchmark_models.run_model('bondflow', {'benchmark_dir': str(tmp_path)}, {},
                                        tmp_path / 'model', ['cuda:5', 'cuda:6'])

    assert result == ['valid', 'failed']


def test_generation_gpu_pool_reuses_a_device_before_slow_target_finishes():
    from BondFlow.experiment.model_eval.benchmark_gpu_pool import run_gpu_pool

    slow_started = threading.Event()
    next_target_started = threading.Event()

    def run(job, gpu):
        if job == 'target-a':
            slow_started.set()
            assert next_target_started.wait(5), 'Idle GPU did not take the next target job'
        elif job == 'target-b':
            assert slow_started.wait(5)
        elif job == 'target-c':
            assert slow_started.is_set()
            next_target_started.set()
        return job, gpu

    outcomes = run_gpu_pool(
        ['target-a', 'target-b', 'target-c'], ['cuda:5', 'cuda:6'], run,
    )

    assert [(item.job, item.result) for item in outcomes] == [
        ('target-a', ('target-a', '5')),
        ('target-b', ('target-b', '6')),
        ('target-c', ('target-c', '6')),
    ]
    assert all(item.error is None for item in outcomes)


def test_afcycdesign_worker_consumes_shared_task_queue(monkeypatch):
    from queue import Queue
    from BondFlow.experiment.model_eval.afcycdesign import design_cyclic_binders_colabdesign as afcyc

    tasks = Queue()
    for task in ('target-a/design-0', 'target-b/design-0', 'target-a/design-1', None):
        tasks.put(task)
    monkeypatch.setattr(afcyc, '_TASK_QUEUE', tasks, raising=False)
    monkeypatch.setattr(afcyc, '_WORKER_ID', 2, raising=False)
    monkeypatch.setattr(afcyc, '_GPU_ID', '7', raising=False)
    monkeypatch.setattr(afcyc, '_run_worker', lambda worker, gpu, queued, _cfg: (worker, gpu, list(queued)))

    assert afcyc._run_queued_worker({}) == (
        2, '7', ['target-a/design-0', 'target-b/design-0', 'target-a/design-1'],
    )
