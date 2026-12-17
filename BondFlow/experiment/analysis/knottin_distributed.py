#!/usr/bin/env python3
"""CPU screening orchestration: immutable input shards, workers, validated merge.

Scientific scoring stays in knottin_pipeline.py. Only this coordinator publishes
root-level results; a COMPLETE.json is written after every shard is validated.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import uuid


LOWER_IS_BETTER = {'scRMSD', 'sidechainRMSD', 'SAP_total', 'SAP_mean',
                   'dslf_fa13', 'Binding_Energy', 'target_chain_Energy',
                   'target_chain_Energy_per_Res', 'Rg_Calpha', 'Interchain_Disulfide_Energy',
                   'Complex_IPAE_mean', 'Complex_IPAE_min', 'Complex_IPAE_median'}
REQUIRED_METRICS = {'Binding_Energy', 'Total_Energy', 'SAP_total', 'PLDDT',
                    'scRMSD', 'target_chain_Energy_per_Res'}


class IncompleteShard(ValueError):
    """Outputs need more computation; input corruption must not use this type."""


def record_errors(row):
    """Collect explicit stage errors, including pandas merge suffixes."""
    errors = []
    for key, value in row.items():
        if key == 'Error' or key.startswith('Error_') or key.endswith('_Error'):
            message = str(value).strip()
            if message.lower() not in {'', 'nan', 'none', 'null', '<na>'}:
                errors.append(f'{key}: {message}')
    return errors


def energy_record_complete(row, relaxed_path=None):
    if record_errors(row):
        return True
    try:
        if not all(math.isfinite(float(row[key])) for key in ('Binding_Energy', 'Total_Energy')):
            return False
    except (KeyError, ValueError, TypeError):
        return False
    return relaxed_path is None or (Path(relaxed_path).is_file() and Path(relaxed_path).stat().st_size > 0)


def energy_cache_complete(rows, input_files, relaxed_dir):
    expected = {canonical_name(str(path)) for path in input_files}
    names = [canonical_name(row['PDB']) for row in rows]
    return (len(names) == len(set(names)) and set(names) == expected and
            all(energy_record_complete(row, Path(relaxed_dir) / f'{name}_relaxed.pdb')
                for name, row in zip(names, rows)))


def validate_partial_outputs(output_dir, shard):
    expected = {item['key'] for item in shard['inputs']}
    directory = shard_dir(output_dir, shard['rank'])
    for name in ('all_metrics.csv', 'energy_results/Energy_results.csv', 'passed_structures.csv'):
        path = directory / name
        if not path.exists():
            continue
        names = [canonical_name(row['PDB']) for row in read_csv(path)]
        if len(names) != len(set(names)):
            raise ValueError(f'Duplicate PDB in {path}')
        if set(names) - expected:
            raise ValueError(f'Unexpected PDB in {path}')


def validate_inputs(output_dir, shard):
    for item in shard['inputs']:
        stat = Path(item['source']).stat()
        if (stat.st_size, stat.st_mtime_ns) != (item['size'], item['mtime_ns']):
            raise ValueError(f'Input changed since manifest was prepared: {item["source"]}')
        link = shard_dir(output_dir, shard['rank']) / 'input' / item['name']
        if not link.is_symlink() or link.resolve() != Path(item['source']).resolve():
            raise ValueError(f'Shard input link differs from manifest: {link}')


def resume(output_dir, group_sizes, group_cpus):
    """Validate the old allocation and input identity without rewriting its manifest."""
    manifest = load_manifest(output_dir)
    if (list(group_sizes), list(group_cpus)) != (manifest['group_sizes'], manifest['group_cpus']):
        raise ValueError('Resume allocation topology differs from the original manifest')
    expected_cpus = [cpus for nodes, cpus in zip(group_sizes, group_cpus) for _ in range(nodes)]
    if [s['rank'] for s in manifest['shards']] != list(range(len(expected_cpus))) or [s['cpus'] for s in manifest['shards']] != expected_cpus:
        raise ValueError('Manifest shard topology is inconsistent')
    keys = [i['key'] for s in manifest['shards'] for i in s['inputs']]
    if len(keys) != manifest['total_inputs'] or len(keys) != len(set(keys)):
        raise ValueError('Manifest input coverage is inconsistent')
    for shard in manifest['shards']:
        validate_inputs(output_dir, shard)
        validate_partial_outputs(output_dir, shard)
    print(f'Resuming {manifest["total_inputs"]} inputs using original manifest settings: {output_dir}', flush=True)
    return manifest


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def load_manifest(output_dir):
    return json.loads((Path(output_dir) / 'manifest.json').read_text())


def canonical_name(name):
    # Match the existing pipeline's PDB_base normalization.
    return Path(name).stem.replace('_relaxed', '').replace('.pdb', '').strip()


def shard_dir(output_dir, rank):
    return Path(output_dir) / 'shards' / f'{rank:04d}'


def prepare(input_dir, output_dir, group_sizes, group_cpus, pipeline_args):
    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).resolve()
    if not group_sizes or len(group_sizes) != len(group_cpus):
        raise ValueError('Each resource group needs a node count and CPU count')
    if any(value <= 0 for value in (*group_sizes, *group_cpus)):
        raise ValueError('Node and CPU counts must be positive')
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f'Output directory must be empty (already exists): {output_dir}')
    pipeline_args = list(pipeline_args)
    if pipeline_args and pipeline_args[0] == '--':
        pipeline_args.pop(0)
    forbidden = {'--input_dir', '--output_dir', '--n_cores', '--passed_dir', '--passed_relax_dir', '--generate', '--gpus'}
    if any(arg.split('=')[0] in forbidden for arg in pipeline_args):
        raise ValueError('Input, output, cores, GPU and copy paths are managed by the coordinator')
    try:
        thresholds = json.loads(pipeline_args[pipeline_args.index('--thresholds') + 1])
    except (ValueError, IndexError) as error:
        raise ValueError('A JSON --thresholds argument is required') from error
    if not isinstance(thresholds, dict) or not thresholds:
        raise ValueError('Thresholds must be a nonempty JSON object')
    for value in thresholds.values():
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('Thresholds must be finite numbers')
    inputs = []
    keys = set()
    for source in sorted(input_dir.iterdir()):
        if not source.is_file() or source.suffix.lower() not in {'.pdb', '.cif', '.mmcif'}:
            continue
        key = canonical_name(source.name)
        if not key or key in keys:
            raise ValueError(f'Duplicate structure name after normalization: {source.name}')
        keys.add(key)
        stat = source.stat()
        inputs.append(dict(name=source.name, source=str(source), key=key,
                           size=stat.st_size, mtime_ns=stat.st_mtime_ns))
    if not inputs:
        raise ValueError(f'No PDB/CIF files in {input_dir}')
    shards = []
    for group, (nodes, cpus) in enumerate(zip(group_sizes, group_cpus)):
        for _ in range(nodes):
            shards.append(dict(rank=len(shards), group=group, cpus=cpus, inputs=[]))
    divisor = math.gcd(*group_cpus)
    slots = [s['rank'] for s in shards for _ in range(s['cpus'] // divisor)]
    for index, item in enumerate(inputs):
        shards[slots[index % len(slots)]]['inputs'].append(item)
    output_dir.mkdir(parents=True, exist_ok=True)
    for shard in shards:
        directory = shard_dir(output_dir, shard['rank']) / 'input'
        directory.mkdir(parents=True)
        for item in shard['inputs']:
            source = Path(item['source'])
            (directory / source.name).symlink_to(source)
            base = source.stem
            sidecars = {f'{base}.txt', f'bonds_{base}.txt'}
            if base.startswith('partial_'):
                sidecars.add(f'bonds_{base[len("partial_"):]}.txt')
            for name in sidecars:
                sidecar = input_dir / name
                link = directory / name
                if sidecar.is_file() and not link.exists():
                    link.symlink_to(sidecar)
    manifest = dict(version=1, run_id=uuid.uuid4().hex, input_dir=str(input_dir),
                    total_inputs=len(inputs), group_sizes=list(group_sizes),
                    group_cpus=list(group_cpus), thresholds=thresholds,
                    pipeline_args=pipeline_args, shards=shards)
    atomic_json(output_dir / 'manifest.json', manifest)
    print(f'Prepared {len(inputs)} inputs across {len(shards)} shards: ' +
          ', '.join(f"{s['rank']}={len(s['inputs'])} ({s['cpus']} CPU)" for s in shards), flush=True)
    return manifest


def read_csv(path):
    if not Path(path).is_file():
        raise IncompleteShard(f'Missing CSV: {path}')
    with Path(path).open(newline='') as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or 'PDB' not in reader.fieldnames:
            raise ValueError(f'Missing PDB column: {path}')
        return list(reader)


def check_coverage(rows, expected, label, normalize=False, recoverable_unexpected=False):
    names = [canonical_name(r['PDB']) if normalize else r['PDB'] for r in rows]
    if len(names) != len(set(names)):
        raise ValueError(f'Duplicate PDB in {label}')
    if set(names) != expected:
        error = ValueError if set(names) - expected and not recoverable_unexpected else IncompleteShard
        raise error(f'{label} coverage mismatch: missing={len(expected - set(names))}, unexpected={len(set(names) - expected)}')


def passes(row, thresholds):
    if record_errors(row) or row.get('Evaluation_Status') == 'failed':
        return False
    return all(float(row[key]) <= value if key in LOWER_IS_BETTER else float(row[key]) >= value
               for key, value in thresholds.items())


def validate_shard(output_dir, manifest, rank):
    shard = manifest['shards'][rank]
    directory = shard_dir(output_dir, rank)
    if not shard['inputs']:
        return [], [], []
    validate_inputs(output_dir, shard)
    expected = {item['key'] for item in shard['inputs']}
    metrics = read_csv(directory / 'all_metrics.csv')
    check_coverage(metrics, expected, f'shard {rank} metrics')
    energy = read_csv(directory / 'energy_results/Energy_results.csv')
    check_coverage(energy, expected, f'shard {rank} energy', normalize=True)
    energy_by_key = {canonical_name(row['PDB']): row for row in energy}
    required = REQUIRED_METRICS | manifest['thresholds'].keys()
    if '--extract_packstat' in manifest['pipeline_args']:
        required.add('Packstat')
    if '--extract_interchain_dslf_energy' in manifest['pipeline_args']:
        required.add('Interchain_Disulfide_Energy')
    if '--run-complex-highfold' in manifest['pipeline_args']:
        required.update({'Complex_iPTM', 'Complex_pTM', 'Complex_PLDDT',
                         'Complex_IPAE_mean', 'Complex_IPAE_min', 'Complex_IPAE_median'})
    for row in metrics:
        errors = record_errors(row) + record_errors(energy_by_key[row['PDB']])
        row['Evaluation_Status'] = 'failed' if errors else 'succeeded'
        row['Failure_Reason'] = '; '.join(dict.fromkeys(errors))
        if errors:
            continue
        if not energy_record_complete(energy_by_key[row['PDB']]):
            raise IncompleteShard(f'Shard {rank}, {row["PDB"]}: missing or nonfinite energy checkpoint values')
        for key in required:
            try:
                valid = math.isfinite(float(row[key]))
            except (KeyError, ValueError, TypeError):
                valid = False
            if not valid:
                raise IncompleteShard(f'Shard {rank}, {row["PDB"]}: missing or nonfinite {key}; inspect worker.log')
    failed = {r['PDB'] for r in metrics if r['Evaluation_Status'] == 'failed'}
    for item in shard['inputs']:
        if item['key'] in failed:
            continue
        relaxed = directory / 'energy_results/relaxed_structures' / (Path(item['name']).stem + '_relaxed.pdb')
        if not relaxed.is_file() or relaxed.stat().st_size == 0:
            raise IncompleteShard(f'Missing or empty relaxed structure: {relaxed}')
    passed = read_csv(directory / 'passed_structures.csv')
    expected_passed = {r['PDB'] for r in metrics if passes(r, manifest['thresholds'])}
    if {row['PDB'] for row in passed} - expected:
        raise ValueError(f'Unknown input in shard {rank} passed structures')
    check_coverage(passed, expected_passed, f'shard {rank} passed structures', recoverable_unexpected=True)
    return metrics, energy, passed


def evaluation_counts(metrics, passed):
    failed = sum(r['Evaluation_Status'] == 'failed' for r in metrics)
    return dict(evaluated=len(metrics), succeeded=len(metrics) - failed, failed=failed,
                passed=len(passed), status='complete_with_failures' if failed else 'complete')


def complete_shard(output_dir, rank):
    manifest = load_manifest(output_dir)
    directory = shard_dir(output_dir, rank)
    (directory / 'COMPLETE.json').unlink(missing_ok=True)
    metrics, _, passed = validate_shard(output_dir, manifest, rank)
    write_csv(directory / 'failed_structures.csv',
              [r for r in metrics if r['Evaluation_Status'] == 'failed'],
              ('PDB', 'Evaluation_Status', 'Failure_Reason'))
    atomic_json(directory / 'COMPLETE.json',
                dict(run_id=manifest['run_id'], rank=rank, **evaluation_counts(metrics, passed),
                     hostname=socket.gethostname()))


def run_worker(output_dir, rank, cpus, pipeline_script):
    output_dir = Path(output_dir).resolve()
    manifest = load_manifest(output_dir)
    if rank < 0 or rank >= len(manifest['shards']):
        raise ValueError(f'Invalid global rank: {rank}')
    shard = manifest['shards'][rank]
    if cpus != shard['cpus']:
        raise ValueError(f'CPU allocation differs from manifest: {cpus} != {shard["cpus"]}')
    directory = shard_dir(output_dir, rank)
    (directory / 'COMPLETE.json').unlink(missing_ok=True)
    validate_inputs(output_dir, shard)
    validate_partial_outputs(output_dir, shard)
    try:
        complete_shard(output_dir, rank)
    except IncompleteShard as error:
        print(f'Worker {rank} continuing incomplete outputs: {error}', flush=True)
    else:
        print(f'Worker {rank}: reused validated outputs; no computation needed', flush=True)
        return
    if shard['inputs']:
        # Slurm's core binding can expose sibling threads: cap actual affinity too.
        allowed = sorted(os.sched_getaffinity(0))
        if len(allowed) < cpus:
            raise ValueError(f'Worker needs {cpus} CPUs but has affinity {allowed}')
        os.sched_setaffinity(0, allowed[:cpus])
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu',
                   JAX_CPU_THREADS=str(cpus), OMP_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   TF_NUM_INTRAOP_THREADS=str(cpus), TF_NUM_INTEROP_THREADS='1',
                   BOND_FLOW_EXTERNAL_SHARD='1')
        pipeline_args = manifest['pipeline_args'].copy()
        threads = min(cpus, int(env.get('HIGHFOLD_CPU_THREADS', '2')))
        if threads < 1:
            raise ValueError('HIGHFOLD_CPU_THREADS must be positive')
        if '--jobs_per_gpu' in pipeline_args:
            position = pipeline_args.index('--jobs_per_gpu') + 1
            jobs = pipeline_args[position]
            jobs = max(1, cpus // threads) if jobs == 'auto' else int(jobs)
            if jobs < 1 or jobs * threads > cpus:
                raise ValueError(f'HighFold {jobs} jobs x {threads} threads exceeds {cpus} CPUs')
            pipeline_args[position] = str(jobs)
        else:
            jobs = 1
        env['JAX_CPU_THREADS'] = str(threads)
        env['TF_NUM_INTRAOP_THREADS'] = str(threads)
        command = [sys.executable, '-u', str(pipeline_script), '--input_dir', str(directory / 'input'),
                   '--output_dir', str(directory), '--n_cores', str(cpus), '--gpus', '',
                   *pipeline_args]
        print(f'Worker {rank} on {socket.gethostname()}: {len(shard["inputs"])} inputs; '
              f'{cpus} CPUs; affinity={sorted(os.sched_getaffinity(0))}', flush=True)
        with (directory / 'worker.log').open('a') as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    complete_shard(output_dir, rank)
    print(f'Worker {rank} complete', flush=True)


def write_csv(path, rows, default_columns=('PDB',)):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row)) or list(default_columns)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def merge(output_dir):
    output_dir = Path(output_dir).resolve()
    (output_dir / 'COMPLETE.json').unlink(missing_ok=True)
    manifest = load_manifest(output_dir)
    metrics, energy, passed = [], [], []
    for shard in manifest['shards']:
        marker = shard_dir(output_dir, shard['rank']) / 'COMPLETE.json'
        if not marker.exists():
            raise ValueError(f'Shard {shard["rank"]} has no complete marker: {marker}')
        status = json.loads(marker.read_text())
        if status['run_id'] != manifest['run_id'] or status['rank'] != shard['rank']:
            raise ValueError(f'Stale completion marker: {marker}')
        shard_metrics, shard_energy, shard_passed = validate_shard(output_dir, manifest, shard['rank'])
        metrics.extend(shard_metrics)
        energy.extend(shard_energy)
        passed.extend(shard_passed)
    expected = {item['key'] for s in manifest['shards'] for item in s['inputs']}
    check_coverage(metrics, expected, 'merged metrics')
    passed_keys = {r['PDB'] for r in passed}
    for kind in ('original', 'relaxed'):
        (output_dir / 'passed' / kind).mkdir(parents=True, exist_ok=True)
    for shard in manifest['shards']:
        for item in shard['inputs']:
            source = Path(item['source'])
            name = source.stem + '_relaxed.pdb'
            if item['key'] not in passed_keys:
                # Remove only generated copies of known inputs revoked by refiltering.
                (output_dir / 'passed/original' / source.name).unlink(missing_ok=True)
                (output_dir / 'passed/relaxed' / name).unlink(missing_ok=True)
                continue
            # Exact manifest identity avoids matching e.g. "0" to "10".
            shutil.copy2(source, output_dir / 'passed/original' / source.name)
            relaxed = shard_dir(output_dir, shard['rank']) / 'energy_results/relaxed_structures' / name
            shutil.copy2(relaxed, output_dir / 'passed/relaxed' / name)
    write_csv(output_dir / 'all_metrics.csv', metrics)
    write_csv(output_dir / 'energy_results/Energy_results.csv', energy)
    write_csv(output_dir / 'passed_structures.csv', passed, metrics[0].keys())
    write_csv(output_dir / 'failed_structures.csv',
              [r for r in metrics if r['Evaluation_Status'] == 'failed'],
              ('PDB', 'Evaluation_Status', 'Failure_Reason'))
    atomic_json(output_dir / 'COMPLETE.json', dict(run_id=manifest['run_id'],
                **evaluation_counts(metrics, passed), shards=len(manifest['shards'])))
    print(f'Merged {len(metrics)} evaluated / {len(passed)} passed: {output_dir}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    prepare_parser = commands.add_parser('prepare')
    prepare_parser.add_argument('--input-dir', required=True)
    prepare_parser.add_argument('--output-dir', required=True)
    prepare_parser.add_argument('--group-sizes', required=True, help='comma separated node counts')
    prepare_parser.add_argument('--group-cpus', required=True, help='comma separated CPUs per node')
    prepare_parser.add_argument('pipeline_args', nargs=argparse.REMAINDER)
    resume_parser = commands.add_parser('resume')
    resume_parser.add_argument('--output-dir', required=True)
    resume_parser.add_argument('--group-sizes', required=True)
    resume_parser.add_argument('--group-cpus', required=True)
    worker_parser = commands.add_parser('worker')
    worker_parser.add_argument('--output-dir', required=True)
    worker_parser.add_argument('--rank-offset', type=int, required=True)
    worker_parser.add_argument('--cpus', type=int, required=True)
    worker_parser.add_argument('--pipeline-script', required=True)
    merge_parser = commands.add_parser('merge')
    merge_parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.input_dir, args.output_dir, [int(n) for n in args.group_sizes.split(',')],
                [int(n) for n in args.group_cpus.split(',')], args.pipeline_args)
    elif args.action == 'resume':
        resume(args.output_dir, [int(n) for n in args.group_sizes.split(',')],
               [int(n) for n in args.group_cpus.split(',')])
    elif args.action == 'worker':
        rank = args.rank_offset + int(os.environ.get('SLURM_PROCID', '0'))
        run_worker(args.output_dir, rank, args.cpus, args.pipeline_script)
    else:
        merge(args.output_dir)


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(f'Worker pipeline failed (exit {error.returncode}); inspect shards/*/worker.log', file=sys.stderr)
        sys.exit(error.returncode or 1)
    except (ValueError, OSError, KeyError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        sys.exit(1)
