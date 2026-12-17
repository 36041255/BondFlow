#!/usr/bin/env python3
"""Reproducibly assemble the published HighFold4 patch over pinned AlphaFold3.

The upstream HF4 repository omits its polymer feature implementation. This helper
adds an explicit compatibility implementation for canonical peptide chains,
including cyclic monomers and peptide-receptor complexes. It does not claim to
recover unpublished upstream source. The provenance marker only enables model
topologies and complex inference after real smoke tests.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

HF4_REVISION = 'f2eea2ba37ecdb057608ac412f969af445d280d4'
AF3_REVISION = 'c7a1ad5c5104ac92c9d256d4c0dbba310b3024df'
WEIGHTS_URL = 'https://storage.googleapis.com/alphafold3/af3.bin.zst'
PATCH_ID = 'bondflow-polymer-v2'
WEIGHTS_SIZE = 1020545840
# Pinned after full download matched official GCS CRC32C 0h6mjg==.
WEIGHTS_SHA256 = '74d0258616917cd122f5eab6d076afe4a8930e96823851e65e4f777dfb1f33ff'
WEIGHTS_UNCOMPRESSED_SHA256 = 'df8bbf2621f17dd3ee21c2a921e84a50bc2b80cdc0c7971cb915c2826fee1f9b'


def polymer_bond_features(fold_input, batch):
    """Map explicit same-chain cyclic peptide pairs onto unpadded CA tokens.

    Adjacent backbone bonds are already represented by AF3 relative positions and
    are deliberately not synthesized here. Unsupported/cropped/ambiguous mappings
    raise errors rather than dropping a requested connection.
    """
    import numpy as np
    chains = sorted(fold_input.chains, key=lambda chain: chain.id)
    if not chains or len({chain.id for chain in chains}) != len(chains):
        raise ValueError('compatibility polymer bond features need unique protein chain IDs')
    residues = np.asarray(batch['residue_index'])
    valid = np.asarray(batch['seq_mask'], dtype=bool)
    asym = np.asarray(batch['asym_id'])
    observed_asym_ids = np.unique(asym[valid])
    if len(observed_asym_ids) != len(chains):
        raise ValueError('incomplete or ambiguous multichain token mapping')
    chain_asym = {chain.id: int(asym_id) for chain, asym_id in zip(chains, observed_asym_ids, strict=True)}
    chain_by_id = {chain.id: chain for chain in chains}
    idxs = np.zeros((len(residues), 2), dtype=np.int32)
    mask = np.zeros((len(residues), 2), dtype=bool)
    bonds = fold_input.bonded_atom_pairs or []
    if len(bonds) > len(residues):
        raise ValueError('too many explicit polymer bonds')
    for i, pair in enumerate(bonds):
        if pair[0][0] != pair[1][0] or pair[0][0] not in chain_by_id:
            raise ValueError(f'polymer bonds must be internal to a known protein chain: {pair}')
        chain_id = pair[0][0]
        chain = chain_by_id[chain_id]
        endpoints = set((int(atom[1]), atom[2]) for atom in pair)
        head_tail = endpoints == {(1, 'N'), (len(chain.sequence), 'C')}
        disulfide = all(atom[2] == 'SG' and 1 <= atom[1] <= len(chain.sequence)
                        and chain.sequence[atom[1] - 1] == 'C' for atom in pair)
        if not head_tail and not disulfide:
            raise ValueError(f'unsupported polymer atom mapping: {pair}')
        for j, (chain_id, res_id, _) in enumerate(pair):
            matches = np.flatnonzero(valid & (asym == chain_asym[chain_id]) & (residues == res_id))
            if len(matches) != 1:
                raise ValueError(f'incomplete or ambiguous polymer token mapping: {pair}')
            idxs[i, j] = matches[0]
            mask[i, j] = True
    return {'tokens_to_polymer_bonds:gather_idxs': idxs,
            'tokens_to_polymer_bonds:gather_mask': mask,
            'tokens_to_polymer_bonds:input_shape': np.asarray([len(residues)], dtype=np.int32)}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, destination):
    destination = Path(destination)
    temporary = destination.with_name(destination.name + '.partial')
    subprocess.run(['curl', '-L', '--fail', '--retry', '3', '--connect-timeout', '20',
                    '--max-time', '1800', url, '-o', str(temporary)], check=True)
    temporary.replace(destination)



def download_ranges(url, destination, expected_size, workers=16):
    """Download independently validated HTTP byte ranges, then atomically join."""
    destination = Path(destination)
    with tempfile.TemporaryDirectory(prefix='hf4-download-', dir=destination.parent) as directory:
        parts = [Path(directory) / str(i) for i in range(workers)]
        def get(index):
            start, end = expected_size * index // workers, expected_size * (index + 1) // workers - 1
            subprocess.run(['curl', '-L', '--fail', '--retry', '3', '--connect-timeout', '20',
                            '--max-time', '1800', '--range', f'{start}-{end}', url,
                            '-o', str(parts[index])], stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE, check=True)
            if parts[index].stat().st_size != end - start + 1:
                raise ValueError(f'HTTP range size mismatch for part {index}')
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(get, range(workers)))
        temporary = destination.with_name(destination.name + '.partial')
        with temporary.open('wb') as output:
            for part in parts:
                with part.open('rb') as source:
                    shutil.copyfileobj(source, output, length=4*1024*1024)
        temporary.replace(destination)


def source_archive(repository, revision, destination):
    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory) / 'source.tar.gz'
        download(f'https://codeload.github.com/{repository}/tar.gz/{revision}', archive)
        with tarfile.open(archive) as handle:
            members = handle.getmembers()
            prefix = members[0].name.split('/')[0] + '/'
            for member in members:
                if member.name.startswith(prefix) and member.name[len(prefix):]:
                    member.name = member.name[len(prefix):]
                    handle.extract(member, destination, filter='data')


def replace_once(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f'pinned source patch context mismatch in {path}: {old[:90]!r}')
    path.write_text(text.replace(old, new))


def apply_compatibility_patch(root):
    package = root / 'src/alphafold3'
    compat = package / 'highfold4_compat.py'
    compat.write_text('"""BondFlow explicit multichain compatibility patch; see setup_highfold4.py."""\n'
                      + inspect.getsource(polymer_bond_features))
    feature_file = package / 'model/features.py'
    feature_file.write_text(feature_file.read_text() + '''

@dataclasses.dataclass(frozen=True)
class PolymerBondInfo:
  """Explicit cyclic peptide polymer bond gathers for HighFold4's network."""
  tokens_to_polymer_bonds: atom_layout.GatherInfo

  @classmethod
  def from_data_dict(cls, batch):
    return cls(tokens_to_polymer_bonds=atom_layout.GatherInfo.from_dict(
        batch, key_prefix='tokens_to_polymer_bonds'))

  def as_data_dict(self):
    return self.tokens_to_polymer_bonds.as_dict(key_prefix='tokens_to_polymer_bonds')

jax.tree_util.register_dataclass(
    PolymerBondInfo,
    data_fields=[f.name for f in dataclasses.fields(PolymerBondInfo)],
    meta_fields=[],
)
''')
    batch_file = package / 'model/feat_batch.py'
    replace_once(batch_file, '  msa: features.MSA\n',
                 '  polymer_bond_info: features.PolymerBondInfo\n  msa: features.MSA\n')
    replace_once(batch_file, '        msa=features.MSA.from_data_dict(batch),',
                 '        polymer_bond_info=features.PolymerBondInfo.from_data_dict(batch),\n'
                 '        msa=features.MSA.from_data_dict(batch),')
    replace_once(batch_file, '        **self.msa.as_data_dict(),',
                 '        **self.polymer_bond_info.as_data_dict(),\n        **self.msa.as_data_dict(),')
    # WholePdbPipeline constructs Batch before the bridge attaches actual pairs.
    pipeline = package / 'model/pipeline/pipeline.py'
    replace_once(pipeline, 'from alphafold3.model import features',
                 'from alphafold3.model import features\nfrom alphafold3.model.atom_layout import atom_layout')
    replace_once(pipeline, '        polymer_ligand_bond_info=polymer_ligand_bond_info,',
                 '''        polymer_bond_info=features.PolymerBondInfo(
            tokens_to_polymer_bonds=atom_layout.GatherInfo(
                gather_idxs=np.zeros((padded_token_length, 2), dtype=np.int32),
                gather_mask=np.zeros((padded_token_length, 2), dtype=bool),
                input_shape=np.array([padded_token_length], dtype=np.int32))),
        polymer_ligand_bond_info=polymer_ligand_bond_info,''')
    featurisation = package / 'data/featurisation.py'
    replace_once(featurisation, '    verbose: bool = False,\n',
                 '    verbose: bool = False,\n    use_bonds: bool = True,\n    use_offsets: bool = False,\n')
    replace_once(featurisation, '  validate_fold_input(fold_input)',
                 '''  if use_offsets:
    raise ValueError('unpublished HighFold4 cyclic offset implementation is unavailable')
  from alphafold3.highfold4_compat import polymer_bond_features
  validate_fold_input(fold_input)''')
    replace_once(featurisation, '    batches.append(batch)',
                 '''    batch.update(polymer_bond_features(fold_input, batch))
    batches.append(batch)''')
    relative = package / 'model/network/featurization.py'
    replace_once(relative, '    max_relative_chain: int,\n',
                 '    max_relative_chain: int,\n    enable_cyclic_offset: bool = False,\n')
    replace_once(relative, '  rel_feats = []',
                 '''  if enable_cyclic_offset:
    raise ValueError('unpublished HighFold4 cyclic offset implementation is unavailable')
  rel_feats = []''')


def verify_compatibility_patch(root):
    """Verify the deployed multichain bridge before recording v2 support."""
    package = Path(root) / 'src/alphafold3'
    relative_checks = {
        'data/featurisation.py': (
            'use_bonds: bool = True', 'use_offsets: bool = False',
            'polymer_bond_features', 'batch.update(polymer_bond_features(fold_input, batch))',
        ),
        'model/features.py': ('class PolymerBondInfo:', 'tokens_to_polymer_bonds: atom_layout.GatherInfo'),
        'model/feat_batch.py': (
            'polymer_bond_info: features.PolymerBondInfo',
            'polymer_bond_info=features.PolymerBondInfo.from_data_dict(batch)',
        ),
        'model/pipeline/pipeline.py': (
            'tokens_to_polymer_bonds=atom_layout.GatherInfo(',
            'gather_idxs=np.zeros((padded_token_length, 2), dtype=np.int32)',
        ),
        'model/network/featurization.py': (
            'enable_cyclic_offset: bool = False',
            'unpublished HighFold4 cyclic offset implementation is unavailable',
        ),
    }
    compat_path = package / 'highfold4_compat.py'
    expected_compat = ('"""BondFlow explicit multichain compatibility patch; see setup_highfold4.py."""\n'
                      + inspect.getsource(polymer_bond_features))
    if not compat_path.is_file() or compat_path.read_text() != expected_compat:
        raise ValueError('HighFold4 multichain compatibility helper does not match this setup version')
    paths = {'highfold4_compat.py': compat_path}
    for relative, expected in relative_checks.items():
        path = package / relative
        if not path.is_file():
            raise ValueError(f'HighFold4 multichain patch file missing: {relative}')
        source = path.read_text()
        missing = [fragment for fragment in expected if fragment not in source]
        if missing:
            raise ValueError(f'HighFold4 multichain patch is incomplete in {relative}: {missing}')
        paths[relative] = path
    return {f'src/alphafold3/{relative}': sha256(path) for relative, path in paths.items()}


def assemble(args):
    root = args.root.resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError(f'refusing to overwrite populated source root {root}')
    root.mkdir(parents=True, exist_ok=True)
    if args.base_source:
        revision = subprocess.check_output(['git', '-C', str(args.base_source), 'rev-parse', 'HEAD'], text=True).strip()
        if revision != AF3_REVISION:
            raise ValueError(f'AF3 source revision mismatch: {revision}')
        with tempfile.TemporaryFile() as archive:
            subprocess.run(['git', '-C', str(args.base_source), 'archive', AF3_REVISION], stdout=archive, check=True)
            archive.seek(0)
            with tarfile.open(fileobj=archive) as source:
                source.extractall(root, filter='data')
    else:
        source_archive('google-deepmind/alphafold3', AF3_REVISION, root)
    with tempfile.TemporaryDirectory() as patch_dir:
        source_archive('hongliangduan/HighFold4', HF4_REVISION, patch_dir)
        shutil.copytree(Path(patch_dir) / 'alphafold3', root, dirs_exist_ok=True)
    for name in ('LICENSE', 'OUTPUT_TERMS_OF_USE.md', 'WEIGHTS_PROHIBITED_USE_POLICY.md', 'WEIGHTS_TERMS_OF_USE.md'):
        shutil.copy2(root / name, root / 'src/alphafold3' / name)
    before = {str(p.relative_to(root)): sha256(p) for p in root.rglob('*.py')}
    apply_compatibility_patch(root)
    after = {str(p.relative_to(root)): sha256(p) for p in root.rglob('*.py')}
    provenance = dict(highfold4_revision=HF4_REVISION, alphafold3_revision=AF3_REVISION,
                      compatibility_patch=PATCH_ID, supported_topologies=[],
                      implementation_note='Explicit same-chain cyclic peptide bond embeddings support multichain AF3 inputs; upstream feature files are unavailable; offsets disabled.',
                      complex_supported=False,
                      compatibility_changes={name: dict(before=before.get(name), after=digest)
                                             for name,digest in after.items() if before.get(name) != digest})
    (root / 'highfold4_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    return provenance


def configure_environment(args):
    prefix = args.prefix.resolve()
    if not (prefix / 'bin/python').is_file():
        if not args.clone_env:
            raise ValueError('--clone-env is required to create the isolated environment')
        subprocess.run([args.conda, 'create', '-y', '--prefix', str(prefix), '--clone', str(args.clone_env)], check=True)
    python = str(prefix / 'bin/python')
    # Disable the cloned editable import hook: it otherwise beats PYTHONPATH
    # and silently imports the original unpatched AF3 source. Rename only inside
    # the isolated clone; never rewrite potentially hardlinked source files.
    for hook in prefix.glob('lib/python*/site-packages/*alphafold3*.pth'):
        hook.rename(hook.with_suffix('.pth.disabled'))
    # Keep compatible native extension and built CCD in this isolated source tree.
    source_site = prefix / 'lib/python3.12/site-packages/alphafold3'
    destination = args.root / 'src/alphafold3'
    for native in source_site.glob('cpp*.so'):
        shutil.copy2(native, destination / native.name)
    if not list(destination.glob('cpp*.so')):
        raise ValueError('compatible Python 3.12 AF3 native extension not found in cloned environment')
    if args.ccd_source:
        for name in ('ccd.pickle', 'chemical_component_sets.pickle'):
            shutil.copy2(args.ccd_source / name, destination / 'constants/converters' / name)
    else:
        subprocess.run([python, '-c', 'from alphafold3.build_data import build_data; build_data()'],
                       env=dict(__import__('os').environ, PYTHONPATH=str(args.root.resolve() / 'src'), PYTHONNOUSERSITE='1'), check=True)
    # PYTHONPATH is always supplied by the adapter, avoiding edits to shared AF3.
    subprocess.run([python, '-c', 'import jax; from alphafold3.model import feat_batch; '
                    'from alphafold3.data import featurisation; '
                    f'assert feat_batch.__file__.startswith({str(args.root.resolve())!r}); '
                    'print(jax.__version__, feat_batch.__file__)'],
                   env=dict(__import__('os').environ, PYTHONPATH=str(args.root.resolve() / 'src'), PYTHONNOUSERSITE='1'), check=True)
    provenance_path = args.root / 'highfold4_provenance.json'
    provenance = json.loads(provenance_path.read_text())
    provenance['python'] = python
    provenance['runtime_assets'] = {str(p.relative_to(args.root)): sha256(p)
                                  for p in destination.rglob('*')
                                  if p.is_file() and p.suffix in ('.so', '.pickle')}
    provenance_path.write_text(json.dumps(provenance, indent=2) + '\n')


def download_weights(model_dir):
    model_dir.mkdir(parents=True, exist_ok=True)
    compressed, weights = model_dir / 'af3.bin.zst', model_dir / 'af3.bin'
    if not compressed.exists():
        download_ranges(WEIGHTS_URL, compressed, WEIGHTS_SIZE)
    if compressed.stat().st_size != WEIGHTS_SIZE:
        raise ValueError(f'official AF3 compressed weight size mismatch (expected {WEIGHTS_SIZE} bytes)')
    compressed_sha256 = sha256(compressed)
    if compressed_sha256 != WEIGHTS_SHA256:
        raise ValueError('official AF3 compressed weight checksum mismatch')
    if not weights.exists():
        import zstandard
        with compressed.open('rb') as source, weights.with_suffix('.partial').open('wb') as output:
            zstandard.ZstdDecompressor().copy_stream(source, output)
        weights.with_suffix('.partial').replace(weights)
    weights_sha256 = sha256(weights)
    if weights_sha256 != WEIGHTS_UNCOMPRESSED_SHA256:
        raise ValueError('decompressed official AF3 weight checksum mismatch')
    (model_dir / 'download_provenance.json').write_text(json.dumps(dict(
        url=WEIGHTS_URL, compressed_size=compressed.stat().st_size,
        compressed_sha256=compressed_sha256, weights_size=weights.stat().st_size,
        weights_sha256=weights_sha256), indent=2) + '\n')



def smoke(args):
    """Run real monomer and receptor-peptide inference before enabling support."""
    import os
    import numpy as np
    from BondFlow.experiment.model_eval.highfold4 import (make_input, make_complex_input,
        _top_prediction, _read_ca, ca_rmsd, complex_pose_rmsd)
    root, output = args.root.resolve(), args.smoke_output.resolve()
    verify_compatibility_patch(root)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'refusing stale smoke outputs: {output}')
    inputs = output / 'inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    sequence = 'ACGGCG'
    cases = [('linear', []),
             ('head_to_tail', [dict(res1=6,atom1='C',res2=1,atom2='N',type='head_to_tail')]),
             ('disulfide', [dict(res1=2,atom1='SG',res2=5,atom2='SG',type='disulfide')])]
    for name, bonds in cases:
        inp = make_input(dict(design_id=name,sequence=sequence,bonds=bonds,topology_status='known'))
        (inputs / f'{name}.json').write_text(json.dumps(inp, indent=2) + '\n')
    complex_record = dict(design_id='complex_head_to_tail', sequence=sequence,
        bonds=cases[1][1], topology_status='known')
    complex_input = make_complex_input(complex_record, receptor_chains=[
        dict(source_chain='R', sequence='ACGD')])
    (inputs / 'complex_head_to_tail.json').write_text(json.dumps(complex_input, indent=2) + '\n')
    cmd = [str(args.prefix.resolve() / 'bin/python'), str(root / 'run_alphafold.py'),
           f'--input_dir={inputs}', f'--output_dir={output / "prediction"}',
           f'--model_dir={args.model_dir.resolve()}', '--run_data_pipeline=false',
           '--use_bonds=true', '--use_offsets=false', '--num_recycles=1',
           '--num_diffusion_samples=1', f'--buckets={getattr(args, "smoke_bucket", 256)}', '--flash_attention_implementation=xla']
    env = dict(os.environ, PYTHONPATH=str(root / 'src'), PYTHONNOUSERSITE='1',
               CUDA_VISIBLE_DEVICES=str(args.gpu), XLA_PYTHON_CLIENT_PREALLOCATE='false')
    env['XLA_FLAGS'] = env.get('XLA_FLAGS', '') + ' --xla_gpu_enable_triton_gemm=false'
    (output / 'smoke_command.json').write_text(json.dumps(cmd, indent=2) + '\n')
    with (output / 'predictor.log').open('w') as log:
        subprocess.run(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return validate_smoke(args)


def validate_smoke(args):
    """Validate completed real inference artifacts before enabling topology use."""
    import numpy as np
    from BondFlow.experiment.model_eval.highfold4 import (
        _top_prediction, _read_ca, ca_rmsd, complex_pose_rmsd,
    )
    root, output = args.root.resolve(), args.smoke_output.resolve()
    log = output / 'predictor.log'
    if not log.is_file() or 'Done running 4 fold jobs.' not in log.read_text():
        raise ValueError('real three-monomer and one-complex inference did not finish successfully')
    sequence = 'ACGGCG'
    cases = []
    for name in ('linear', 'head_to_tail', 'disulfide'):
        inp = json.loads((output / 'inputs' / f'{name}.json').read_text())
        if inp['sequences'] != [{'protein': {'id': 'A', 'sequence': sequence,
                'unpairedMsa': '', 'pairedMsa': '', 'templates': []}}]:
            raise ValueError('smoke input was not a sequence-only monomer')
        expected_pairs = {'linear': [],
            'head_to_tail': [[['A', 6, 'C'], ['A', 1, 'N']]],
            'disulfide': [[['A', 2, 'SG'], ['A', 5, 'SG']]]}[name]
        if inp.get('bondedAtomPairs') != expected_pairs:
            raise ValueError(f'smoke topology mapping mismatch: {name}')
        cases.append((name, inp['bondedAtomPairs']))
    complex_input = json.loads((output / 'inputs' / 'complex_head_to_tail.json').read_text())
    complex_chains = [item['protein'] for item in complex_input['sequences']]
    if [(chain['id'], chain['sequence']) for chain in complex_chains] != [('A', 'ACGD'), ('B', sequence)]:
        raise ValueError('smoke input was not a sequence-only receptor-peptide complex')
    if complex_input.get('bondedAtomPairs') != [[['B', 6, 'C'], ['B', 1, 'N']]]:
        raise ValueError('smoke complex topology was not mapped to the peptide chain')
    generated = np.array([[i*3., (i%2)*2., (i%3)] for i in range(len(sequence))])
    results = []
    for name, bonds in cases:
        prediction = _top_prediction(output / 'prediction' / name)
        coords, confidence = _read_ca(prediction, 'A', sequence)
        if not np.isfinite(confidence).all() or ((confidence < 0) | (confidence > 100)).any():
            raise ValueError('invalid monomer CA PLDDT')
        results.append(dict(topology=name, sequence=sequence, bonds=bonds,
                            scRMSD=ca_rmsd(generated, coords), PLDDT=float(confidence.mean()),
                            refolded_path=str(prediction), sha256=sha256(prediction)))
    prediction = _top_prediction(output / 'prediction' / 'complex_head_to_tail')
    receptor, _ = _read_ca(prediction, 'A', 'ACGD')
    peptide, confidence = _read_ca(prediction, 'B', sequence)
    generated_receptor = np.array([[i*3., (i%2)*2., (i%3)] for i in range(4)])
    generated_peptide = np.array([[i*3.+10, (i%2)*2., (i%3)] for i in range(len(sequence))])
    if not np.isfinite(confidence).all() or ((confidence < 0) | (confidence > 100)).any():
        raise ValueError('invalid complex peptide CA PLDDT')
    results.append(dict(topology='complex_head_to_tail', receptor_sequences=['ACGD'],
        sequence=sequence, bonds=complex_input['bondedAtomPairs'],
        complex_scRMSD=complex_pose_rmsd(generated_receptor, receptor,
            generated_peptide, peptide), complex_PLDDT=float(confidence.mean()),
        refolded_path=str(prediction), sha256=sha256(prediction)))
    (output / 'smoke_results.json').write_text(json.dumps(results, indent=2) + '\n')
    marker = root / 'highfold4_provenance.json'
    provenance = json.loads(marker.read_text())
    fingerprints = verify_compatibility_patch(root)
    provenance['compatibility_patch'] = PATCH_ID
    provenance['implementation_note'] = (
        'Explicit same-chain cyclic polymer bond embeddings support monomer and multichain '
        'protein-peptide inputs; upstream feature files are unavailable; offsets disabled.')
    provenance['deployed_compatibility_sha256'] = fingerprints
    changes = provenance.setdefault('compatibility_changes', {})
    for relative, digest in fingerprints.items():
        entry = changes.setdefault(relative, {'before': None})
        entry['after'] = digest
    provenance['compatibility_changes'] = changes
    provenance['supported_topologies'] = [r['topology'] for r in results]
    provenance['complex_supported'] = True
    provenance['smoke_results'] = str(output / 'smoke_results.json')
    provenance['smoke_artifacts'] = {str(p.relative_to(output)): sha256(p)
        for p in [output / 'predictor.log', output / 'smoke_results.json']
        + sorted((output / 'inputs').glob('*.json'))}
    provenance['smoke_artifacts'].update({
        str(Path(r['refolded_path']).relative_to(output)): r['sha256'] for r in results})
    command_file = output / 'smoke_command.json'
    provenance['smoke_command'] = json.loads(command_file.read_text()) if command_file.exists() else None
    marker.write_text(json.dumps(provenance, indent=2) + '\n')
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    shared_root = Path(os.environ.get('BONDFLOW_SHARED_ROOT', '/home/public/BondFlow'))
    conda_root = Path(os.environ.get('BONDFLOW_CONDA_ROOT', '/home/xjt/.conda/envs'))
    parser.add_argument('--root', type=Path, default=shared_root / 'external/HighFold4')
    parser.add_argument('--prefix', type=Path, default=conda_root / 'HighFold4')
    parser.add_argument('--base-source', type=Path)
    parser.add_argument('--clone-env', type=Path)
    parser.add_argument('--ccd-source', type=Path)
    parser.add_argument('--conda', default='conda')
    parser.add_argument('--model-dir', type=Path, default=shared_root / 'external/models/alphafold3')
    parser.add_argument('--download-weights', action='store_true')
    parser.add_argument('--skip-assemble', action='store_true')
    parser.add_argument('--skip-environment', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Run real linear/head-tail/disulfide monomer plus head-tail complex inference')
    parser.add_argument('--smoke-output', type=Path, default=shared_root / 'external/HighFold4-smoke/inference')
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--smoke-bucket', type=int, default=256)
    parser.add_argument('--validate-smoke', action='store_true', help='Validate already-completed real smoke outputs')
    args = parser.parse_args(argv)
    if not args.skip_assemble:
        assemble(args)
    if not args.skip_environment:
        configure_environment(args)
    if args.download_weights:
        download_weights(args.model_dir)
    if args.smoke:
        smoke(args)
    elif args.validate_smoke:
        validate_smoke(args)
    print(f'Assembled source: {args.root.resolve()}. Topologies require real inference validation before use.')


if __name__ == '__main__':
    main()
