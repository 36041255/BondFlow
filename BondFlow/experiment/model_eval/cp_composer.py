"""CP-Composer checkpoint adapter with explicit, verified covalent closure.

Only receptor geometry, a pocket and peptide length enter the released model.
The native ligand is replaced by zero-coordinate glycine placeholders. The
upstream random-condition selector is replaced at runtime with fixed endpoints;
the released weights and source remain unchanged.
"""
from copy import deepcopy
from functools import partial
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from Bio import PDB
from Bio.Data.PDBData import protein_letters_3to1_extended

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = 'BondFlow.experiment.model_eval'

from .benchmark_topologies import resolve_topology_plan, sample_topology_spec, topology_seed
from .benchmark_structures import read_peptide
from .benchmark_gpu_pool import run_gpu_pool


def _structure(path):
    return PDB.PDBParser(QUIET=True).get_structure(Path(path).stem, str(path))


def _residues(chain):
    return [r for r in chain if PDB.is_aa(r, standard=True) and all(a in r for a in ('N','CA','C','O'))]


def prepare_case(pdb_path, case, config, output_dir):
    """Write a one-case PromptDataset mmap without native ligand coordinates."""
    output = Path(output_dir).resolve()
    model = _structure(pdb_path)[0]
    chains = {c.id: _residues(c) for c in model}
    chains = {c:r for c,r in chains.items() if r}
    peptide = case.get('peptide_chain', config.get('peptide_chain')) or min(chains, key=lambda c:len(chains[c]))
    if peptide not in chains:
        raise ValueError(f'Explicit peptide chain missing protein residues: {peptide}')
    receptor = case['receptor_chains'] if 'receptor_chains' in case else [c for c in chains if c != peptide]
    if not isinstance(receptor,(list,tuple)) or not receptor:
        raise ValueError('Receptor chains must be a nonempty list of chain IDs')
    if any(not isinstance(c,str) for c in receptor):
        raise ValueError('Receptor chain IDs must be strings')
    if len(set(receptor)) != len(receptor):
        raise ValueError('Explicit receptor chains contain duplicates')
    if peptide in receptor:
        raise ValueError('Peptide chain overlaps explicit receptor chains')
    missing = [c for c in receptor if c not in chains]
    if missing:
        raise ValueError(f'Explicit receptor chains missing protein residues: {missing}')
    receptor = list(receptor)
    native = chains[peptide]
    length = int(case.get('length', config.get('length', len(native))))
    topology = case.get('topology', config.get('topology', 'head_tail'))
    if topology not in ('head_tail','disulfide'):
        raise ValueError(f'Unsupported CP-Composer topology: {topology}')
    bonds = deepcopy(case.get('bonds', config.get('bonds', [])))
    if topology == 'head_tail' and not bonds:
        bonds = [dict(res1=1,atom1='N',res2=length,atom2='C',type='head_tail')]
    if topology == 'disulfide' and not bonds:
        bonds = sample_topology_spec('disulfide', length, case.get('seed', config.get('seed', 2021)))['bonds']
    if length < 4:
        raise ValueError('CP-Composer requires at least four peptide residues')
    for b in bonds:
        if not 1 <= int(b['res1']) <= length or not 1 <= int(b['res2']) <= length or b['res1'] == b['res2']:
            raise ValueError('Covalent bond endpoint outside peptide length')
        if topology == 'disulfide' and (b.get('type') != topology or b['atom1'] != 'SG' or b['atom2'] != 'SG'):
            raise ValueError('Disulfide topology requires Cys SG-SG pairs')
        if topology == 'head_tail' and {(int(b['res1']),b['atom1']),(int(b['res2']),b['atom2'])} != {(1,'N'),(length,'C')}:
            raise ValueError('Head-to-tail topology requires terminal N-C bond')
    rec_res = [(c,r) for c in receptor for r in chains[c]]
    native_xyz = np.array([a.coord for r in native for a in r if a.element != 'H'])
    pocket = []
    for i,(_,r) in enumerate(rec_res):
        xyz = np.array([a.coord for a in r if a.element != 'H'])
        if np.min(np.linalg.norm(xyz[:,None]-native_xyz[None,:],axis=-1)) <= float(config.get('pocket_distance',10.0)):
            pocket.append(i)
    if len(pocket) < 3:
        raise ValueError('Pocket needs at least three receptor residues')
    def block(r):
        return [r.resname, [[a.name,a.coord.astype(float).tolist(),a.element,None] for a in r if a.element != 'H'],list(r.id[1:])]
    rec = [block(r) for _,r in rec_res]
    lig = [['GLY',[[a,[0.,0.,0.],a[0],None] for a in ('N','CA','C','O')],[i+1,' ']] for i in range(length)]
    processed = output/'processed'
    processed.mkdir(parents=True,exist_ok=True)
    payload = gzip.compress(json.dumps([rec,lig]).encode(),mtime=0)
    (processed/'data.bin').write_bytes(payload)
    target = Path(pdb_path).stem
    props = [len(rec),length,sum(len(b[1]) for b in rec),length*4,'A','B',
             ''.join(protein_letters_3to1_extended[r.resname] for _,r in rec_res),'G'*length,0,','.join(map(str,pocket))]
    (processed/'index.txt').write_text('\t'.join(map(str,[target,0,len(payload)]+props))+'\n')
    # Preserve PromptDataset.get_summary's reference-path contract using only
    # synthetic ligand atoms. Restore original receptor chain IDs for relaxation.
    synthetic = deepcopy(model)
    for c in list(synthetic):
        synthetic.detach_child(c.id)
    rec_chain = PDB.Chain.Chain('A')
    for i,(_,r) in enumerate(rec_res):
        residue = deepcopy(r);residue.detach_parent();residue.id = (' ',i,' ')
        rec_chain.add(residue)
    lig_chain = PDB.Chain.Chain('B')
    for i in range(length):
        residue = PDB.Residue.Residue((' ',i,' '),'GLY',' ')
        for j,name in enumerate(('N','CA','C','O')):
            residue.add(PDB.Atom.Atom(name,np.zeros(3),0,1,' ',name.rjust(4),j,element=name[0]))
        lig_chain.add(residue)
    synthetic.add(rec_chain);synthetic.add(lig_chain)
    (output/'pdbs').mkdir(exist_ok=True)
    reference = output/'pdbs'/(target+'.pdb')
    writer = PDB.PDBIO();writer.set_structure(synthetic);writer.save(str(reference))
    metadata = dict(target_id=target,source_pdb=str(Path(pdb_path).resolve()),peptide_chain=peptide,
                    receptor_chains=receptor,length=length,topology=topology,bonds=bonds,mmap_dir=str(processed),
                    randomize_bond_sites=bool(case.get('randomize_bond_sites', False)),
                    design_prefix=str(case.get('design_prefix', '')),
                    synthetic_reference_pdb=str(reference),
                    receptor_mapping=[dict(chain=c,residue=list(r.id)) for c,r in rec_res],pocket_indices=pocket)
    (output/'preparation.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return metadata


def make_condition(diffusion, topology, bonds):
    """Use fixed one-based peptide endpoints instead of resampling every step."""
    import torch
    def condition(atom_gt,batch_ids,mask_generate,X_true,atom_mask):
        first, second = [], []
        for batch in torch.unique(batch_ids):
            positions = torch.nonzero((batch_ids == batch) & mask_generate,as_tuple=True)[0]
            for bond in bonds:
                first.append(positions[int(bond['res1'])-1])
                second.append(positions[int(bond['res2'])-1])
        a,b = torch.stack(first),torch.stack(second)
        indices = torch.unique(torch.cat([a,b]),sorted=True)
        features = torch.zeros((len(mask_generate),20),device=atom_gt.device)
        if topology == 'disulfide':
            features[indices,4] = 1
        edges = torch.cat([torch.stack([a,b]),torch.stack([b,a])],dim=1)
        distances = torch.full((edges.shape[1],),3.8,device=atom_gt.device)
        attrs = diffusion.guidance_dist_rbf(distances).view(edges.shape[1],-1)
        return indices,features,edges,attrs
    return condition


def validate_closure(pdb_path, peptide_chain, bonds):
    """Require physically plausible endpoint distances and explicit connectivity."""
    structure = _structure(pdb_path)
    residues = _residues(structure[0][peptide_chain])
    distances = []
    connects = set()
    for line in Path(pdb_path).read_text().splitlines():
        if line.startswith('CONECT'):
            ids = [int(line[i:i+5]) for i in range(6,len(line),5) if line[i:i+5].strip()]
            connects.update(frozenset((ids[0],i)) for i in ids[1:])
    for bond in bonds:
        try:
            r,s = residues[int(bond['res1'])-1],residues[int(bond['res2'])-1]
            a,b = r[bond['atom1']],s[bond['atom2']]
        except (IndexError,KeyError) as exc:
            raise ValueError('closure endpoint atom missing') from exc
        if bond['type'] == 'disulfide' and (r.resname != 'CYS' or s.resname != 'CYS'):
            raise ValueError('closure requires generated cysteines at specified positions')
        distance = float(a-b)
        lower,upper = (1.7,2.5) if bond['type'] == 'disulfide' else (1.1,1.8)
        if not lower <= distance <= upper:
            raise ValueError(f'closure distance {distance:.3f} A outside [{lower},{upper}]')
        if frozenset((a.serial_number,b.serial_number)) not in connects:
            raise ValueError('closure CONECT record missing')
        distances.append(distance)
    if not bonds:
        raise ValueError('No closure bonds supplied')
    return distances


def preserve_failed_closure(row, final, precursor, exception):
    """Keep any parseable candidate eligible for metrics, independently of closure."""
    message = f'{type(exception).__name__}: {exception}'
    row.update(error=message, closure_status='failed', closure_error=message)
    for path in (Path(final), Path(precursor)):
        if not path.is_file():
            continue
        try:
            observed = read_peptide(path, row['peptide_chain'])
            if observed['sequence'] != row['sequence']:
                continue
            row.update(status='ok', structure_path=str(path), structure_stage='closure_failed_candidate')
            # Intended topology is explicit even when its geometry fails.
            bonds = row['bonds']
            if any(bond['type'] == 'disulfide' and
                   any(row['sequence'][bond[key] - 1] != 'C' for key in ('res1', 'res2')) for bond in bonds):
                row.update(topology_status='invalid', bonds=[])
            else:
                row['topology_type'] = row['planned_topology']
                path.with_suffix('.topology.json').write_text(json.dumps({'bonds': bonds}) + '\n')
            return
        except (ValueError, IndexError, KeyError):
            continue


def make_relaxer(relaxer_class, config, unit):
    # OpenMM 8 requires force units; upstream's kcal/mol default has no length.
    return relaxer_class(max_iterations=int(config.get('relax_iterations',10000)),
                         stiffness=float(config.get('relax_stiffness',0.1)),
                         tolerance=float(config.get('relax_tolerance',1.0))*unit.kilojoules_per_mole/unit.nanometer)


def configure_standard_forcefield(base_module, output_dir):
    # Upstream CYSC uses sulfur type S and silently has no S-S bond force.
    # CHARMM's built-in DISU patch uses SM, with a real 2.029 A S-S bond.
    path = Path(output_dir)/'charmm_only.xml'
    path.write_text('<ForceField/>\n')
    base_module.custom_xml = str(path.resolve())


def constrain_cysteine_decoder(autoencoder, positions, length, cysteine_vocab_id):
    """Constrain logits before both residue and sidechain reconstruction."""
    index = int(autoencoder.s_map[cysteine_vocab_id])
    def hook(module, inputs, logits):
        constrained = logits.clone()
        for offset in range(0,len(logits),length):
            for position in positions:
                i = offset+int(position)-1
                constrained[i] = float('-inf')
                constrained[i,index] = 0.
        return constrained
    return autoencoder.seq_linear.register_forward_hook(hook)


def configure_idealization(autoencoder):
    # The released decoder already implements backbone/sidechain rectification;
    # enable its supported option before exporting the linear precursor.
    autoencoder.test = partial(autoencoder.test,idealize=True)


def _write_precursor(metadata, X, sequence, output):
    from Bio.PDB.Atom import Atom
    from Bio.PDB.Residue import Residue
    from Bio.PDB.Chain import Chain
    from utils.const import sidechain_atoms
    from data.format import VOCAB
    structure = _structure(metadata['source_pdb'])
    model = structure[0]
    for chain in list(model):
        if chain.id not in metadata['receptor_chains']:
            model.detach_child(chain.id)
    chain = Chain(metadata['peptide_chain'])
    for i,(coords,symbol) in enumerate(zip(X,sequence),1):
        residue = Residue((' ',i,' '),VOCAB.symbol_to_abrv(symbol),' ')
        for j,(name,xyz) in enumerate(zip(['N','CA','C','O']+sidechain_atoms[symbol],coords)):
            residue.add(Atom(name,np.array(xyz),0,1,' ',name.rjust(4),j,element=name[0]))
        chain.add(residue)
    model.add(chain)
    io = PDB.PDBIO();io.set_structure(model);io.save(str(output))


def _worker(spec):
    root = Path(spec['config']['root']).resolve()
    sys.path.insert(0,str(root))
    import torch
    import models  # required to unpickle the official full-module checkpoint
    from data.codesign import PromptDataset
    from utils.random_seed import setup_seed
    from openmm import unit
    import relaxer.base
    config,metadata = spec['config'],spec['metadata']
    checkpoint = config.get('checkpoint',str(root/'checkpoints/version_325/checkpoint/epoch37_step85234.ckpt'))
    model = torch.load(checkpoint,map_location='cpu',weights_only=False)
    device = torch.device('cpu' if spec['gpu'] == '-1' else 'cuda:0')
    model.to(device).eval()
    if metadata['length']+1 >= model.abs_position_encoding.num_embeddings:
        raise ValueError('Peptide exceeds released checkpoint positional embedding limit')
    model.diffusion.w = float(config.get('guidance_strength',3))
    model.diffusion.CADS_sampler = bool(config.get('CADS_sampler',False))
    if config.get('idealize',True):
        configure_idealization(model.autoencoder)
    dataset = PromptDataset(metadata['mmap_dir'],backbone_only=False,use_covariance_matrix=True)
    batch = dataset.collate_fn([dataset[0]])
    batch = {k:v.to(device) if hasattr(v,'to') else v for k,v in batch.items()}
    results = []
    output = Path(spec['output_dir'])
    configure_standard_forcefield(relaxer.base,output)
    (output/'precursors'/metadata['target_id']).mkdir(parents=True,exist_ok=True)
    (output/'designs'/metadata['target_id']).mkdir(parents=True,exist_ok=True)
    decoder_hook = None
    for n in range(int(config.get('num_designs',8))):
        seed = int(config.get('seed',2021))+n
        setup_seed(seed)
        design_prefix = f"{metadata['design_prefix']}_" if metadata.get('design_prefix') else ''
        identifier = f'{design_prefix}design_{n:03d}_seed{seed}'
        precursor = output/'precursors'/metadata['target_id']/(identifier+'.pdb')
        final = output/'designs'/metadata['target_id']/(identifier+'.pdb')
        for path in (precursor, final):
            path.unlink(missing_ok=True)
            path.with_suffix('.topology.json').unlink(missing_ok=True)
        design_bonds = metadata['bonds']
        if metadata['topology'] == 'disulfide' and metadata.get('randomize_bond_sites'):
            bond_seed = topology_seed(config.get('seed', 2021), metadata['target_id'], metadata['topology'], n)
            design_bonds = sample_topology_spec('disulfide', metadata['length'], bond_seed)['bonds']
        condition = make_condition(model.diffusion,metadata['topology'],design_bonds)
        model.diffusion.get_condition_func = lambda condition=condition: condition
        if decoder_hook is not None:
            decoder_hook.remove()
            decoder_hook = None
        if metadata['topology'] == 'disulfide':
            from data.format import VOCAB
            positions = sorted({int(b[key]) for b in design_bonds for key in ('res1','res2')})
            decoder_hook = constrain_cysteine_decoder(model.autoencoder,positions,metadata['length'],VOCAB.symbol_to_idx('C'))
        row = dict(target_id=metadata['target_id'],design_id=identifier,structure_path='',
                   peptide_chain=metadata['peptide_chain'],sequence='',bonds=design_bonds,
                   planned_topology=metadata['topology'],planned_bonds=design_bonds,
                   topology_type='unknown',closure_status='not_run',
                   topology_status='known',seed=seed,status='failed',error='')
        try:
            with torch.no_grad():
                X,S,_ = model.sample(**{k:batch[k] for k in ('X','S','mask','position_ids','lengths','atom_mask','atom_gt','L')},
                                     sample_opt={'energy_func':None,'pbar':bool(config.get('progress',False))})
            sequence = ''.join(S[0])
            row['sequence'] = sequence
            _write_precursor(metadata,X[0],sequence,precursor)
            row['precursor_path'] = str(precursor)
            if metadata['topology'] == 'disulfide':
                if any(sequence[int(b[key])-1] != 'C' for b in design_bonds for key in ('res1','res2')):
                    raise ValueError('Generated sequence lacks specified closure cysteines')
                from relaxer.cys_to_cys import ForceFieldMinimizerCys
                relaxer = make_relaxer(ForceFieldMinimizerCys,config,unit)
                opts = [((metadata['peptide_chain'],int(b['res1'])-1),(metadata['peptide_chain'],int(b['res2'])-1)) for b in design_bonds]
            else:
                from relaxer.head_tail import ForceFieldMinimizerHeadTail
                relaxer = make_relaxer(ForceFieldMinimizerHeadTail,config,unit)
                opts = None
            _,relax_info = relaxer(str(precursor),str(final),cyclic_chains=[metadata['peptide_chain']],cyclic_opts=opts)
            row['closure_distances'] = validate_closure(final,metadata['peptide_chain'],design_bonds)
            row['relaxation_energy_kcal_mol'] = {'initial':relax_info['einit'],'final':relax_info['efinal']}
            row.update(status='ok',structure_path=str(final),closure_status='validated',
                       topology_type=metadata['topology'],structure_stage='closed')
            final.with_suffix('.topology.json').write_text(json.dumps({'bonds':design_bonds})+'\n')
        except Exception as exc:
            preserve_failed_closure(row, final, precursor, exc)
        finally:
            if decoder_hook is not None:
                decoder_hook.remove()
                decoder_hook = None
        results.append(row)
        Path(spec['result_file']).write_text(''.join(json.dumps(r)+'\n' for r in results))
    return results


def run(config, dataset, output_dir, gpu='0', gpus=None):
    """Generate per-topology quotas and preserve every attempt in one manifest."""
    output = Path(output_dir).resolve();output.mkdir(parents=True,exist_ok=True)
    root = Path(config['root']).resolve()
    python = config.get('python')
    if python:
        command_prefix = [str(python)]
    elif (root/'env/bin/python').is_file():
        command_prefix = [str(root/'env/bin/python')]
    else:
        command_prefix = ['conda','run','--no-capture-output','-n',config.get('env','CPComposer'),'python']
    total = config.get('num_designs', 8)
    has_plan = 'topology_plan' in config
    if has_plan:
        plan = resolve_topology_plan(config, {'head_tail', 'disulfide'}, default_topology='head_tail')
    else:
        if type(total) is not int or total < 1:
            raise ValueError('num_designs must be a positive integer')
        plan = None
    rows = []
    configured_gpus = gpus if gpus is not None else gpu
    if isinstance(configured_gpus, (str, int)):
        configured_gpus = [configured_gpus]
    gpu_ids = list(dict.fromkeys(str(device).removeprefix('cuda:') for device in configured_gpus))
    targets = dataset.get('targets')
    jobs = []
    for pdb in sorted(Path(dataset['benchmark_dir']).glob('*.pdb')):
        if targets and pdb.stem not in targets:
            continue
        case = dict(dataset.get('cases',{}).get(pdb.stem,{}))
        for key in ('peptide_chain','receptor_chains'):
            if key in dataset:
                case.setdefault(key,dataset[key])
        target_plan = plan or [{'topology': case.get('topology', config.get('topology', 'head_tail')), 'num_designs': total}]
        peptide = read_peptide(pdb, case.get('peptide_chain'))
        for plan_index, allocation in enumerate(target_plan):
            topology = allocation['topology']
            count = allocation['num_designs']
            design_prefix = topology if has_plan else ''
            explicit_bonds = allocation.get('bonds', case.get('bonds', config.get('bonds', [])))
            if 'topology_plan' in config:
                explicit_bonds = allocation.get('bonds', [])
            for design_index in range(count):
                seed = topology_seed(config.get('seed', 2021), pdb.stem, topology,
                                     design_index if has_plan else plan_index * count + design_index)
                bonds = deepcopy(explicit_bonds)
                if topology == 'disulfide' and not bonds:
                    bonds = sample_topology_spec(topology, len(peptide['sequence']), seed)['bonds']
                group_case = dict(case, topology=topology, seed=seed,
                                  randomize_bond_sites=False, bonds=bonds,
                                  design_prefix=design_prefix)
                group_config = {**config, 'topology': topology, 'num_designs': 1,
                                'seed': seed, 'design_prefix': design_prefix}
                work = output/'prepared'/pdb.stem/(f'{topology}_{design_index:03d}' if has_plan
                                                   else f'design_{design_index:03d}')
                jobs.append(dict(pdb=pdb, case=group_case, config=group_config,
                                 design_index=design_index, topology=topology, seed=seed,
                                 design_prefix=design_prefix, work=work))

    def run_design(job, gpu_id):
        pdb, group_case, group_config = job['pdb'], job['case'], job['config']
        design_index, topology, seed = job['design_index'], job['topology'], job['seed']
        design_prefix, work = job['design_prefix'], job['work']
        group_rows = []
        metadata, result_file = None, None
        try:
            metadata = prepare_case(pdb, group_case, group_config, work)
            result_file = work/'results.jsonl'
            result_file.unlink(missing_ok=True)
            spec = dict(config={**group_config,'root':str(root)},metadata=metadata,
                        output_dir=str(output),gpu=str(gpu_id),result_file=str(result_file))
            spec_file = work/'worker.json';spec_file.write_text(json.dumps(spec,indent=2)+'\n')
            from BondFlow.experiment.model_eval.setup_cp_composer import runtime_environment
            env_prefix = Path(command_prefix[0]).resolve().parent.parent if len(command_prefix) == 1 else root/'env'
            env = runtime_environment(env_prefix)
            env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
            command_error = ''
            try:
                with (work/'generation.log').open('w') as log:
                    subprocess.run(command_prefix+[str(Path(__file__).resolve()),'--worker',str(spec_file)],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            except (OSError, subprocess.SubprocessError) as exc:
                command_error = f'{type(exc).__name__}: {exc}'
            completed = [json.loads(s) for s in result_file.read_text().splitlines() if s] if result_file.is_file() else []
            if len(completed) > 1:
                raise ValueError(f'CP-Composer exported {len(completed)} rows for one design task')
            group_rows.extend(completed)
            for _ in range(len(completed), 1):
                identifier = f'{design_prefix + "_" if design_prefix else ""}design_{design_index:03d}_seed{seed}'
                group_rows.append(dict(target_id=pdb.stem, design_id=identifier, structure_path='',
                                       peptide_chain=metadata['peptide_chain'], sequence='', bonds=[],
                                       planned_bonds=metadata['bonds'], planned_topology=topology,
                                       topology_type='unknown', topology_status='unknown', status='failed', seed=seed,
                                       error=command_error or 'CP-Composer worker did not export this attempt'))
        except Exception as exc:
            identifier = f'{design_prefix + "_" if design_prefix else ""}design_{design_index:03d}_seed{seed}'
            group_rows.append(dict(target_id=pdb.stem,design_id=identifier,structure_path='',
                                   peptide_chain=group_case.get('peptide_chain',''),sequence='',
                                   bonds=group_case.get('bonds',[]),planned_topology=topology,
                                   topology_type='unknown',topology_status='unknown',status='failed',
                                   error=f'{type(exc).__name__}: {exc}',seed=seed))
        return group_rows

    for outcome in run_gpu_pool(jobs, gpu_ids, run_design):
        if outcome.error:
            job = outcome.job
            identifier = f"{job['design_prefix'] + '_' if job['design_prefix'] else ''}design_{job['design_index']:03d}_seed{job['seed']}"
            rows.append(dict(target_id=job['pdb'].stem, design_id=identifier, structure_path='',
                                 peptide_chain=job['case'].get('peptide_chain',''),sequence='',
                                 bonds=job['case'].get('bonds',[]),planned_topology=job['topology'],
                                 topology_type='unknown',topology_status='unknown',status='failed',
                                 error=f'{type(outcome.error).__name__}: {outcome.error}',seed=job['seed'],
                                 generation_task_seconds=outcome.elapsed_seconds))
        else:
            for row in outcome.result:
                row['generation_task_seconds'] = outcome.elapsed_seconds
                rows.append(row)
    (output/'cp_composer_manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    return rows


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--worker':
        _worker(json.loads(Path(sys.argv[2]).read_text()))
    else:
        raise SystemExit('Use run(config, dataset, output_dir, gpu) or --worker SPEC.json')
