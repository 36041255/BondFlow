# APCyc bundle integration

Modern code and weights are pinned separately. The old `design_cyclic_peptides_apcyc.py` and `run_apcyc_benchmark.sh` remain available for legacy `api.run` installations. Use the new adapter with official exported state-dict bundles:

```bash
python -m BondFlow.experiment.model_eval.apcyc.setup \
  --root external/APCyc --env APCyc --cpsea-root external/CPSea --install-env
python -m BondFlow.experiment.model_eval.apcyc.adapter \
  --input-dir /path/to/benchmark --out-dir /path/to/run \
  --root external/APCyc --env APCyc \
  --bundle external/APCyc/weights/apcyc-base.pt \
  --peptide-chain B --gpu 0 --num-designs 8 --seed 2021 \
  --cpsea-root external/CPSea --relax-python /home/xjt/.conda/envs/APCyc/bin/python
```

The configured bundle is already available locally. Setup reuses an existing file and records its SHA256 without contacting Hugging Face. If you need to fetch a missing bundle, complete the official access flow for [qiaoqian0214/APCyc](https://huggingface.co/qiaoqian0214/APCyc), then set `HF_TOKEN` in the environment and run setup with `--download-weights`; credentials are never command arguments or written to provenance. The default remote filename is `weights/apcyc-base.pt` at the pinned model revision.

Python interfaces:

```python
from BondFlow.experiment.model_eval.apcyc.adapter import run
rows = run(model_config, dataset_config, output_dir, gpu='0')
from BondFlow.experiment.model_eval.apcyc.setup import setup, preflight
status = setup(model_config, install_env=False, download_weights=False)
local_status = preflight(model_config)  # No network or child processes.
```

`model_config` supports `root`, `env` or explicit `python`, `bundle`, `num_designs`, `seed`, `config` (official inference YAML), `pocket_distance`, `relax_python`, `cpsea_root`/`cpsea_relax_dir`, and `timeout`. `dataset_config` has `benchmark_dir`, optional `targets`, default `peptide_chain`/`receptor_chains`, and `cases[target_id]` overrides for these chains, `length` and `pocket_residues`. Explicit pocket entries use `[chain, [author_residue_number, insertion_code]]`. Otherwise the reference ligand defines a 10 Å heavy-atom pocket. A pocket needs at least three receptor CAs; length must be at least four and fit the bundle position vocabulary.

Multiple receptor chains are merged and renumbered for model input, with a reversible author-residue mapping. Original independent receptor chains and coordinates are restored before relaxation. Canonical bonds use one-based peptide-local positions and explicit atoms; the model's predicted HT/SS/ISO sites determine topology. Reference topology is not forced onto autonomous predictions.

`status: ok` means APCyc produced a parseable candidate structure; it does not mean chemical closure passed. `closure_status` independently records `validated`, `failed` or `not_run`, while `topology_status` is `known`, `invalid` or `unknown`. Failed-closure candidates remain in the manifest with their structures and validation reasons and are sent to metrics that can use them. A topology-invalid candidate can still receive structure, novelty and sequence-composition metrics; topology-dependent refolding is reported unsupported. Only chemically validated structures are copied to `designs/<target>/`. Each invocation uses fresh `attempts/run_*/` directories; previous canonical designs are archived before rerunning, so stale PDBs cannot populate a changed run. `manifest.jsonl` and `provenance.json` at the output root describe the current invocation.

Setup installs pinned APCyc code and CPSea relaxation code/XML, preserving each file checksum. A recorded CPSea compatibility patch adds the `ligand_chain` constructor parameter required by official APCyc and freezes every other chain. Original CPSea bytes are retained as `.py.upstream`; no chemistry parameters are changed. Child environments disable user-site imports. The configured local bundle passed strict state-dict loading (337 tensors). A generated `5lso` smoke run sampled 9 predictions, but none passed strict closure validation; after status separation they remain generated benchmark candidates with closure failures recorded independently.

Local verification: Python 3.12.16, Torch 2.5.1+cu124, torch-scatter 2.1.2+pt25cu124, OpenMM 8.2 and PDBFixer 1.12; `pip check` passed. Official APCyc regression suite passed 105 tests. A real synthetic Gly4 closure on peptide chain B passed official strict validation with a 1.346 Å head-to-tail bond and preserved receptor coordinates. On the 8-design `5lso` run, 6 predicted head-to-tail outputs had C-N distances of 1.5564-3.4466 Å after relaxation, one more had a 1.4847 Å C-N distance but failed CA-handedness validation, and an isopeptide prediction was incompatible with its final sequence. The separate one-design run also failed closure at 1.8803 Å. Running the first prediction through CPSea's upstream head-tail relaxer left C-N at 2.6982 Å, so this is a generated-geometry limitation rather than an adapter-only result.
