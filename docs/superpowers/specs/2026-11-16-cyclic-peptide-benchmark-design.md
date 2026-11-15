# Cyclic Peptide Benchmark: One-Config Design

Date: 2026-11-16

Status: Design approved; awaiting review of this written specification.

## Goal

Make cyclic-peptide model benchmarking configurable and repeatable through one dataset/model/metric YAML file and one command. Preserve and integrate the existing per-model runners and benchmark evaluator rather than replacing them with a second, incompatible workflow.

The default command runs the configured generation, evaluation, and aggregation stages. The same configuration supports generation-only and evaluation-only runs so expensive model inference does not have to be repeated when metrics or database paths change.

## Existing Context

Model generation is currently split among scripts under BondFlow/experiment/model_eval, including BondFlow, APCyc, RFdiffusion/MPNN, AFCycDesign, and DiffPepBuilder. The BondFlow and APCyc runners have their own input/output arguments and environment handling. Benchmark analysis lives in BondFlow/experiment/analysis/evaluate_benchmark_designs.py. It currently accepts one benchmark directory and one design root, and contains FuncBind-specific source selection, ligand SDF/params generation, and CLI options.

There is no top-level runner that configures datasets, selects models, invokes generation and evaluation, and writes a single combined result. The existing analysis script does not calculate Foldseek novelty or single-chain refolding consistency.

## Approaches Considered

1. Extend the existing evaluator into a monolithic script that also launches every model. This keeps the number of commands low but couples model-specific environment setup, generation, and scientific metrics in one large module.
2. Keep each model and metric as an independently launched command. This is the least invasive choice but leaves users to coordinate paths and stages manually, which does not meet the one-command requirement.
3. Add a thin orchestration entry point and dataset configuration, while retaining model-specific runners as adapters and the existing evaluator as the owner of established metrics. Add Novelty and refolding metrics as a separately callable evaluation stage under the orchestrator. This preserves local behavior and provides a stable output contract across models and datasets.

Approach 3 is selected.

## User Workflow

The user edits one YAML file containing datasets, enabled models, model-specific settings, output paths, databases, resource settings, and selected metrics. A run uses one command:

~~~sh
python -m BondFlow.experiment.model_eval.run_benchmark --config BondFlow/config/benchmark/cyclic_peptide.yaml
~~~

The default stage selection is generate, evaluate, and aggregate. A stage option permits all, generate-only, or evaluate-only execution. Evaluation-only mode consumes the manifests and structures produced by an earlier run. A dry-run/preflight option validates the configuration, required paths, commands, environments, checkpoints, and Foldseek databases without launching model inference.

Repeated execution resumes completed stages only when their inputs, settings, tool versions, and required outputs match the recorded provenance. Changing a metric configuration or database invalidates that metric's cache without regenerating designs. A directory's existence alone is not evidence that a stage completed.

The YAML can declare more than one dataset. Each dataset has its own benchmark structures, optional existing model outputs, Foldseek PDB database, and optional training-structure database. Model selection is explicit, so the same file can run the chosen models over one or more datasets.

Example configuration shape:

~~~yaml
schema_version: 1
run:
  output_root: outputs/cyclic_benchmark
  datasets: [cycpep_v1]
  models: [bondflow, apcyc, cp_composer]
  stages: [generate, evaluate, aggregate]

datasets:
  cycpep_v1:
    benchmark_dir: /data/benchmark/complexes
    design_roots: {}
    foldseek:
      pdb_db: /data/foldseek/pdb
      training_db: null

models:
  bondflow:
    env: BondFlow
  apcyc:
    root: external/APCyc
    env: APCyc
    bundle: external/models/apcyc-legacy-vocab.pt
  cp_composer:
    root: external/CP-Composer
    env: CPComposer
    checkpoint: external/CP-Composer/checkpoints/version_325/checkpoint/epoch37_step85234.ckpt

metrics:
  existing: [tm, bond, composition]
  novelty: true
  self_consistency: true
  energy: false

resources:
  gpus: [0]
  cpu_workers: 8
  highfold4:
    root: external/HighFold4
    env: HighFold4
    model_dir: external/models/alphafold3
    msa_mode: single_sequence
    num_recycles: 10
    num_diffusion_samples: 5
~~~

This is a schema example, not a promise that these sample paths or model assets exist on a clean machine. The config template will use neutral path placeholders and document which paths must be set for a real run.

## Orchestration and Output Contract

All relative paths resolve against the repository root; absolute paths remain unchanged. CLI overrides are limited to the config path, stage selection, dry-run, and run/output root; scientific settings remain in YAML.

Each dataset may provide design_roots, a mapping from model ID to an existing manifest and/or model output root. This lets evaluation-only runs import designs produced before the orchestrator existed. The importer records its chain/topology inference and requires sidecar metadata when covalent topology cannot be recovered from the structure.

Each model adapter is responsible for invoking its existing runner, handling the model's environment and input preparation, and normalizing successful outputs. It does not reimplement the model. Existing runner behavior remains available when called directly.

Each design is represented by one manifest row with at least:

- dataset ID, model ID, target ID, and stable design ID;
- source complex path, generated structure path, peptide chain ID, and peptide sequence;
- topology type and explicit peptide-local covalent atom/residue pairs when known;
- seed or generation index, status, and an error message when a design fails.

Outputs are grouped under the configured output root by dataset and model. The orchestrator records a resolved configuration snapshot and tool/model provenance. Existing per-model summary files remain available; the manifest is the shared interface used by evaluation and aggregation.

Per-case generation errors are recorded and do not prevent unrelated targets from running. A missing required global dependency, invalid configuration, or missing required model asset fails preflight before a long run starts. Final status is nonzero if a required stage has global failures; failed rows remain in the outputs.

## Model Integration

### BondFlow and Existing Baselines

The BondFlow, RFdiffusion/MPNN, AFCycDesign, and DiffPepBuilder scripts remain individually callable. The orchestrator adapts their current arguments to the shared dataset and output layout and corrects moved-script paths that prevent those entry points from working. AFCycDesign has actual generation code; the evaluator's placeholder label must not be mistaken for an absent runner. FuncBind is removed from benchmark evaluation choices and its SDF, UNL params-generation, and source-specific CLI logic is deleted.

### APCyc

The adapter targets the current official APCyc bundle interface and uses an explicit bundle path. It does not pass a current .pt bundle to the older local api.run.py .ckpt interface or attempt an implicit format conversion. A setup/download helper uses the official Hugging Face repository after the user has authenticated and received access. It verifies the expected file, size/checksum where published, and records the source revision.

Preserve APCyc's predicted topology metadata and distinguish its raw predictions from chemically closed outputs. Invoke the compatible official postprocessing path for cyclic closure when required; record rejected/unrelaxed outputs rather than treating them as validated cyclic designs. The structure stage used for comparisons is explicit and consistent across models.

The existing /home/xjt/APCyc checkout is treated as an external dependency and is not modified in place. A compatible source checkout and environment are configured under the repository's external directory. Legacy checkpoints may be used only through an explicitly selected legacy adapter and only when a compatible checkpoint is supplied.

### CP-Composer

The adapter uses the official checkpoint and generation code. For each target it prepares the input in the PromptDataset mmap format expected by the model, selects the geometric guidance condition from the target topology, invokes generation, and runs the corresponding official cyclic-closure postprocessing before publishing a design as successful.

Raw linear precursors are kept as intermediate artifacts and are not passed to cyclic-peptide evaluation as if they were closed structures. A failed or unsupported closure is recorded in the manifest. The original CP-Composer repository and checkpoint are placed under external and used in an isolated Conda environment.

## Metrics

### Existing Metrics

The existing TM, bond, composition, and optional energy evaluation remains available through the existing evaluator. The orchestrator passes the dataset-specific benchmark directory and each selected model's design root to it. Results are joined to the shared manifest by dataset, model, target, and design IDs.

### Structural Novelty

For each generated protein-cyclic-peptide complex, run Foldseek easy-multimersearch against the configured PDB structure database. Read the peptide-chain qTM score from the chain-level output, identified using the manifest's peptide chain ID. Do not use complexqtmscore or a receptor-chain score.

For each design, record the maximum valid peptide qTM across hits and PDB_Novelty = 1 - PDB_Max_qTM. Aggregate PDB_Novelty as the mean over designs with valid scores, retaining valid/failed counts. If a training Foldseek database is configured, run the same calculation separately and report Train_Max_qTM and TrainSet_Novelty = 1 - Train_Max_qTM; do not merge training hits into the PDB score.

A successfully completed search without a peptide-chain hit is recorded as no_hit with an empty maximum and novelty value; report its count separately. Search failures or unresolvable chain identifiers are errors, also with empty metric values. This avoids treating a search filter or chain-mapping failure as proof of maximal novelty. Record search settings and database version alongside every aggregate.

Database paths are dataset configuration values. The run does not silently download a large PDB database. A supplied structure directory may be converted to a Foldseek database by an explicit preparation command, and the resulting database path is then recorded in the config/provenance.

### Refolding Self-Consistency

For each supported topology, pass only the generated peptide sequence and its explicit covalent topology to HighFold4; do not include the target chain or generated coordinates/templates in the refolding input. The default is single-sequence inference with empty MSA/templates, so monomer refolding does not require downloading the full AlphaFold3 sequence/template databases. Parse the predictor's top-ranked monomer structure and its per-residue confidence. Select by the predictor's ranking score, never by lowest RMSD to the generated structure. PLDDT is the mean predicted C-alpha confidence over peptide residues on the 0-100 scale.

Extract C-alpha coordinates from the generated peptide and refolded peptide in sequence order. Require a complete one-to-one residue mapping and calculate the least-squares Kabsch alignment RMSD in Angstroms over C-alpha atoms only. Do not use the existing screening pipeline's N/CA/C/O RMSD definition.

The topology adapter maps supported cyclizations to explicit atom pairs, for example head-to-tail terminal C-N and disulfide Cys SG-SG. Other types are enabled only after their atom mapping and HighFold4 behavior have an integration smoke test. Unsupported topology, missing model output, sequence mismatch, or incomplete coordinates produces a status/error value and no numeric metric; it is never converted to zero.

The output includes per-design scRMSD and PLDDT, plus dataset/model mean, median, valid count, and failed/unsupported counts.

## HighFold4 Setup and Weight Access

The official HighFold4 repository (https://github.com/hongliangduan/HighFold4) is a source patch over AlphaFold3 and does not include AlphaFold3 model parameters. The setup helper will pin the HighFold4 commit and compatible AlphaFold3 base revision, assemble the source under external/HighFold4, create an isolated Conda environment, and run source/dependency checks. Any additional compatibility changes required for polymer-bond features must be explicit, recorded, and checked for their effect on inference. Model parameters and large inference databases are not placed in Git.

The current official AlphaFold3 README provides https://storage.googleapis.com/alphafold3/af3.bin.zst as a direct parameter download; a HEAD request returned HTTP 200 during specification review. The earlier statement that a manual application is necessarily required is superseded. Download and configure the official parameters under external as authorized by the user, record the source and checksums, and verify compatibility with the selected base revision. Model use remains subject to the upstream terms. A missing or failed parameter download is reported precisely rather than being described as an assumed access restriction.

APCyc's Hugging Face bundle is also access-controlled. The downloader uses an already authenticated user session and reports the official access step if authorization is missing. It must not print or write authentication tokens into config, manifest, or logs.

## Result Files

The unified run writes run-level resolved_config.yaml, provenance.json, and run_summary.csv, then these stable files under each <output_root>/<dataset_id>/<model_id> directory:

- design_manifest.jsonl, with one row per requested design;
- design_level_metrics.csv and benchmark_level_summary.csv from the existing evaluator;
- novelty_metrics.csv and refold_metrics.csv with per-design Foldseek and refolding results;
- combined_design_metrics.csv and global_summary.csv for joined per-design and dataset/model aggregates.

Per-design metric tables include dataset_id, model_id, target_id, and design_id. Summary tables carry the identifiers relevant to their aggregation level. The stable identifiers and filenames are kept consistent across generation-only and evaluation-only runs. run_summary.csv aggregates results across all configured datasets and models.

## Verification

Tests use synthetic structures and mocked external commands to verify config validation, path resolution, adapter command construction, manifest joins, peptide-chain selection, Foldseek qTM parsing, novelty formula, topology routing, CA-only Kabsch RMSD, confidence aggregation, and failure statuses. Tests must show that a receptor/complex score cannot be substituted for the peptide-chain qTM and that unsupported topologies do not receive numeric scRMSD/PLDDT values.

The integration smoke test uses a tiny fixture dataset and dry-run adapters for model orchestration. A real HighFold4 inference smoke test follows deployment of the official parameters; it must confirm monomer-only input, bond mapping, parseable predicted structure, PLDDT, and finite CA scRMSD. APCyc and CP-Composer smoke tests likewise require their respective checkpoints and isolated environments. Document any genuine external access failure separately from implemented code and verified inference.

## Acceptance Criteria

1. One YAML can select datasets, models, generation settings, metrics, database paths, and output roots; one command runs all configured stages.
2. The same YAML supports generation-only and evaluation-only operation and can be reused with different datasets by changing dataset entries.
3. BondFlow, APCyc, and CP-Composer are selectable adapters; existing baseline scripts remain directly usable; FuncBind is absent from benchmark evaluation.
4. Output manifests make failed, unsupported, and successful designs distinguishable and joinable to every metric row.
5. PDB Novelty and optional training-set Novelty use peptide-chain qTM only and match the specified 1 - mean(max qTM) aggregation.
6. scRMSD uses generated/refolded peptide C-alpha coordinates after Kabsch alignment; PLDDT comes from HighFold4's peptide-only refold.
7. Missing gated weights or databases produce a precise preflight error and never silently substitute another model, topology, or score.
8. Tests cover the scientific formulae, command/config behavior, and error statuses without requiring model downloads.

## Scope Boundaries

This change does not alter BondFlow's design algorithm, change the scientific definition of existing metrics, automatically fetch the full PDB database, or commit model parameters. It does not claim a topology is supported by HighFold4 until the mapping is exercised in an integration smoke test.
