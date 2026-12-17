"""Re-render saved joint embeddings with a distinct BondFlow source palette."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .joint_weight_sweep import export_plots


def _load_results(output):
    results = []
    for path in sorted(output.glob('*.npz')):
        if path.name == 'joint_features.npz' or not path.name.startswith(('umap_', 'spectral_')):
            continue
        with np.load(path) as saved:
            result = json.loads(str(saved['metadata'].item()))
            result['coords'] = saved['coords'].copy()
        results.append(result)
    if not results:
        raise ValueError(f'No saved fit checkpoints in {output}')
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-root', type=Path, required=True)
    parser.add_argument('--fit-root', type=Path, required=True)
    args = parser.parse_args(argv)
    records = [json.loads(line) for line in
               (args.cache_root / 'topology_structure_axes_records.jsonl').read_text().splitlines()
               if line.strip()]
    results = _load_results(args.fit_root)
    if any(len(result['coords']) != len(records) for result in results):
        raise ValueError('Saved fit rows do not match the cache')
    export_plots(records, results, args.fit_root, bondflow_warm=True,
                 stem_suffix='_sourcepalette')
    print(f'Re-rendered {len(results)} saved fits under {args.fit_root}')


if __name__ == '__main__':
    main()
