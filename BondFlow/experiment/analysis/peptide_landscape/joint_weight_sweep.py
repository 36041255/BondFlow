"""Compare calibrated topology weights in pooled 2D joint peptide embeddings.

Run as a module. Original caches, embeddings, and plots are read-only. A full
133D C-alpha shape cache is extracted by file, then independent fits use CPU
processes with one numerical thread per fit.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import importlib.metadata
import inspect
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from .landscape import (conformation_features_from_shape, extract_structure_feature_matrix,
                        independent_cycle_rank)
from .split_linear import SOURCE_STYLE, plot_style, sha256
from .umap_axes import load_cached_features


BONDFLOW_WARM = '#E8813D'
BONDFLOW_WARM_EDGE = '#9C3F25'
EXTENDED_SOURCE_STYLE = {
    'natural': {'label': 'PDB reference', 'color': '#328D98', 'marker': 'o'},
    'bondflow': {'label': 'BondFlow', 'color': BONDFLOW_WARM, 'marker': '^'},
    'apcyc': {'label': 'APCyc', 'color': '#8064A2', 'marker': 's'},
    'rfpeptide': {'label': 'RFpeptide', 'color': '#4C78A8', 'marker': 'D'},
}


def _calibrate(block):
    block = np.asarray(block, dtype=np.float64)
    if block.ndim != 2 or not len(block) or not block.shape[1] or not np.isfinite(block).all():
        raise ValueError('Feature blocks must be finite nonempty 2D matrices')
    scaled = StandardScaler().fit_transform(block)
    energy = float(np.mean(np.sum(scaled ** 2, axis=1)))
    active = int(np.count_nonzero(np.var(block, axis=0) > 0))
    return scaled, np.sqrt(energy) if energy > 0 else 1., active


def weighted_features(topology, shape, weight, normalization='balanced'):
    """Calibrate total block variance before applying square-root weights.

    For nonconstant blocks, E[||T||^2] = E[||S||^2] = 1 after balancing.
    Consequently w is the topology fraction of mean squared pair distances.
    This is a pooled average, not a claim about every pair. The legacy option
    retains the historical per-column-only StandardScaler convention.
    """
    if not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError('Topology weight must be between 0 and 1')
    topology, topo_scale, topo_active = _calibrate(topology)
    shape, shape_scale, shape_active = _calibrate(shape)
    if len(topology) != len(shape):
        raise ValueError('Topology and shape row counts differ')
    if normalization == 'balanced':
        topology = topology / topo_scale
        shape = shape / shape_scale
    elif normalization != 'legacy':
        raise ValueError('Normalization must be balanced or legacy')
    features = np.hstack((np.sqrt(weight) * topology, np.sqrt(1 - weight) * shape))
    return features.astype(np.float32), {
        'normalization': normalization, 'topology_weight': float(weight),
        'topology_active_columns': topo_active, 'shape_active_columns': shape_active,
        'topology_rms_before_balancing': float(topo_scale),
        'shape_rms_before_balancing': float(shape_scale),
    }


def load_shape_checkpoint(path, signature, count):
    with np.load(path) as saved:
        if str(saved['signature'].item()) != signature:
            raise ValueError('Shape checkpoint provenance differs')
        if not np.array_equal(saved['row_index'], np.arange(count)):
            raise ValueError('Shape checkpoint row order differs')
        shape = saved['shape'].copy()
    if shape.shape != (count, 133) or not np.isfinite(shape).all():
        raise ValueError('Shape checkpoint has missing geometry')
    if np.any(shape[:, -5] < 2) or np.any(shape[:, -4] <= 0):
        raise ValueError('Shape checkpoint has missing geometry')
    return shape


def neighborhood_diagnostics(coords, topology, shape, beta1, k=15):
    """Measure feature disagreement inside plotted neighborhoods, excluding self.

    Lower block disagreement means a more faithful local grouping for that
    block. Unit-normalized blocks have expected random-pair squared distance
    about two. This avoids arbitrarily selecting among identical topology ties.
    """
    k = min(int(k), len(coords) - 1)
    if k < 1:
        return {}
    indices = NearestNeighbors(n_neighbors=k, n_jobs=1).fit(coords).kneighbors(return_distance=False)
    def disagreement(block):
        scaled, scale, _ = _calibrate(block)
        scaled /= scale
        return float(np.mean(np.sum((scaled[:, None] - scaled[indices]) ** 2, axis=-1)))
    return {
        'n': len(coords), 'k': k,
        'topology_disagreement': disagreement(topology),
        'shape_disagreement': disagreement(shape),
        'mean_beta1_difference': float(np.mean(np.abs(beta1[:, None] - beta1[indices]))),
        'equal_beta1_neighbor_fraction': float(np.mean(beta1[:, None] == beta1[indices])),
        'identical_topology_neighbor_fraction': float(np.mean(np.all(
            topology[:, None] == topology[indices], axis=-1))),
    }


def _spectral_fit(features, neighbors, seed):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from sklearn.decomposition import PCA, TruncatedSVD
    from sklearn.manifold import SpectralEmbedding
    compressed = TruncatedSVD(n_components=min(32, features.shape[1] - 1, len(features) - 1),
                              n_iter=5, random_state=seed).fit_transform(features)
    k = min(neighbors, len(features) - 1)
    distances, indices = NearestNeighbors(n_neighbors=k, algorithm='kd_tree', n_jobs=1).fit(
        compressed).kneighbors(compressed)
    positive = distances[:, 1:][distances[:, 1:] > 0]
    sigma = float(np.median(positive)) if positive.size else 1.
    affinity = np.exp(-(distances / max(sigma, 1e-8)) ** 2)
    graph = coo_matrix((affinity.ravel(), (np.repeat(np.arange(len(features)), k), indices.ravel())),
                       shape=(len(features), len(features))).tocsr()
    graph = graph.maximum(graph.T)
    components = int(connected_components(graph, directed=False)[0])
    meta = {'graph_components': components, 'svd_dimensions': compressed.shape[1]}
    if components > 1:
        return PCA(n_components=2, random_state=seed).fit_transform(compressed), {
            **meta, 'actual_method': 'PCA fallback: disconnected spectral graph'}
    coords = SpectralEmbedding(n_components=2, affinity='precomputed', eigen_solver='arpack',
                               random_state=seed).fit_transform(graph)
    return coords, {**meta, 'actual_method': 'spectral'}


def _fit_job(job):
    (cache_path, output, signature, method, weight, seed, neighbors, min_dist,
     normalization, umap_init, umap_epochs) = job
    name = f'{method}_w{weight:.2f}_seed{seed}'
    path = Path(output) / f'{name}.npz'
    if path.exists():
        with np.load(path) as a:
            if str(a['signature'].item()) != signature:
                raise ValueError(f'Fit checkpoint provenance mismatch: {path}')
            result = json.loads(str(a['metadata'].item()))
            result['coords'] = a['coords'].copy()
        return result
    started = time.monotonic()
    with np.load(cache_path) as a:
        topology, shape, beta1 = a['topology'].copy(), a['shape'].copy(), a['beta1'].copy()
    with threadpool_limits(limits=1):
        features, scales = weighted_features(topology, shape, weight, normalization)
        if method == 'umap':
            import umap
            params = dict(n_components=2, n_neighbors=min(neighbors, len(features) - 1),
                          min_dist=min_dist, metric='euclidean', random_state=seed,
                          transform_seed=seed, init=umap_init, n_jobs=1, unique=True)
            if umap_epochs is not None:
                params['n_epochs'] = umap_epochs
            if 'compatibility_layout' in inspect.signature(umap.UMAP).parameters:
                params['compatibility_layout'] = True
            coords = umap.UMAP(**params).fit_transform(features)
            details = {'actual_method': 'UMAP', 'parameters': params}
        else:
            coords, details = _spectral_fit(features, neighbors, seed)
        if coords.shape != (len(topology), 2) or not np.isfinite(coords).all():
            raise ValueError('Invalid fitted coordinates')
        diagnostics = {'all': neighborhood_diagnostics(coords, topology, shape, beta1)}
        constrained = beta1 > 0
        diagnostics['constrained'] = neighborhood_diagnostics(
            coords[constrained], topology[constrained], shape[constrained], beta1[constrained])
    result = {'name': name, 'method': method, 'weight': weight, 'seed': seed,
              'seconds': time.monotonic() - started, 'scales': scales,
              'diagnostics': diagnostics, **details}
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, signature=signature, row_index=np.arange(len(coords)),
                        coords=coords, metadata=json.dumps(result))
    temporary.replace(path)
    return {**result, 'coords': coords}


def export_plots(records, results, output, bondflow_warm=False, stem_suffix='', source_style=None):
    plt = plot_style()
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import BoundaryNorm
    from matplotlib.lines import Line2D
    source_style = source_style or EXTENDED_SOURCE_STYLE
    source = np.array([r['source'] for r in records])
    ranks = np.array([independent_cycle_rank(r) for r in records])
    maximum_rank = int(ranks.max())
    cmap = plt.get_cmap('viridis', maximum_rank + 1)
    norm = BoundaryNorm(np.arange(-.5, maximum_rank + 1.5), cmap.N)
    style_markers = {name: style.get('marker', 'o') for name, style in source_style.items()}
    present_sources = [name for name in source_style if np.any(source == name)]
    def handles_for(by_source):
        return [Line2D([], [], linestyle='', marker=style_markers[name],
                       color=((BONDFLOW_WARM if name == 'bondflow' else style['color'])
                              if bondflow_warm else style['color'] if by_source else '#777777'),
                       markeredgewidth=0, markersize=6,
                       label=f"{style['label']} · {np.sum(source == name):,}")
                for name in present_sources for style in [source_style[name]]]

    def draw(ax, result, by_source=False):
        coords = result['coords']
        for name in present_sources:
            ix = np.flatnonzero(source == name)
            if by_source:
                kwargs = {'c': source_style[name]['color']}
            elif bondflow_warm and name == 'bondflow':
                kwargs = {'c': BONDFLOW_WARM, 'edgecolors': BONDFLOW_WARM_EDGE,
                          'linewidths': .25}
            else:
                kwargs = {'c': ranks[ix], 'cmap': cmap, 'norm': norm}
            kwargs = dict(kwargs)
            kwargs.setdefault('linewidths', 0)
            kwargs.update(marker=style_markers[name],
                          s=7 if name == 'natural' else 16,
                          alpha=.48 if name == 'natural' else .82,
                          rasterized=True)
            ax.scatter(*coords[ix].T, **kwargs)
        actual = result['actual_method']
        title = 'Joint UMAP' if result['method'] == 'umap' else (
            'Spectral route → PCA' if actual.startswith('PCA') else 'Joint spectral embedding')
        ax.set(title=f"{title} · topology weight {result['weight']:.2f}",
               xlabel='Joint embedding 1', ylabel='Joint embedding 2')

    def save(fig, stem):
        fig.savefig(output / f'{stem}.png', dpi=220)
        fig.savefig(output / f'{stem}.pdf', dpi=220)
        plt.close(fig)

    for method in sorted({r['method'] for r in results}):
        main = sorted([r for r in results if r['method'] == method and r['seed'] == 0],
                       key=lambda r: r['weight'])
        for by_source in (False, True):
            fig, axes = plt.subplots(1, len(main), figsize=(5.4 * len(main) + .8, 5.2),
                                     squeeze=False, layout='constrained')
            for ax, result in zip(axes[0], main):
                draw(ax, result, by_source)
            if not by_source:
                fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes.ravel().tolist(),
                             ticks=np.arange(maximum_rank + 1), shrink=.86,
                             label='Independent cycle rank (β₁)')
            fig.legend(handles=handles_for(by_source), loc='outside lower center',
                       ncol=min(4, len(present_sources)), frameon=False)
            save(fig, f'{method}_weight_comparison_' +
                 ('source' if by_source else 'beta1') + stem_suffix)
        for result in main:
            fig, ax = plt.subplots(figsize=(8.5, 7), layout='constrained')
            draw(ax, result)
            fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                         ticks=np.arange(maximum_rank + 1), label='Independent cycle rank (β₁)')
            ax.legend(handles=handles_for(False), frameon=False, fontsize=9)
            save(fig, result['name'] + '_beta1' + stem_suffix)
        if method == 'umap':
            weights = sorted({r['weight'] for r in results if r['method'] == method})
            seeds = sorted({r['seed'] for r in results if r['method'] == method})
            fig, axes = plt.subplots(len(seeds), len(weights),
                                     figsize=(5 * len(weights), 4.2 * len(seeds)),
                                     squeeze=False, layout='constrained')
            for row, seed in enumerate(seeds):
                for column, weight in enumerate(weights):
                    result = next(r for r in results if r['method'] == method and
                                  r['weight'] == weight and r['seed'] == seed)
                    draw(axes[row, column], result)
                    axes[row, column].set_title(f'Topology weight {weight:.2f} · seed {seed}')
            fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes.ravel().tolist(),
                         ticks=np.arange(maximum_rank + 1), label='Independent cycle rank (β₁)')
            save(fig, 'umap_weight_seed_comparison' + stem_suffix)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[4] / 'outputs/peptide_landscape_corrected_20261126'
    parser.add_argument('--cache-root', type=Path, default=default)
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--workers', type=int, default=32)
    parser.add_argument('--fit-workers', type=int, default=6)
    parser.add_argument('--weights', type=float, nargs='+', default=[.5, .65, .8])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--neighbors', type=int, default=15)
    parser.add_argument('--min-dist', type=float, default=.1)
    parser.add_argument('--umap-init', choices=['random', 'spectral', 'pca'], default='random')
    parser.add_argument('--umap-epochs', type=int, default=None)
    parser.add_argument('--normalization', choices=['balanced', 'legacy'], default='balanced')
    args = parser.parse_args(argv)
    if (min(args.workers, args.fit_workers) < 1 or args.neighbors < 2 or
            args.umap_epochs is not None and args.umap_epochs < 1 or 0 not in args.seeds):
        parser.error('Positive workers, at least two neighbors, and seed 0 are required')
    if any(not 0 < w < 1 for w in args.weights):
        parser.error('Weights must be strictly between 0 and 1')
    output = args.output_root or args.cache_root / 'joint_topology_weight_20261203'
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    records, topology, old_conformation = load_cached_features(args.cache_root)
    sources = {name: sha256(args.cache_root / name) for name in (
        'topology_structure_axes_records.jsonl', 'topology_structure_axes_features.npz')}
    feature_signature = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    feature_path = output / 'joint_features.npz'
    if feature_path.exists():
        shape = load_shape_checkpoint(feature_path, feature_signature, len(records))
    else:
        print(f'Extracting full shape descriptors: {len(records):,} records, {args.workers} processes', flush=True)
        shape = extract_structure_feature_matrix(records, workers=args.workers)
        np.testing.assert_allclose(conformation_features_from_shape(shape), old_conformation,
                                   atol=1e-6, rtol=1e-6)
        np.savez_compressed(feature_path, signature=feature_signature,
                            row_index=np.arange(len(records)), topology=topology, shape=shape,
                            beta1=np.array([independent_cycle_rank(r) for r in records]))
    feature_error = float(np.max(np.abs(conformation_features_from_shape(shape) - old_conformation)))
    np.testing.assert_allclose(conformation_features_from_shape(shape), old_conformation,
                               atol=1e-6, rtol=1e-6)
    packages = {name: importlib.metadata.version(name) for name in (
        'numpy', 'scikit-learn', 'umap-learn', 'matplotlib')}
    provenance = {'sources_sha256': sources, 'script_sha256': sha256(Path(__file__)),
                  'feature_sha256': sha256(feature_path), 'weights': args.weights,
                  'seeds': args.seeds, 'neighbors': args.neighbors, 'min_dist': args.min_dist,
                  'umap_init': args.umap_init, 'umap_epochs': args.umap_epochs,
                  'normalization': args.normalization, 'packages': packages}
    signature = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    manifest_path = output / 'run_manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text())['signature'] != signature:
        raise ValueError('Output directory belongs to a different run; use another --output-root')
    manifest_path.write_text(json.dumps({'signature': signature, **provenance}, indent=2) + '\n')
    jobs = [(str(feature_path), str(output), signature, method, weight, seed,
             args.neighbors, args.min_dist, args.normalization, args.umap_init,
             args.umap_epochs)
            for method in ('umap', 'spectral') for weight in args.weights
            for seed in (args.seeds if method == 'umap' else [0])]
    print(f'Feature reproduction max error={feature_error:.3g}; fitting {len(jobs)} configurations', flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=min(args.fit_workers, len(jobs)),
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(_fit_job, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"{result['name']}: {result['actual_method']}; {result['seconds']:.1f}s; "
                  f"constrained diagnostics={result['diagnostics']['constrained']}", flush=True)
    results.sort(key=lambda r: (r['method'], r['weight'], r['seed']))
    export_plots(records, results, output)
    fields = ['row_index', 'id', 'source', 'target_id', 'length', 'topology_type',
              'independent_cycle_rank', 'structure_path']
    for result in results:
        if result['seed'] != 0:
            continue
        with (output / (result['name'] + '.csv')).open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields + ['joint_1', 'joint_2'])
            writer.writeheader()
            for i, (record, point) in enumerate(zip(records, result['coords'])):
                row = {key: record.get(key, '') for key in fields}
                row.update(row_index=i, independent_cycle_rank=independent_cycle_rank(record),
                           joint_1=float(point[0]), joint_2=float(point[1]))
                writer.writerow(row)
    summary = {'n_records': len(records), 'source_counts': dict(Counter(r['source'] for r in records)),
               'beta1_counts_by_source': {s: dict(sorted(Counter(independent_cycle_rank(r)
                   for r in records if r['source'] == s).items()))
                                          for s in sorted({r['source'] for r in records})},
               'source_cache': str(args.cache_root.resolve()), 'shape_feature_dimensions': shape.shape[1],
               'topology_feature_dimensions': topology.shape[1], 'feature_reproduction_max_error': feature_error,
               'interpretation': 'Pooled joint embeddings: both axes mix topology and shape. Beta1 only colors points. Mean block disagreement within 2D kNN neighborhoods is descriptive; plot area is not coverage. All/constraint-only diagnostics use the same rows across configurations. Full 133D shape includes length and radius of gyration.',
               'normalization': args.normalization, 'seconds': time.monotonic() - started,
               'fits': [{k: v for k, v in r.items() if k != 'coords'} for r in results],
               'signature': signature}
    (output / 'weight_comparison_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Completed {len(results)} configurations; outputs: {output}', flush=True)


if __name__ == '__main__':
    main()
