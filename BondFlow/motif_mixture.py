"""Draw peptide motifs and lengths for individual designs or whole batches."""

import csv
import math
import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from omegaconf import OmegaConf


def motif_configs(cfg):
    design = cfg.design_config
    if design.use_partial_diffusion:
        raise ValueError("motif_variants requires prior sampling")

    shared = OmegaConf.to_container(design, resolve=True)
    variants = shared.pop("motif_variants")
    if not variants:
        raise ValueError("motif_variants must contain at least one motif")

    receptor_contigs = shared["contigs"]
    for name, variant in variants.items():
        weight = float(variant.get("weight", 1))
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"Invalid sampling weight for motif {name}: {weight}")
        raw_length = variant["length"]
        lengths = tuple(raw_length) if isinstance(raw_length, list) else (raw_length, raw_length)
        if (len(lengths) != 2 or any(type(length) is not int for length in lengths)
                or not 0 < lengths[0] <= lengths[1]):
            raise ValueError(f"Motif {name} requires a positive length or inclusive [min, max] range")
        config = {
            **shared,
            "contigs": [variant["contig"], *receptor_contigs],
            "hotspots": variant["hotspots"],
            "length": [lengths[0]] + [-1] * len(receptor_contigs),
        }
        if "alternative_contigs" in variant:
            config["alternative_contigs"] = variant["alternative_contigs"]
        yield name, weight, lengths, config


def layout_targets(design, pdb, size, rng):
    """Sample distinct linker allocations, alternating feasible block orders."""
    from BondFlow.data.utils import Target

    template = Target(design, pdb, nc_pos_prob=0.0, inference=True)
    orders = [design.contigs[0], *design.get("alternative_contigs", [])]
    fixed = sorted(part for part in orders[0] if not part.startswith("New_"))
    length = design.length[0]
    pools = []
    for order in orders:
        if sorted(p for p in order if not p.startswith("New_")) != fixed:
            raise ValueError("alternative_contigs must preserve all fixed motif fragments")
        parts = [template.single_parse_contig(p, inference=True) for p in order]
        bounds = [p["length_range"] for p in parts]

        def layouts(i, left):
            if i == len(order):
                if left == 0:
                    yield ()
                return
            low, high = bounds[i]
            low = max(low, left - sum(b for a, b in bounds[i + 1:]))
            high = min(high, left - sum(a for a, b in bounds[i + 1:]))
            for n in range(low, high + 1):
                segment = f"New_{n}-{n}" if order[i].startswith("New_") else order[i]
                for tail in layouts(i + 1, left - n):
                    yield (segment, *tail)

        pool = list(layouts(0, length))
        if pool:
            rng.shuffle(pool)
            pools.append(pool)

    if not pools:
        raise ValueError(f"No feasible linker layout for {length} residues")
    rng.shuffle(pools)
    choices = []
    while pools and len(choices) < size:
        for pool in pools:
            choices.append(pool.pop())
        pools = [p for p in pools if p]
    targets = []
    for i in range(size):
        row = OmegaConf.create(design)
        row.contigs[0] = list(choices[i % len(choices)])
        targets.append(Target(row, pdb, nc_pos_prob=0.0, inference=True))
    return targets


def motif_positions(target):
    fixed = ~(target.full_mask_str | target.full_head_mask | target.full_tail_mask)
    return " ".join(
        f"{index}={source}/{residue}"
        for keep, (chain, index), (source, residue) in zip(
            fixed.tolist(), target.full_pdb_idx, target.full_origin_pdb_idx
        ) if keep and chain == "A"
    )


def draw_motifs(variants, num_batches, batch_size, rng, *, sampling="per_design"):
    if sampling not in ("per_design", "per_batch"):
        raise ValueError("inference.motif_sampling must be per_design or per_batch")

    designs_per_draw = batch_size if sampling == "per_batch" else 1
    num_draws = num_batches * batch_size // designs_per_draw
    names, weights, lengths, _ = zip(*variants)
    bounds = dict(zip(names, lengths))
    draws = {name: Counter() for name in names}
    for name in rng.choices(names, weights=weights, k=num_draws):
        low, high = bounds[name]
        length = low if low == high else rng.randint(low, high)
        draws[name][length] += designs_per_draw
    return draws


def batch_plan(variants, num_batches, seed):
    """Keep motif weights, preferring lengths not yet used in this run."""
    rng = random.Random(seed)
    names, weights, bounds, _ = zip(*variants)
    limits = dict(zip(names, bounds))
    used = Counter()
    plan = []
    for name in rng.choices(names, weights=weights, k=num_batches):
        low, high = limits[name]
        options = range(low, high + 1)
        minimum = min(used[n] for n in options)
        length = rng.choice([n for n in options if used[n] == minimum])
        used[length] += 1
        plan.append((name, length))
    return plan


def worker_draws(cfg, variants, batch_size, start, stop, rng, plan_seed):
    sampling = cfg.inference.get("motif_sampling", "per_design")
    if sampling == "per_batch" and cfg.inference.get("diverse_linkers", False):
        plan = batch_plan(variants, cfg.inference.num_cycle, plan_seed)
        draws = {name: Counter() for name, *_ in variants}
        for name, length in plan[start:stop]:
            draws[name][length] += batch_size
        return draws
    return draw_motifs(variants, stop - start, batch_size, rng, sampling=sampling)


def check_motif_plan(cfg):
    from BondFlow.data.utils import Target, process_target

    pdb = process_target(
        cfg.design_config.input_pdb, parse_hetatom=False, center=False, parse_link=True,
        link_csv_path=cfg.preprocess.link_config,
    )
    variants = list(motif_configs(cfg))
    batch_size = int(cfg.inference.num_designs)
    draws = worker_draws(cfg, variants, batch_size, 0, cfg.inference.num_cycle,
                         random.Random(cfg.inference.seed), cfg.inference.seed)
    counts = [count for lengths in draws.values() for count in lengths.values()]
    batches = Counter()
    for count in counts:
        full, extra = divmod(count, batch_size)
        batches[batch_size] += full
        if extra:
            batches[extra] += 1
    breakdown = ", ".join(f"{count} × {size}" for size, count in sorted(batches.items()) if count)
    print(f"{sum(counts)} designs in {sum(batches.values())} batches (batches × batch size: {breakdown})")
    for name, _, (low, high), design in variants:
        for length in sorted({low, high, *draws[name]}):
            design["length"][0] = length
            target = Target(OmegaConf.create(design), pdb, nc_pos_prob=0.0, inference=True)
        body = ~(target.full_head_mask | target.full_tail_mask)
        origins = {f"{chain}/{idx}" for chain, idx in target.full_origin_pdb_idx}
        missing_hotspots = set(design["hotspots"]) - origins
        if missing_hotspots:
            raise ValueError(f"Motif {name} has hotspots outside the contigs: {sorted(missing_hotspots)}")
        receptor_size = sum(keep and chain != "A" for keep, (chain, _) in zip(body.tolist(), target.full_pdb_idx))
        sampled = ", ".join(f"{length} aa × {count}" for length, count in sorted(draws[name].items()))
        print(f"{name}: {sum(draws[name].values())} designs, {low}–{high} aa allowed, "
              f"{receptor_size} receptor residues. Draws: {sampled or 'none'}")


def assess_candidate(out_dir, index):
    from Bio.PDB import PDBParser
    from scipy.spatial import cKDTree

    result_dir = out_dir / "post_refine"
    bond_file = result_dir / f"bonds_final_refined_structure_{index}.txt"
    pdb_file = result_dir / f"final_refined_structure_{index}.pdb"
    with bond_file.open(newline="") as handle:
        bonds = list(csv.DictReader(handle))

    peptide_bonds = [
        bond for bond in bonds
        if bond["is_valid"] == "1" and bond["res1_chain"] == bond["res2_chain"] == "A"
    ]
    disulfides = {
        tuple(sorted((int(bond["res1_idx"]), int(bond["res2_idx"]))))
        for bond in peptide_bonds
        if bond["res1_type"] == bond["res2_type"] == "CYS"
        and bond["atom1_name"] == bond["atom2_name"] == "SG"
    }
    def cn_distances(chain):
        return [float(a["C"] - b["N"]) if "C" in a and "N" in b else math.inf
                for a, b in zip(chain, chain[1:])]

    model = PDBParser(QUIET=True).get_structure("sample", pdb_file)[0]
    peptide = list(model["A"])
    receptor = [a.coord for c in model if c.id != "A" for a in c.get_atoms()]
    closest = ""
    if receptor:
        d, _ = cKDTree(receptor).query([a.coord for a in model["A"].get_atoms()])
        closest = round(float(d.min()), 3)
    pre_file = out_dir / "pre_refine" / f"final_structure_{index}.pdb"
    pre = list(PDBParser(QUIET=True).get_structure("pre", pre_file)[0]["A"]) if pre_file.exists() else []
    shifts = [float(x["CA"] - y["CA"]) for x, y in zip(peptide, pre) if "CA" in x and "CA" in y]
    distances = cn_distances(peptide)
    bad_pairs = [f"{i}-{i+1}" for i, d in enumerate(distances, 1) if not 1.1 <= d <= 1.8]
    backbone_intact = (
        len(peptide) >= 2 and not bad_pairs
        and all({"N", "CA", "C"} <= residue.child_dict.keys() for residue in peptide)
    )
    cysteines = {r.id[1] for r in peptide if r.resname == "CYS"}
    unpaired = cysteines - {end for pair in disulfides for end in pair}
    return {
        "pdb": str(pdb_file.relative_to(out_dir)),
        "valid_disulfides": len(disulfides),
        "disulfide_pairs": " ".join(f"{i}-{j}" for i, j in sorted(disulfides)),
        "unpaired_cys": len(unpaired),
        "max_ca_shift": round(max(shifts), 3) if shifts else "",
        "min_receptor_distance": closest,
        "pre_max_cn": round(max(cn_distances(pre)), 3) if len(pre) > 1 else "",
        "min_cn": round(min(distances), 3) if distances else "",
        "max_cn": round(max(distances), 3) if distances else "",
        "bad_cn_pairs": " ".join(bad_pairs),
        "backbone_intact": backbone_intact,
        "passes_geometry": bool(disulfides) and backbone_intact and len(peptide_bonds) == len(disulfides),
    }


def run_motif_mixture(cfg, device, batch_size, batch_range, index_offset, model_cache, sample_worker, plan_seed=None):
    out_dir = Path(cfg.inference.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start_batch, stop_batch = batch_range
    first_index = index_offset + start_batch * batch_size
    next_index = first_index
    rng = random.Random(cfg.inference.seed)
    variants = list(motif_configs(cfg))
    draws = worker_draws(cfg, variants, batch_size, start_batch, stop_batch, rng, plan_seed)
    model_cache = {} if model_cache is None else model_cache

    fields = ["index", "motif", "length", "pdb", "valid_disulfides", "disulfide_pairs",
              "unpaired_cys", "backbone_intact", "passes_geometry", "motif_positions",
              "pre_max_cn", "min_cn", "max_cn", "bad_cn_pairs", "max_ca_shift", "min_receptor_distance"]
    manifest = out_dir / f"motif_manifest_{first_index}.csv"
    with TemporaryDirectory(prefix="bondflow_motifs_") as temp, manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, _, _, design in variants:
            for length, count in sorted(draws[name].items()):
                design["length"][0] = length
                full, extra = divmod(count, batch_size)
                groups = [(1, batch_size)] * full if cfg.inference.get("diverse_linkers", False) else [(full, batch_size)]
                for cycles, size in [*groups, (int(extra > 0), extra)]:
                    if not cycles:
                        continue
                    effective = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
                    effective.design_config = design
                    effective.inference.num_designs = size
                    effective.inference.num_cycle = cycles
                    effective.inference.output_prefix = f"{out_dir}/"
                    effective.inference.seed = rng.randrange(2 ** 32)
                    path = Path(temp) / "motif.yaml"
                    OmegaConf.save(effective, path)
                    print(f"Sampling motif {name} at {length} aa: {cycles * size} designs starting at {next_index}", flush=True)
                    metadata = sample_worker(
                        device, path, size, cycles, int(effective.interpolant.sampling.num_timesteps),
                        False, out_dir, False, (0, cycles), model_cache=model_cache,
                        pool_seed_offset=0, output_index_offset=next_index, report_motif_positions=True,
                    )
                    for index in range(next_index, next_index + cycles * size):
                        writer.writerow({
                            "index": index, "motif": name, "length": length,
                            "motif_positions": metadata["motif_positions"][(index - next_index) % size],
                            **assess_candidate(out_dir, index),
                        })
                    handle.flush()
                    next_index += cycles * size
