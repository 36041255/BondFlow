import os
import argparse
import torch
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from BondFlow.models.sampler import Sampler
import BondFlow.data.utils as iu
from BondFlow.experiment.model_eval.performance import StageTimings

def find_project_root(start_path=None):
    """
    查找项目根目录（包含 pyproject.toml 或 BondFlow/ 目录的目录）
    
    Args:
        start_path: 起始搜索路径，如果为 None，则从脚本文件所在目录开始
        
    Returns:
        项目根目录的绝对路径
    """
    if start_path is None:
        # 从脚本文件所在目录开始查找
        script_path = os.path.abspath(__file__)
        start_path = os.path.dirname(script_path)  # BondFlow/ 目录
    
    current = os.path.abspath(start_path)
    
    # 向上查找，直到找到包含 pyproject.toml 或 BondFlow/ 目录的目录
    while True:
        # 检查当前目录是否包含 pyproject.toml
        if os.path.exists(os.path.join(current, 'pyproject.toml')):
            return current
        
        # 检查当前目录是否包含 BondFlow/ 子目录（且不是 BondFlow 本身）
        bondflow_dir = os.path.join(current, 'BondFlow')
        if os.path.isdir(bondflow_dir) and current != bondflow_dir:
            return current
        
        # 到达根目录，停止查找
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    
    # 如果找不到，返回脚本文件所在目录的父目录（原始逻辑的fallback）
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def resolve_relative_path(path, config_dir, check_exists=True, project_root=None):
    """
    解析相对路径，按以下优先级尝试：
    1. 如果已经是绝对路径，直接返回
    2. 相对于项目根目录（包含 pyproject.toml 的目录）
    3. 相对于配置文件所在目录
    4. 相对于当前工作目录
    
    Args:
        path: 路径字符串
        config_dir: 配置文件所在目录
        check_exists: 是否检查路径是否存在（对于输出路径，应该设为False）
        project_root: 项目根目录，如果为 None 则自动查找
        
    Returns:
        解析后的绝对路径（保留末尾的 / 如果原路径有）
    """
    if not path:
        return path
    
    if os.path.isabs(path):
        return path
    
    # 保存末尾的 / 或 os.sep
    ends_with_sep = path.endswith('/') or path.endswith(os.sep)
    
    # 1. 相对于项目根目录（自动查找项目根目录）
    if project_root is None:
        project_root = find_project_root()
    project_relative_path = os.path.join(project_root, path)
    if not check_exists or os.path.exists(project_relative_path):
        resolved = os.path.abspath(project_relative_path)
        # 如果原路径以 / 结尾，确保解析后的路径也以 / 结尾
        if ends_with_sep and not resolved.endswith(os.sep):
            resolved = resolved + os.sep
        return resolved
    
    # 2. 相对于配置文件所在目录
    config_relative_path = os.path.join(config_dir, path)
    if not check_exists or os.path.exists(config_relative_path):
        resolved = os.path.abspath(config_relative_path)
        if ends_with_sep and not resolved.endswith(os.sep):
            resolved = resolved + os.sep
        return resolved
    
    # 3. 相对于当前工作目录
    cwd_path = os.path.join(os.getcwd(), path)
    if not check_exists or os.path.exists(cwd_path):
        resolved = os.path.abspath(cwd_path)
        if ends_with_sep and not resolved.endswith(os.sep):
            resolved = resolved + os.sep
        return resolved
    
    # 如果都不存在，返回相对于项目根目录的路径（让后续代码处理错误）
    resolved = os.path.abspath(project_relative_path)
    if ends_with_sep and not resolved.endswith(os.sep):
        resolved = resolved + os.sep
    return resolved

def resolve_config_paths(cfg, config_dir, project_root=None):
    """
    解析配置文件中所有相对路径为绝对路径
    
    Args:
        cfg: OmegaConf 配置对象
        config_dir: 配置文件所在目录
        project_root: 项目根目录，如果为 None 则自动查找
    """
    # 解析 input_pdb
    if hasattr(cfg.design_config, 'input_pdb') and cfg.design_config.input_pdb:
        cfg.design_config.input_pdb = resolve_relative_path(cfg.design_config.input_pdb, config_dir, project_root=project_root)
    
    # 解析 link_config
    if hasattr(cfg.preprocess, 'link_config') and cfg.preprocess.link_config:
        cfg.preprocess.link_config = resolve_relative_path(cfg.preprocess.link_config, config_dir, project_root=project_root)
    
    # 解析 model.ckpt_path
    if hasattr(cfg.model, 'ckpt_path') and cfg.model.ckpt_path:
        cfg.model.ckpt_path = resolve_relative_path(cfg.model.ckpt_path, config_dir, project_root=project_root)
    
    # 解析 model.model_config_path
    if hasattr(cfg.model, 'model_config_path') and cfg.model.model_config_path:
        cfg.model.model_config_path = resolve_relative_path(cfg.model.model_config_path, config_dir, project_root=project_root)
    
    # 解析 inference.output_prefix（输出路径，不需要检查是否存在）
    if hasattr(cfg.inference, 'output_prefix') and cfg.inference.output_prefix:
        cfg.inference.output_prefix = resolve_relative_path(cfg.inference.output_prefix, config_dir, check_exists=False, project_root=project_root)
        
        # 计算 out_dir（从解析后的 output_prefix）
        out_prefix = cfg.inference.output_prefix
        if out_prefix.endswith('/') or out_prefix.endswith(os.sep):
            # 如果以 / 结尾，说明是目录路径，直接使用（去掉末尾的 /）
            out_dir = out_prefix.rstrip('/').rstrip(os.sep)
        else:
            # 如果没有以 / 结尾，可能是文件路径，取 dirname；或者就是目录路径
            # 检查是否是目录（如果存在的话）
            if os.path.exists(out_prefix) and os.path.isdir(out_prefix):
                out_dir = out_prefix
            else:
                # 假设是文件路径，取 dirname
                out_dir = os.path.dirname(out_prefix)
        
        # 将 out_dir 添加到配置中，方便后续使用
        cfg.inference.out_dir = out_dir

def configure_sampling_seed(cfg, device_type, gpu_id, batch_range, pool_seed_offset=None):
    """Set a deterministic worker seed without requiring a template seed."""
    base_seed = getattr(cfg.inference, "seed", None) if hasattr(cfg, "inference") else None
    if pool_seed_offset is not None:
        seed = int(pool_seed_offset) if base_seed is None else int(base_seed) + int(pool_seed_offset)
    elif base_seed is None:
        return None
    else:
        worker_offset = int(batch_range[0])
        if device_type == "cuda" and gpu_id is not None:
            worker_offset += int(gpu_id) * 1000
        seed = int(base_seed) + worker_offset
    cfg.inference.seed = int(seed) % (2 ** 32)
    return cfg.inference.seed


def run_sampling_worker(device_str, cfg_path, num_designs, num_cycle, num_timesteps, 
                        write_trajectory, out_dir, use_partial_diffusion, batch_range,
                        model_cache=None, profiler=None, pool_seed_offset=None,
                        output_index_offset=0, report_motif_positions=False):
    """
    单个设备上的采样工作函数（支持CPU和GPU）
    
    Args:
        device_str: 设备字符串，如 'cuda:0', 'cpu', 'cuda'
        cfg_path: 配置文件路径
        num_designs: 每个批次的样本数
        num_cycle: 总批次数
        num_timesteps: 时间步数
        write_trajectory: 是否写入轨迹
        out_dir: 输出目录
        use_partial_diffusion: 是否使用部分扩散
        batch_range: (start_batch, end_batch) 该设备处理的批次范围
        output_index_offset: Added to each output index.
        report_motif_positions: Record the fixed peptide positions in the return metadata.
    """
    # 设置设备
    device = torch.device(device_str)
    if device.type == 'cuda':
        if ':' in device_str:
            gpu_id = int(device_str.split(':')[1])
            torch.cuda.set_device(gpu_id)
        else:
            gpu_id = 0
            torch.cuda.set_device(0)
        device_label = f"GPU {gpu_id}"
    else:
        device_label = "CPU"
    
    print(f"[{device_label}] Starting sampling on device {device}, processing batches {batch_range[0]} to {batch_range[1]-1}")
    
    cfg = OmegaConf.load(cfg_path)
    # Multi-process safety: avoid identical RNG streams across workers. The pool
    # supplies a unique offset per design; legacy calls derive it from the batch
    # range and GPU ID.
    base_seed = getattr(cfg.inference, "seed", None) if hasattr(cfg, "inference") else None
    worker_seed = configure_sampling_seed(
        cfg, device.type, gpu_id if device.type == "cuda" else None,
        batch_range, pool_seed_offset=pool_seed_offset,
    )
    if worker_seed is not None:
        offset = int(worker_seed) - int(base_seed) if base_seed is not None else int(worker_seed)
        print(f"[{device_label}] Seed override: base={base_seed}, offset={offset}, worker_seed={worker_seed}")
    
    # 解析相对路径：将相对于配置文件所在目录的路径转换为绝对路径
    config_dir = os.path.dirname(os.path.abspath(cfg_path))
    project_root = find_project_root()
    resolve_config_paths(cfg, config_dir, project_root=project_root)

    if cfg.design_config.get("motif_variants") is not None:
        from BondFlow.motif_mixture import run_motif_mixture

        if batch_range[0] < batch_range[1]:
            return run_motif_mixture(
                cfg, device_str, num_designs, batch_range, output_index_offset,
                model_cache, run_sampling_worker, plan_seed=base_seed,
            )
        return
    
    # 如果存在 model_config_path，加载并解析其中的 ckpt_path
    # 注意：如果主配置文件中已经有 ckpt_path，resolve_config_paths 已经解析过了
    # 只有当主配置文件中没有 ckpt_path 时，才从 model.yaml 中读取并解析
    if hasattr(cfg.model, 'model_config_path') and cfg.model.model_config_path:
        model_config_path = cfg.model.model_config_path
        if os.path.exists(model_config_path):
            # 检查主配置文件中是否已经有 ckpt_path
            has_ckpt_path_in_main = hasattr(cfg.model, 'ckpt_path') and cfg.model.ckpt_path
            if not has_ckpt_path_in_main:
                # 加载 model.yaml 配置文件
                model_conf = OmegaConf.load(model_config_path)
                model_config_dir = os.path.dirname(os.path.abspath(model_config_path))
                
                # 解析 model.yaml 中的 ckpt_path 为绝对路径
                if hasattr(model_conf.model, 'ckpt_path') and model_conf.model.ckpt_path:
                    resolved_ckpt_path = resolve_relative_path(model_conf.model.ckpt_path, model_config_dir, project_root=project_root)
                    # 更新到 cfg.model.ckpt_path，这样后续使用时会优先使用这个绝对路径
                    cfg.model.ckpt_path = resolved_ckpt_path
    
    # 从配置中获取 out_dir（已在 resolve_config_paths 中计算）
    out_dir = getattr(cfg.inference, 'out_dir', None)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    
    profiler = profiler if profiler is not None else StageTimings(
        device=device, enabled=bool(getattr(cfg.inference, 'profile_stages', False)))
    initialization_started = profiler.start()
    model_load_before = profiler.seconds.get('model_load_seconds', 0.0)
    sampler = Sampler(cfg, device=device, model_cache=model_cache, profiler=profiler)
    # Model construction is reported separately. Keep sampler_init_seconds as
    # the remaining setup cost so stage totals do not double-count loading.
    sampler_init_elapsed = profiler.stop('sampler_init_seconds', initialization_started)
    model_load_elapsed = profiler.seconds.get('model_load_seconds', 0.0) - model_load_before
    if sampler_init_elapsed is not None and model_load_elapsed:
        profiler.seconds['sampler_init_seconds'] = max(
            0.0, sampler_init_elapsed - model_load_elapsed)
    target_started = profiler.start()
    debug_tensors = bool(getattr(cfg.inference, 'debug_tensors', False))
    
    start_batch, end_batch = batch_range
    num_batches_this_gpu = end_batch - start_batch
    
    if use_partial_diffusion:
        partial_t = cfg.design_config.partial_t
        
        # Build Target strictly from YAML
        pdb_parsed = iu.process_target(
            cfg.design_config.input_pdb,
            parse_hetatom=False,
            center=False,
            parse_link=True,
            link_csv_path=getattr(cfg.preprocess, 'link_config', None),
        )
        target = iu.Target(cfg.design_config, pdb_parsed, nc_pos_prob=0.0, inference=True)

        # Derive inputs from Target
        L = target.full_seq.shape[0]
        rf_idx = target.full_rf_idx[None, :].to(device)
        pdb_idx = [target.full_pdb_idx]
        res_mask = torch.ones(L, dtype=torch.bool, device=device)[None, :]
        str_mask = target.full_mask_str[None, :].to(device)
        seq_mask = target.full_mask_seq[None, :].to(device)
        bond_mask = target.full_bond_mask[None, :, :].to(device)
        head_mask = target.full_head_mask[None, :].to(device)
        tail_mask = target.full_tail_mask[None, :].to(device)
        N_C_anchor = target.full_N_C_anchor[None, :, :, :].to(device)
        chain_ids = target.full_chain_ids[None, :].to(device)
        hotspots = target.full_hotspot[None, :].to(device)
        
        # PLM / full-structure metadata
        if 'pdb_id' in pdb_parsed:
            pdb_core_id = [pdb_parsed['pdb_id']] * num_designs
        else:
            pdb_basename = os.path.splitext(os.path.basename(cfg.design_config.input_pdb))[0]
            pdb_core_id = [pdb_basename] * num_designs

        assert getattr(target, "pdb_seq_full", None) is not None, "Target.pdb_seq_full must be set in YAML"
        assert getattr(target, "pdb_idx_full", None) is not None, "Target.pdb_idx_full must be set in YAML"
        assert getattr(target, "full_origin_pdb_idx", None) is not None, "Target.full_origin_pdb_idx must be set in YAML"
        pdb_seq_full = [getattr(target, "pdb_seq_full", None)] * num_designs
        pdb_idx_full = [getattr(target, "pdb_idx_full", None)] * num_designs
        origin_pdb_idx = [target.full_origin_pdb_idx] * num_designs
        if debug_tensors:
            # INSERT_YOUR_CODE
            print("Target成员变量名：", list(vars(target).keys()))
            print("length:",L)
            print("str_mask:",str_mask)
            print("res_mask:",res_mask)
            print("seq_mask:",seq_mask)
            print("head_mask:",head_mask)
            print("tail_mask:",tail_mask)
            print("seq_full:",target.full_seq)
            torch.set_printoptions(profile="full")
            print("bond_mask:",bond_mask[0])
            torch.set_printoptions(profile="default") # rese
            
            print("rf_idx:",rf_idx)
            print("pdb_idx:",pdb_idx)
            print("full_bond_matrix",target.full_bond_matrix)
            print("N_C_anchor",torch.where(N_C_anchor))
            print("origin_pdb_idx",origin_pdb_idx[0])
            print("pdb_core_id",pdb_core_id[0])
            print("pdb_idx_full",pdb_idx_full[0])
            print("pdb_seq_full",pdb_seq_full[0])
        # 准备目标数据用于 partial diffusion
        xyz_target = target.full_xyz[None, :, :3, :].to(device)
        seq_target = target.full_seq[None, :].to(device)
        ss_target = target.full_bond_matrix[None, :, :].to(device)
        
        profiler.stop('target_preprocess_seconds', target_started)
        print(f"[{device_label}] Processing {num_batches_this_gpu} batches (total: {num_batches_this_gpu * num_designs} designs)")
        for local_batch_i in range(num_batches_this_gpu):
            global_batch_i = start_batch + local_batch_i
            start_index = output_index_offset + global_batch_i * num_designs
            print(f"[{device_label}] Batch {global_batch_i}/{num_cycle-1}, start_index={start_index}")
            
            sampler.sample_from_partial(
                xyz_target=xyz_target,
                seq_target=seq_target,
                ss_target=ss_target,
                num_batch=num_designs,
                num_res=L,
                N_C_anchor=N_C_anchor.repeat(num_designs, 1, 1, 1),
                partial_t=partial_t,
                num_timesteps=num_timesteps,
                rf_idx=rf_idx.repeat(num_designs, 1),
                pdb_idx=pdb_idx * num_designs,
                res_mask=res_mask.repeat(num_designs, 1),
                str_mask=str_mask.repeat(num_designs, 1),
                seq_mask=seq_mask.repeat(num_designs, 1),
                bond_mask=bond_mask.repeat(num_designs, 1, 1),
                head_mask=head_mask.repeat(num_designs, 1),
                tail_mask=tail_mask.repeat(num_designs, 1),
                record_trajectory=write_trajectory,
                out_pdb_dir=out_dir,
                chain_ids=chain_ids.repeat(num_designs, 1),
                origin_pdb_idx=origin_pdb_idx,
                pdb_seq_full=pdb_seq_full,
                pdb_idx_full=pdb_idx_full,
                pdb_core_id=pdb_core_id,
                hotspots=hotspots.repeat(num_designs, 1),
                start_index=int(start_index),
                pdb_parsed=pdb_parsed,  # 传递原始PDB数据
            )
    else:
        # Full diffusion from prior
        if getattr(cfg.design_config, "contigs", None) is not None:
            pdb_parsed = None
            if getattr(cfg.design_config, "input_pdb", None):
                pdb_parsed = iu.process_target(
                    cfg.design_config.input_pdb,
                    parse_hetatom=False,
                    center=False,
                    parse_link=True,
                    link_csv_path=getattr(cfg.preprocess, "link_config", None),
                )
            else:
                pdb_parsed = {"pdb_id": "prior", "chains": [], "pdb_idx": []}

            if report_motif_positions and cfg.inference.get("diverse_linkers", False):
                import random
                from BondFlow.motif_mixture import layout_targets

                targets = layout_targets(cfg.design_config, pdb_parsed, num_designs, random.Random(worker_seed))
            else:
                target = iu.Target(cfg.design_config, pdb_parsed, nc_pos_prob=0.0, inference=True)
                targets = [target] * num_designs

            if report_motif_positions:
                from BondFlow.motif_mixture import motif_positions

                profiler.metadata["motif_positions"] = [motif_positions(t) for t in targets]

            def stack_field(name):
                return torch.stack([getattr(t, name) for t in targets]).to(device)

            L = targets[0].full_seq.shape[0]
            rf_idx = stack_field("full_rf_idx")
            pdb_idx = [t.full_pdb_idx for t in targets]
            res_mask = torch.ones((num_designs, L), dtype=torch.bool, device=device)
            str_mask = stack_field("full_mask_str")
            seq_mask = stack_field("full_mask_seq")
            bond_mask = stack_field("full_bond_mask")
            head_mask = stack_field("full_head_mask")
            tail_mask = stack_field("full_tail_mask")
            N_C_anchor = stack_field("full_N_C_anchor")
            chain_ids = stack_field("full_chain_ids")
            hotspots = stack_field("full_hotspot")
            seq_init = stack_field("full_seq")
            ss_init = stack_field("full_bond_matrix")
            xyz_init = stack_field("full_xyz")[:, :, :3, :]

            pdb_core_id = [pdb_parsed.get("pdb_id", "prior")] * num_designs
            if not getattr(cfg.design_config, "input_pdb", None):
                origin_pdb_idx = pdb_idx
                pdb_idx_full = pdb_idx
                pdb_seq_full = [t.full_seq.detach().cpu() for t in targets]
            else:
                origin_pdb_idx = [t.full_origin_pdb_idx for t in targets]
                pdb_seq_full = [t.pdb_seq_full for t in targets]
                pdb_idx_full = [t.pdb_idx_full for t in targets]
            if debug_tensors:
                print("rf_idx",rf_idx)
                print("pdb_idx",pdb_idx)
                print("res_mask",res_mask)
                print("str_mask",str_mask)
                print("seq_mask",seq_mask)
                print("head_mask",head_mask)
                print("tail_mask",tail_mask)
                # 打印完整的 bond_mask 和 ss_init
                torch.set_printoptions(profile="full")
                print("bond_mask", bond_mask[0])
                print("ss_init", ss_init[0])
                torch.set_printoptions(profile="default") # reset
                print("seq_init",seq_init)
                print("N_C_anchor",N_C_anchor)
                print("chain_ids",chain_ids)
                print("origin_pdb_idx",origin_pdb_idx[0])
                print("pdb_seq_full",pdb_seq_full[0])
                print("pdb_idx_full",pdb_idx_full[0])
                print("pdb_core_id",pdb_core_id)
                print("hotspots",hotspots)
            profiler.stop('target_preprocess_seconds', target_started)
            total = num_cycle * num_designs
            print(f"Running prior sampling in {num_cycle} batches x {num_designs} designs = {total} total")
            print(f"[{device_label}] Processing {num_batches_this_gpu} batches (total: {num_batches_this_gpu * num_designs} designs)")
            for local_batch_i in range(num_batches_this_gpu):
                global_batch_i = start_batch + local_batch_i
                start_index = output_index_offset + global_batch_i * num_designs
                print(f"[{device_label}] Batch {global_batch_i}/{num_cycle-1}, start_index={start_index}")
                
                sampler.sample_from_prior(
                    num_batch=num_designs,
                    num_res=L,
                    num_timesteps=num_timesteps,
                    rf_idx=rf_idx,
                    pdb_idx=pdb_idx,
                    res_mask=res_mask,
                    str_mask=str_mask,
                    seq_mask=seq_mask,
                    bond_mask=bond_mask,
                    seq_init=seq_init,
                    ss_init=ss_init,
                    xyz_init=xyz_init,
                    head_mask=head_mask,
                    tail_mask=tail_mask,
                    N_C_anchor=N_C_anchor,
                    record_trajectory=False,
                    out_pdb_dir=out_dir,
                    chain_ids=chain_ids,
                    origin_pdb_idx=origin_pdb_idx,
                    pdb_seq_full=pdb_seq_full,
                    pdb_idx_full=pdb_idx_full,
                    pdb_core_id=pdb_core_id,
                    hotspots=hotspots,
                    start_index=int(start_index),
                    pdb_parsed=pdb_parsed if getattr(cfg.design_config, 'input_pdb', None) else None,  # 传递原始PDB数据，用于写入完整链
                )
        else:
            profiler.stop('target_preprocess_seconds', target_started)
            # Legacy pure-prior mode
            assert cfg.design_config.length is not None, "design_config.length must be set in YAML"
            print(f"[{device_label}] Processing {num_batches_this_gpu} batches (total: {num_batches_this_gpu * num_designs} designs)")
            for local_batch_i in range(num_batches_this_gpu):
                global_batch_i = start_batch + local_batch_i
                start_index = output_index_offset + global_batch_i * num_designs
                print(f"[{device_label}] Batch {global_batch_i}/{num_cycle-1}, start_index={start_index}")
                
                sampler.sample_from_prior(
                    num_batch=num_designs,
                    num_res=cfg.design_config.length,
                    num_timesteps=num_timesteps,
                    record_trajectory=False,
                    out_pdb_dir=out_dir,
                    start_index=int(start_index),
                )
    
    # Drop diagnostic references to task tensors; cached model parameters survive.
    for model in (sampler.model, getattr(sampler, 'sidechain_model', None)):
        if model is not None and hasattr(model, 'last_input_feats'):
            model.last_input_feats = None
    print(f"[{device_label}] Finished all batches")
    return {'stages': dict(profiler.seconds), **profiler.metadata}

def main():
    parser = argparse.ArgumentParser(description="Cyclize a segment using only YAML configuration")
    parser.add_argument("--cfg", default="./config/cyclize.yaml", help="Config yaml path")
    parser.add_argument("--device", default="auto", help="Device selection: 'auto', 'cpu', 'cuda', 'cuda:0', or multiple GPUs like 'cuda:0,cuda:1,cuda:2'")
    parser.add_argument("--dry-run", action="store_true", help="Validate motif variants and print a sampling plan")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.cfg)
    
    # 解析相对路径：将相对于配置文件所在目录的路径转换为绝对路径
    config_dir = os.path.dirname(os.path.abspath(args.cfg))
    project_root = find_project_root()
    resolve_config_paths(cfg, config_dir, project_root=project_root)

    if args.dry_run:
        if cfg.design_config.get("motif_variants") is None:
            parser.error("--dry-run requires design_config.motif_variants")
        from BondFlow.motif_mixture import check_motif_plan

        check_motif_plan(cfg)
        return
    
    num_designs = int(getattr(cfg.inference, 'num_designs', 1)) if hasattr(cfg, 'inference') else 1
    num_cycle = cfg.inference.num_cycle
    num_timesteps = int(cfg.interpolant.sampling.num_timesteps)
    write_trajectory = cfg.inference.write_trajectory

    assert cfg.inference.output_prefix is not None, "inference.output_prefix must be set in YAML"
    
    # 从配置中获取 out_dir（已在 resolve_config_paths 中计算）
    out_dir = getattr(cfg.inference, 'out_dir', None)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    use_partial_diffusion = getattr(cfg.design_config, 'use_partial_diffusion', False)
    assert cfg.design_config.use_partial_diffusion is not None, "design_config.use_partial_diffusion must be set in YAML"
    
    # Parse device argument to determine GPU list
    device_str = args.device.strip()
    
    # Check if multiple GPUs are specified (comma-separated)
    if ',' in device_str:
        # Multi-GPU mode: parse comma-separated GPU list
        gpu_strs = [g.strip() for g in device_str.split(',')]
        gpu_ids = []
        for gpu_str in gpu_strs:
            if gpu_str.startswith('cuda:'):
                gpu_id = int(gpu_str.split(':')[1])
                gpu_ids.append(gpu_id)
            elif gpu_str == 'cuda':
                # If just 'cuda', use GPU 0
                gpu_ids.append(0)
            else:
                raise ValueError(f"Invalid GPU specification: {gpu_str}. Use 'cuda:0', 'cuda:1', etc.")
        
        num_gpus = len(gpu_ids)
        available_gpus = torch.cuda.device_count()
        for gpu_id in gpu_ids:
            if gpu_id >= available_gpus:
                raise ValueError(f"GPU {gpu_id} not available. Only {available_gpus} GPUs detected.")
        
        print(f"Multi-GPU mode: Using {num_gpus} GPUs: {gpu_ids}")
        use_multiprocessing = True
        device = None  # Will be set per process
    elif device_str == "auto":
        # Single GPU mode: auto-select
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Single GPU mode: Selected device: {device}")
        num_gpus = 1
        use_multiprocessing = False
        gpu_ids = None
    elif device_str.startswith("cuda:"):
        # Single GPU mode: specific GPU
        gpu_id = int(device_str.split(':')[1])
        available_gpus = torch.cuda.device_count()
        if gpu_id >= available_gpus:
            raise ValueError(f"GPU {gpu_id} not available. Only {available_gpus} GPUs detected.")
        device = torch.device(device_str)
        print(f"Single GPU mode: Selected device: {device}")
        num_gpus = 1
        use_multiprocessing = False
        gpu_ids = None
    else:
        # Single GPU mode: cpu or cuda (default)
        device = torch.device(device_str)
        print(f"Single GPU mode: Selected device: {device}")
        num_gpus = 1
        use_multiprocessing = False
        gpu_ids = None
    
    if use_multiprocessing:
        # Multi-GPU parallel sampling
        # Distribute batches across GPUs
        batches_per_gpu = num_cycle // num_gpus  # 每个GPU至少处理的cycle数
        remainder = num_cycle % num_gpus  # 余数，需要分配给前几个GPU
        
        batch_ranges = []
        start = 0
        for i in range(num_gpus):
            # 前 remainder 个GPU多处理1个cycle
            end = start + batches_per_gpu + (1 if i < remainder else 0)
            batch_ranges.append((start, end))
            start = end
        
        print(f"\n{'='*60}")
        print(f"Multi-GPU Sampling Configuration:")
        print(f"  Total cycles: {num_cycle}")
        print(f"  Number of GPUs: {num_gpus}")
        print(f"  Base cycles per GPU: {batches_per_gpu}")
        if remainder > 0:
            print(f"  Extra cycles: {remainder} GPU(s) will process {batches_per_gpu + 1} cycles")
        print(f"{'='*60}")
        print(f"Batch distribution across {num_gpus} GPUs:")
        for i, gpu_id in enumerate(gpu_ids):
            start_batch, end_batch = batch_ranges[i]
            num_cycles_this_gpu = end_batch - start_batch
            print(f"  GPU {gpu_id}: cycles {start_batch} to {end_batch-1} ({num_cycles_this_gpu} cycles, {num_cycles_this_gpu * num_designs} designs)")
        print(f"{'='*60}\n")
        
        # Set multiprocessing start method
        mp.set_start_method('spawn', force=True)
        
        # Launch processes
        processes = []
        for i, gpu_id in enumerate(gpu_ids):
            device_str = f"cuda:{gpu_id}"
            p = mp.Process(
                target=run_sampling_worker,
                args=(
                    device_str, args.cfg, num_designs, num_cycle, num_timesteps,
                    write_trajectory, out_dir, use_partial_diffusion, batch_ranges[i]
                )
            )
            p.start()
            processes.append(p)
        
        # Wait for all processes to complete
        for p in processes:
            p.join()
        if any(p.exitcode != 0 for p in processes):
            raise RuntimeError("One or more GPU sampling workers failed")
        
        print("All GPU processes completed")
    else:
        # Single GPU/CPU mode: use the same worker function
        device_str = str(device)  # Convert torch.device to string
        batch_range = (0, num_cycle)  # Process all cycles
        run_sampling_worker(
            device_str, args.cfg, num_designs, num_cycle, num_timesteps,
            write_trajectory, out_dir, use_partial_diffusion, batch_range
        )

if __name__ == "__main__":
    main()
