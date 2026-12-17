"""Local peptide geometry minimization for grafted linker backbones."""

import math

import torch
import torch.nn.functional as F


@torch.enable_grad()
def close_linkers(xyz, movable, pairs, steps, receptor_ca=None):
    """Fit rigid residue frames to trans peptide bonds, keeping motif frames fixed.

    xyz contains N, CA, C and optionally side-chain atoms. For cystine, SG is
    atom 5 in atom14. Optimize each short chain independently on the CPU.
    """
    original = xyz.detach().cpu().double()
    ca = original[:, 1:2]
    local = original.nan_to_num() - ca
    delta = torch.zeros((len(xyz), 6), dtype=ca.dtype, requires_grad=True)
    mask = movable.cpu().bool().unsqueeze(-1)
    optimizer = torch.optim.LBFGS([delta], max_iter=steps, line_search_fn="strong_wolfe")
    left, right = torch.triu_indices(len(xyz), len(xyz), offset=2)
    if receptor_ca is not None:
        receptor_ca = receptor_ca.detach().cpu().double()

    def transformed():
        shift, vector = (delta * mask).chunk(2, dim=-1)
        # Rotate about CA with a normalized quaternion proportional to (1, v).
        v = vector[:, None, :]
        cross = torch.linalg.cross(v, local)
        rotation = 2 * (cross + torch.linalg.cross(v, cross)) / (1 + v.square().sum(-1, keepdim=True))
        return original.nan_to_num() + rotation + shift[:, None, :]

    def objective():
        optimizer.zero_grad()
        coords = transformed()
        n, alpha, c = coords[:, :3].unbind(1)
        cn = n[1:] - c[:-1]
        axis = F.normalize(cn, dim=-1)
        u = F.normalize(alpha[:-1] - c[:-1], dim=-1)
        v = F.normalize(alpha[1:] - n[1:], dim=-1)
        # C-N, CA-C-N, C-N-CA and the two opposite projections for trans omega.
        loss = ((cn.norm(dim=-1) - 1.329) / .035).square().sum()
        loss += (((u * axis).sum(-1) - math.cos(math.radians(116.2))) / .06).square().sum()
        loss += (((v * -axis).sum(-1) - math.cos(math.radians(121.7))) / .06).square().sum()
        loss += (torch.linalg.cross(u + v, axis) / .10).square().sum()
        loss += delta.square().sum()
        loss += (F.relu(3.6 - (alpha[left] - alpha[right]).norm(dim=-1)) / .2).square().sum()
        if receptor_ca is not None:
            loss += (F.relu(3.8 - torch.cdist(alpha, receptor_ca)) / .2).square().sum()
        for i, j in pairs:
            loss += ((coords[i, 5] - coords[j, 5]).norm() - 2.05).square() / .06**2
        loss.backward()
        return loss

    optimizer.step(objective)
    result = transformed().detach()
    if not result.isfinite().all():
        return xyz
    return torch.where(original.isfinite(), result, original).to(xyz)


def close_peptide_batch(xyz, movable, pdb_idx, head, tail, seq, bonds, steps):
    from rfdiff.chemical import aa2num

    result = xyz.clone()
    for b, indices in enumerate(pdb_idx):
        body = ~(head[b].bool() | tail[b].bool())
        peptide = torch.tensor([ch == "A" for ch, _ in indices], device=xyz.device) & body
        cys = seq[b, peptide] == aa2num["CYS"]
        links = (bonds[b][peptide][:, peptide] > .5) & cys[:, None] & cys[None, :]
        pairs = links.triu(1).nonzero().tolist()
        result[b, peptide] = close_linkers(
            xyz[b, peptide], movable[b, peptide], pairs, steps, xyz[b, body & ~peptide, 1]
        )
    return result
