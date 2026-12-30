"""OCFNet for point cloud registration (Mei et al., ICME 2022).

The sparse encoder produces super-points at stride 8. Self- and cross-attention
update their features before coarse matching. Each matched pair of super-points
defines two Voronoi patches for point-level refinement. Both stages use
log-domain Sinkhorn iterations with uniform or overlap-weighted marginals.

OCFLoss derives patch visibility and overlap from ground-truth point pairs.
"""
import numpy as np
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import spconv.pytorch as spconv

from models.common import (get_norm, sparse_relu, sparse_cat, to_dense_batch,
                           from_dense_batch, masked_instance_norm)
from lib.utils import square_distance
from models.attention import AttentionalPropagation, OverlapAttention, RoPE3D
from models.residual_block import get_block


# ---------------------------------------------------------------------------------------
# optimal transport
# ---------------------------------------------------------------------------------------

def log_sinkhorn(scores, log_mu, log_nu, iters):
    """Sinkhorn-Knopp in log space (SuperGlue / CoFiNet formulation).

    scores: [B, N, M] log kernel, log_mu: [B, N], log_nu: [B, M] log marginals.
    """
    u, v = torch.zeros_like(log_mu), torch.zeros_like(log_nu)
    for _ in range(iters):
        u = log_mu - torch.logsumexp(scores + v.unsqueeze(1), dim=2)
        v = log_nu - torch.logsumexp(scores + u.unsqueeze(2), dim=1)
    return scores + u.unsqueeze(2) + v.unsqueeze(1)


def overlap_optimal_transport(cost, mu, nu, bin_cost, iters=20, epsilon=0.05, eps=1e-9,
                              dustbin=True):
    """Solve optimal transport with uniform or overlap marginals (Eqs. 2 and 5).

    cost:     [B, N, M] distances or log-potentials when epsilon is None
    mu, nu:   [B, N], [B, M] source and target masses with zeros for padding
    bin_cost: learned cost for unmatched entries

    Returns the log transport plan of shape [B, N+1, M+1], including slack.
    """
    B, N, M = cost.shape
    bins = bin_cost.expand(B, 1, 1)
    cost = torch.cat([torch.cat([cost, bins.expand(B, N, 1)], dim=-1),
                      torch.cat([bins.expand(B, 1, M), torch.zeros_like(bins)], dim=-1)], dim=1)

    if dustbin:
        # the slack of one side takes the whole mass of the other, so both totals agree
        mu_total, nu_total = mu.sum(-1, keepdim=True), nu.sum(-1, keepdim=True)
        mu = torch.cat([mu, nu_total], dim=-1)
        nu = torch.cat([nu, mu_total], dim=-1)
        total = mu.sum(-1, keepdim=True).clamp(min=eps)
        log_mu = (mu / total).clamp(min=eps).log()
        log_nu = (nu / total).clamp(min=eps).log()
    else:
        # Normalise each side independently. Keep the slack entries at epsilon
        # so both modes return the same plan shape.
        total = mu.sum(-1, keepdim=True).clamp(min=eps)
        mu = torch.cat([mu / total, torch.full_like(mu[..., :1], eps)], dim=-1)
        total = nu.sum(-1, keepdim=True).clamp(min=eps)
        nu = torch.cat([nu / total, torch.full_like(nu[..., :1], eps)], dim=-1)
        log_mu, log_nu = mu.clamp(min=eps).log(), nu.clamp(min=eps).log()
        total = torch.ones_like(total)

    log_plan = log_sinkhorn(cost if epsilon is None else -cost / epsilon, log_mu, log_nu, iters)
    return log_plan + total.log().unsqueeze(-1)  # undo the normalisation


def overlap_bias(cost, src_score, tgt_score, weight, epsilon=None, eps=1e-6):
    """Add the weighted log overlap of both endpoints to each log-potential.

    With epsilon=None, cost is already a log-potential. For distance costs
    the transport kernel uses -cost / epsilon.
    """
    bias = (weight * (src_score.clamp(min=eps).log()[..., :, None]
                      + tgt_score.clamp(min=eps).log()[..., None, :]))
    return cost + bias if epsilon is None else cost - epsilon * bias


def feature_similarity(feats0, feats1, temperature=None):
    """Compute dot products scaled by 1/sqrt(d) as in CoFiNet, Eq. (1).

    When supplied, temperature scales the cosine similarity of unit descriptors.
    """
    if temperature is None:
        return torch.einsum('bnc,bmc->bnm', feats0, feats1) / feats0.shape[-1] ** 0.5
    return torch.einsum('bnc,bmc->bnm', F.normalize(feats0, p=2, dim=-1),
                        F.normalize(feats1, p=2, dim=-1)) * temperature


def normalised_feature_cost(feats0, feats1):
    """C_ij = || f_i/||f_i|| - f_j/||f_j|| ||_2, the transport cost of the paper."""
    return torch.cdist(F.normalize(feats0, p=2, dim=-1), F.normalize(feats1, p=2, dim=-1))


def mutual_top_matches(plan, threshold, src_mask=None, tgt_mask=None):
    """Eq. (3): mutual maxima of the transport plan above `threshold`.

    plan: [B, N, M]. Returns [P, 3] rows (batch, i, j) for the whole batch at once.
    """
    if src_mask is not None:
        plan = plan.masked_fill(~src_mask[:, :, None], -1.0).masked_fill(~tgt_mask[:, None, :], -1.0)
    keep = ((plan >= plan.max(dim=2, keepdim=True).values)
            & (plan >= plan.max(dim=1, keepdim=True).values)
            & (plan > threshold))
    return torch.nonzero(keep, as_tuple=False)


def top_k_matches(plan, k, src_mask=None, tgt_mask=None):
    """Return up to k valid (batch, source, target) triples per sample.

    Used when too few mutual maxima pass the coarse matching threshold.
    """
    B, N, M = plan.shape
    if src_mask is not None:
        plan = (plan.masked_fill(~src_mask[:, :, None], -float('inf'))
                    .masked_fill(~tgt_mask[:, None, :], -float('inf')))
    scores, flat = plan.flatten(1).topk(min(k, N * M), dim=-1)
    batch = torch.arange(B, device=plan.device)[:, None].expand_as(flat)
    keep = torch.isfinite(scores)                       # samples smaller than k pad with -inf
    return torch.stack([batch[keep], flat[keep] // M, flat[keep] % M], dim=1)


def ground_truth_coarse_pairs(correspondence, src_patch_id, tgt_patch_id):
    """Super-point pairs whose patches share at least one ground-truth correspondence.

    Global patch indices map all point pairs in the batch to training targets.
    """
    if correspondence.numel() == 0:
        return correspondence.new_zeros(0, 2)
    pairs = torch.stack([src_patch_id[correspondence[:, 0]],
                         tgt_patch_id[correspondence[:, 1]]], dim=1)
    return torch.unique(pairs, dim=0)


# ---------------------------------------------------------------------------------------
# geometry aware overlap attention (section 2.2)
# ---------------------------------------------------------------------------------------

class GeometricPositionalEncoding(nn.Module):
    """f^e_i = phi(||p_i - p_c||) + max_{x in N_i} varphi(angle(p_i - p_c, p_x - p_c)).

    p_c is the cloud centroid and N_i contains the k nearest neighbours of p_i.
    Both phi and varphi apply a linear projection followed by a ReLU.
    """

    def __init__(self, feature_dim, k=5):
        super().__init__()
        self.k = k
        self.radial = nn.Sequential(nn.Linear(1, feature_dim), nn.ReLU())
        self.angular = nn.Sequential(nn.Linear(1, feature_dim), nn.ReLU())

    def forward(self, coords, mask=None):
        """coords: [B, N, 3] -> [B, N, C]."""
        xyz = coords                                                    # [B, N, 3]
        valid = mask if mask is not None else torch.ones(
            xyz.shape[:2], dtype=torch.bool, device=xyz.device)

        counts = valid.sum(dim=1, keepdim=True).clamp(min=1).unsqueeze(-1)
        centre = (xyz * valid[..., None]).sum(dim=1, keepdim=True) / counts
        offset = xyz - centre                                           # p_i - p_c
        radius = offset.norm(dim=-1, keepdim=True)                      # [B, N, 1]

        dist = torch.cdist(xyz, xyz, compute_mode='donot_use_mm_for_euclid_dist')
        dist = dist.masked_fill(~valid[:, None, :], float('inf'))
        k = max(1, min(self.k, int(valid.sum(-1).min().item()) - 1))
        idx = dist.topk(k=k + 1, dim=-1, largest=False, sorted=True).indices[..., 1:]

        neighbour = torch.gather(offset.unsqueeze(1).expand(-1, xyz.shape[1], -1, -1), 2,
                                 idx[..., None].expand(-1, -1, -1, 3))  # [B, N, k, 3]
        cos = F.cosine_similarity(offset[:, :, None, :], neighbour, dim=-1).clamp(-1, 1)
        angle = torch.acos(cos).unsqueeze(-1)                           # [B, N, k, 1]

        encoding = self.radial(radius) + self.angular(angle).max(dim=2).values
        return encoding                                                 # [B, N, C]


class OverlapScoreHead(nn.Module):
    """Overlap score of section 2.2: mu_i = g_beta([f_i, w_i^T g_alpha(F_other)]).

    Cross-attention aggregates the other cloud's scores from g_alpha.
    g_beta combines these scores with local features to estimate overlap.
    """

    def __init__(self, feature_dim, instance_norm=True, prior=0.08, rich=False):
        super().__init__()
        # Pointwise projections preserve the [B, N, C] layout.
        self.alpha = nn.Linear(feature_dim, 1)
        # Optional inputs are the maximum and top-10 mean cosine similarity
        # and the entropy of the cross-attention weights.
        self.rich = rich
        extra = 4 if rich else 1
        self.beta = (nn.Sequential(nn.Linear(feature_dim + extra, feature_dim), nn.ReLU(),
                                   nn.Linear(feature_dim, 1))
                     if rich else nn.Linear(feature_dim + extra, 1))
        self.instance_norm = instance_norm

        # Initialise the sigmoid output at the overlap prior for a zero logit.
        bias = float(np.log(prior / (1 - prior)))
        self.alpha_affine = nn.Parameter(torch.tensor([1.0, bias]))
        self.beta_affine = nn.Parameter(torch.tensor([1.0, bias]))

    def _norm_sigmoid(self, x, mask, affine):
        """x: [B, N, 1], normalised over the points of each sample."""
        if self.instance_norm:
            if mask is None:
                mask = x.new_ones(x.shape[:-1], dtype=torch.bool)
            x = masked_instance_norm(x, mask)
        return torch.sigmoid(x * affine[0] + affine[1])

    def forward(self, feats, other_feats, mask=None, other_mask=None):
        """feats: [B, N, C], other_feats: [B, M, C] -> scores [B, N] in [0, 1]."""
        other_scores = self._norm_sigmoid(self.alpha(other_feats), other_mask,
                                          self.alpha_affine)                     # [B, M, 1]

        weights = torch.einsum('bnc,bmc->bnm', feats, other_feats)
        if other_mask is not None:
            weights = weights.masked_fill(~other_mask[:, None, :], -1e9)
        weights = torch.softmax(weights, dim=-1)

        borrowed = torch.einsum('bnm,bmc->bnc', weights, other_scores)           # [B, N, 1]
        evidence = [feats, borrowed]
        if self.rich:
            similarity = F.normalize(feats, dim=-1) @ F.normalize(other_feats, dim=-1).transpose(1, 2)
            if other_mask is not None:
                similarity = similarity.masked_fill(~other_mask[:, None, :], -1.0)
            best = similarity.max(dim=-1).values
            top = similarity.topk(min(10, similarity.shape[-1]), dim=-1).values.mean(-1)
            entropy = -(weights.clamp(min=1e-9) * weights.clamp(min=1e-9).log()).sum(-1)
            evidence += [best[..., None], top[..., None], entropy[..., None]]
        scores = self._norm_sigmoid(self.beta(torch.cat(evidence, dim=-1)), mask,
                                    self.beta_affine)
        return scores.squeeze(-1)


# Centre signed voxel offsets in the rotary embedding table.
PATCH_ROPE_SPAN = 64


class PatchRefiner(nn.Module):
    """Refine features and estimate overlap for each pair of matched patches.

    Cross-attention conditions each point's descriptor and visibility on the
    opposite patch. The resulting scores can serve as fine transport marginals.
    """

    def __init__(self, feature_dim, num_heads=4):
        super().__init__()
        self.cross = AttentionalPropagation(feature_dim, num_heads)
        self.score = nn.Linear(feature_dim, 1)
        # CoFiNet's l_final_proj, the fine-level counterpart of final_proj
        self.final_proj = nn.Linear(feature_dim, feature_dim, bias=True)
        # Encode local voxel offsets relative to the super-point.
        self.rope = RoPE3D(feature_dim // num_heads, theta=10.0,
                           max_grid_size=(PATCH_ROPE_SPAN,) * 3)

    def forward(self, src_feats, tgt_feats, src_mask, tgt_mask,
                src_offsets=None, tgt_offsets=None):
        """[P, K, C] features, [P, K] masks, [P, K, 3] voxel offsets from the super-point."""
        src_cis = self.rope(src_offsets + PATCH_ROPE_SPAN // 2) if src_offsets is not None else None
        tgt_cis = self.rope(tgt_offsets + PATCH_ROPE_SPAN // 2) if tgt_offsets is not None else None
        src = src_feats + self.cross(src_feats, tgt_feats, src_mask, tgt_mask, src_cis)
        tgt = tgt_feats + self.cross(tgt_feats, src_feats, tgt_mask, src_mask, tgt_cis)
        src, tgt = self.final_proj(src), self.final_proj(tgt)
        return (src, tgt,
                torch.sigmoid(self.score(src)).squeeze(-1),
                torch.sigmoid(self.score(tgt)).squeeze(-1))


# ---------------------------------------------------------------------------------------
# patches (section 2.3)
# ---------------------------------------------------------------------------------------

def assign_to_super_points(points, point_batch, super_points, super_batch, budget=4_000_000):
    """Find each point's nearest super-point in the same sample (Eq. 4).

    Masking cross-sample distances avoids precision loss from large coordinate
    offsets in float32. The budget limits the size of each distance matrix.
    """
    chunk = max(1, budget // max(1, super_points.shape[0]))
    out = torch.zeros(points.shape[0], dtype=torch.long, device=points.device)
    for start in range(0, points.shape[0], chunk):
        stop = start + chunk
        distance = torch.cdist(points[start:stop], super_points)
        distance = distance.masked_fill(
            point_batch[start:stop, None] != super_batch[None, :], float('inf'))
        out[start:stop] = distance.argmin(dim=1)
    return out


def pack_indices(indices, span=8192):
    """[N, 4] (batch, x, y, z) voxel indices -> one int64 key each, for set membership."""
    a = indices.long()
    return ((a[:, 0] * span + a[:, 1]) * span + a[:, 2]) * span + a[:, 3]


def super_point_positions(fine_indices, fine_xyz, super_indices, stride, sample=True):
    """Represent each super-point by a member of its encoder cell.

    Kernel-2, stride-2 convolutions map fine voxels to cells by floor division.
    Sample a member uniformly during training and use the first at inference.
    """
    key = torch.cat([fine_indices[:, :1],
                     torch.div(fine_indices[:, 1:], stride, rounding_mode='floor')], dim=1)
    fine_key, super_key = pack_indices(key), pack_indices(super_indices)
    order = torch.argsort(super_key)
    rank = torch.searchsorted(super_key[order], fine_key).clamp(max=super_key.shape[0] - 1)
    row = order[rank]
    hit = super_key[row] == fine_key
    member, row = torch.nonzero(hit, as_tuple=True)[0], row[hit]

    if sample:                       # uniformly random member: shuffle, then a stable regroup
        shuffle = torch.randperm(row.shape[0], device=row.device)
        member, row = member[shuffle], row[shuffle]
    inside = torch.argsort(row, stable=True)
    member, row = member[inside], row[inside]
    counts = torch.bincount(row, minlength=super_indices.shape[0])
    starts = torch.cumsum(counts, 0) - counts
    if not bool((counts > 0).all()):
        raise RuntimeError('a super-point has no points in its cell; the encoder is no '
                           'longer a chain of k=2 stride-2 convolutions, so index // stride '
                           'does not give cell membership')
    return fine_xyz[member[starts]]


def true_visibility(xyz, point_batch, centre, super_batch, seen, index, batch_size, n_padded):
    """Fraction of each super-point's own points that have a ground-truth correspondence.

    This is the target the overlap head is trained against (Eq. 7), computed directly so it
    can be fed to the transport marginals in place of the prediction.
    """
    pid = assign_to_super_points(xyz, point_batch, centre, super_batch)
    n_super = centre.shape[0]
    size = torch.bincount(pid, minlength=n_super).clamp(min=1).float()
    vis = torch.zeros(n_super, device=xyz.device).index_add_(0, pid, seen) / size
    order, sorted_ids, pos = index
    dense = torch.zeros(batch_size, n_padded, device=xyz.device)
    dense[sorted_ids, pos] = vis[order]
    return dense


def true_pair_score(take, other_patch_of_pair, correspondence, other_patch_id, is_source):
    """Mark points with a ground-truth correspondence in the paired patch."""
    src_col, tgt_col = (0, 1) if is_source else (1, 0)
    keys = (correspondence[:, src_col].long() * (int(other_patch_id.max()) + 1)
            + other_patch_id[correspondence[:, tgt_col]].long())
    keys = torch.unique(keys)
    want = (take.long() * (int(other_patch_id.max()) + 1)
            + other_patch_of_pair[:, None].long())
    order = torch.argsort(keys)
    pos = torch.searchsorted(keys[order], want.reshape(-1)).clamp(max=keys.numel() - 1)
    hit = keys[order][pos] == want.reshape(-1)
    return hit.reshape(take.shape).float()


def voronoi_patches(patch_id, n_patches, patch_size, scores=None):
    """Group points into disjoint Voronoi patches and mask padded entries.

    Keep up to patch_size points per cell in input order (CoFiNet) or by
    descending overlap score. A straight-through gate propagates gradients
    to the selected scores.
    """
    device = patch_id.device
    if scores is None:
        order = torch.argsort(patch_id, stable=True)
    else:
        by_score = torch.argsort(scores, descending=True)
        order = by_score[torch.argsort(patch_id[by_score], stable=True)]
    sorted_id = patch_id[order]
    counts = torch.bincount(sorted_id, minlength=n_patches)
    starts = torch.cumsum(counts, 0) - counts
    rank = torch.arange(patch_id.shape[0], device=device) - starts[sorted_id]
    keep = rank < patch_size
    index = torch.zeros(n_patches, patch_size, dtype=torch.long, device=device)
    valid = torch.zeros(n_patches, patch_size, dtype=torch.bool, device=device)
    index[sorted_id[keep], rank[keep]] = order[keep]
    valid[sorted_id[keep], rank[keep]] = True
    if scores is None:
        return index, valid, torch.ones(n_patches, patch_size, device=device)
    chosen = scores[index]
    return index, valid, chosen / chosen.detach().clamp(min=1e-6)


def dense_index_maps(scatter_index, batch_size, n_padded):
    """Translate between sparse rows and their slot in a padded [B, n_padded] tensor.

    Returns (position of every row, row living at every slot).
    """
    order, sorted_ids, pos = scatter_index
    row_position = torch.empty_like(order)
    row_position[order] = pos
    slot_row = torch.zeros(batch_size, n_padded, dtype=torch.long, device=order.device)
    slot_row[sorted_ids, pos] = order
    return row_position, slot_row


# ---------------------------------------------------------------------------------------
# sparse backbone
# ---------------------------------------------------------------------------------------

class SparseEncoder(nn.Module):
    """Stem plus three stride-2 stages: raw voxels -> super-points on the 1/8 grid."""

    def __init__(self, in_channels, channels, norm_type, block_norm_type, bn_momentum,
                 stem_kernel_size, D=3):
        super().__init__()
        self.conv1 = spconv.SubMConv3d(in_channels, channels[0], stem_kernel_size, bias=False,
                                       indice_key='subm_s1_stem')
        self.norm1 = get_norm(norm_type, channels[0], bn_momentum=bn_momentum, D=D)
        self.block1 = get_block(block_norm_type, channels[0], channels[0],
                                bn_momentum=bn_momentum, D=D, indice_key='subm_s1')

        # Kernel 2 and stride 2 give the cell mapping used by super_point_positions.
        self.downs, self.norms, self.blocks = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for level, (cin, cout) in enumerate(zip(channels[:-1], channels[1:]), start=1):
            self.downs.append(spconv.SparseConv3d(cin, cout, 2, stride=2, bias=False,
                                                  indice_key=f'down_s{2 ** level}'))
            self.norms.append(get_norm(norm_type, cout, bn_momentum=bn_momentum, D=D))
            self.blocks.append(get_block(block_norm_type, cout, cout, bn_momentum=bn_momentum,
                                         D=D, indice_key=f'subm_s{2 ** level}'))

    def forward(self, x):
        skips = []
        out = self.block1(self.norm1(self.conv1(x)))
        for down, norm, block in zip(self.downs, self.norms, self.blocks):
            skips.append(out)
            out = block(norm(down(sparse_relu(out))))
        return sparse_relu(out), skips


class SparseDecoder(nn.Module):
    """Three inverse-convolution stages back to the input voxels, then the output head."""

    def __init__(self, in_channels, channels, tr_channels, out_channels, norm_type,
                 block_norm_type, bn_momentum, D=3):
        super().__init__()
        self.ups, self.norms, self.blocks = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        cin = in_channels
        for level in range(len(tr_channels), 0, -1):
            # keyed to the encoder convolution whose coordinates it has to restore
            self.ups.append(spconv.SparseInverseConv3d(cin, tr_channels[level - 1], 2, bias=False,
                                                       indice_key=f'down_s{2 ** level}'))
            self.norms.append(get_norm(norm_type, tr_channels[level - 1],
                                       bn_momentum=bn_momentum, D=D))
            self.blocks.append(get_block(block_norm_type, tr_channels[level - 1],
                                         tr_channels[level - 1], bn_momentum=bn_momentum, D=D,
                                         indice_key=f'subm_s{2 ** (level - 1)}'))
            cin = tr_channels[level - 1] + channels[level - 1]

        self.conv1_tr = spconv.SubMConv3d(cin, tr_channels[0], 1, bias=False,
                                          indice_key='subm_s1_1x1')
        self.final = spconv.SubMConv3d(tr_channels[0], out_channels, 1, bias=True,
                                       indice_key='subm_s1_final')

    def forward(self, x, skips):
        for up, norm, block, skip in zip(self.ups, self.norms, self.blocks, reversed(skips)):
            x = sparse_cat(sparse_relu(block(norm(up(x)))), skip)
        return self.final(sparse_relu(self.conv1_tr(x)))


# ---------------------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------------------

class OCFNet(nn.Module):
    """Overlap-guided coarse-to-fine correspondence prediction."""

    NORM_TYPE = 'IN'
    BLOCK_NORM_TYPE = 'IN'
    CHANNELS = [32, 64, 128, 256]
    TR_CHANNELS = [64, 64, 64]
    BOTTLENECK_STRIDE = 8

    def __init__(self, config, D=3):
        super().__init__()
        self.voxel_size = config.voxel_size
        feature_dim = config.attention_feats_dim

        self.encoder = SparseEncoder(config.in_feats_dim, self.CHANNELS, self.NORM_TYPE,
                                     self.BLOCK_NORM_TYPE, config.bn_momentum,
                                     config.conv1_kernel_size, D)
        # the decoder is fed with the attended super-point feature plus its overlap score,
        # and emits a descriptor plus a point overlap logit
        self.decoder = SparseDecoder(feature_dim + 1, self.CHANNELS, self.TR_CHANNELS,
                                     config.out_feats_dim + 1, self.NORM_TYPE,
                                     self.BLOCK_NORM_TYPE, config.bn_momentum, D)

        self.bottle = nn.Linear(self.CHANNELS[-1], feature_dim, bias=True)
        # CoFiNet projects the attention output before computing similarity.
        self.final_proj = nn.Linear(feature_dim, feature_dim, bias=True)
        # Geometric encoding uses metric coordinates and RoPE uses voxel indices.
        self.pos_encoding = (GeometricPositionalEncoding(feature_dim, k=config.get('pos_enc_k', 5))
                             if config.get('geometric_pos_enc', True) else None)
        self.attention = OverlapAttention(config.num_head, feature_dim, config.nets,
                       rope=config.get('rope', False), rope_theta=config.get('rope_theta', 100.0))
        if self.pos_encoding is None and not config.get('rope', False):
            print('Coarse attention has no positional encoding.')
        self.patch_refiner = (PatchRefiner(config.out_feats_dim, config.num_head)
                              if config.get('patch_attention', True) else None)
        self.use_overlap_head = config.get('use_overlap_head', True)
        # Use ground-truth visibility when correspondences are available.
        self.gt_overlap = config.get('gt_overlap', False)
        if self.use_overlap_head:
            self.overlap_head = OverlapScoreHead(
                feature_dim, instance_norm=config.get('overlap_head_norm', True),
                prior=config.get('overlap_prior', 0.08),
                rich=config.get('overlap_head_rich', False))
        self.bin_score = nn.Parameter(torch.tensor(1.0))
        # Learn the cosine similarity scale in log space.
        self.log_temperature = nn.Parameter(torch.tensor(float(np.log(50.0))))

        self.sinkhorn_iters = config.get('sinkhorn_iters', 20)
        self.sinkhorn_epsilon = config.get('sinkhorn_epsilon', 0.05)
        self.coarse_threshold = config.get('coarse_threshold', 0.05)
        self.patch_size = config.get('patch_size', 32)
        # Truncate disjoint patches by overlap score or point index.
        self.patch_grouping = config.get('patch_grouping', 'voronoi_scored')
        if self.patch_grouping not in ('voronoi_scored', 'voronoi'):
            raise ValueError(f'patch_grouping must be voronoi_scored or voronoi, '
                             f'got {self.patch_grouping!r}: patches must be disjoint')
        self.fine_marginals = config.get('fine_marginals', 'uniform')
        # Fine marginals can use patch-specific or global point overlap.
        self.overlap_cost_weight = float(config.get('overlap_cost_weight', 0.0))
        self.fine_overlap_source = config.get('fine_overlap_source', 'pair')
        if self.fine_overlap_source not in ('pair', 'point'):
            raise ValueError(f'fine_overlap_source must be pair or point, '
                             f'got {self.fine_overlap_source!r}')
        # Uniform marginals always include a dustbin. For overlap marginals it is optional.
        self.coarse_dustbin = config.get('coarse_dustbin', False)
        self.overlap_sharpen = float(config.get('overlap_sharpen', 1.0))
        self.overlap_threshold = float(config.get('overlap_threshold', 0.0))
        self.readout_mutual = config.get('readout_mutual', True)
        # Without the mutual check, select row maxima or the union of row and column maxima.
        self.readout_select = config.get('readout_select', 'row')
        if self.readout_select not in ('row', 'union'):
            raise ValueError(f"readout_select must be row or union, got {self.readout_select!r}")
        # scale the fine confidence by the patch pair's coarse confidence, as CoFiNet does
        self.readout_scale_by_coarse = config.get('readout_scale_by_coarse', False)
        self.readout_deduplicate = config.get('readout_deduplicate', True)
        self.readout_beat_slack = config.get('readout_beat_slack', False)
        self.fine_dustbin = config.get('fine_dustbin', False)
        self.similarity = config.get('similarity', 'inner')
        if self.similarity not in ('inner', 'scaled_cosine', 'cosine'):
            raise ValueError(f'similarity must be inner, scaled_cosine or cosine, got '
                             f'{self.similarity!r}')
        self.coarse_marginals = config.get('coarse_marginals', 'uniform')
        if not self.use_overlap_head:
            # The patch refiner can still predict pair-specific overlap.
            if self.coarse_marginals == 'overlap':
                raise ValueError('coarse overlap marginals need use_overlap_head: True')
            if self.fine_marginals == 'overlap' and not config.get('patch_attention', True):
                raise ValueError('fine overlap marginals need patch_attention: True, '
                                 'which is what predicts the pair-conditional score')
            # CoFiNet's grouping: the first patch_size members by point index, no score
            self.patch_grouping = 'voronoi'
        self.max_coarse_matches = config.get('max_coarse_matches', 128)
        self.min_coarse_matches = config.get('min_coarse_matches', 128)

    def _super_points(self, stensor, centre):
        """Return padded features, metric coordinates, voxel indices, mask and scatter index."""
        batch_ids = stensor.indices[:, 0].long()
        feats, mask, index = to_dense_batch(stensor.features, batch_ids, stensor.batch_size)
        voxels, _, _ = to_dense_batch(stensor.indices[:, 1:].float(), batch_ids, stensor.batch_size)
        coords, _, _ = to_dense_batch(centre, batch_ids, stensor.batch_size)
        return feats, coords, voxels, mask, index

    def forward(self, stensor_src, stensor_tgt, correspondences=None,
                src_xyz=None, tgt_xyz=None, overlap_correspondences=None):
        """Match a batch of source and target clouds.

        src_xyz and tgt_xyz are metric coordinates in sparse tensor input order.
        Ground-truth correspondences index the concatenated point clouds. When
        supplied, they select patch pairs for refinement during training.
        Inference refines the predicted coarse matches (Eq. 3).
        """
        ################################
        # 1. encoder: raw voxels -> super-points
        src_bottleneck, src_skips = self.encoder(stensor_src)
        tgt_bottleneck, tgt_skips = self.encoder(stensor_tgt)

        if src_xyz is None or tgt_xyz is None:
            raise ValueError(
                'src_xyz and tgt_xyz are required: the sparse tensors carry only grid '
                'indices, and grouping on lattice corners displaces every patch from the '
                'geometry it describes. Pass the real point coordinates.')
        src_centre = super_point_positions(
            stensor_src.indices, src_xyz, src_bottleneck.indices, self.BOTTLENECK_STRIDE,
            sample=self.training)
        tgt_centre = super_point_positions(
            stensor_tgt.indices, tgt_xyz, tgt_bottleneck.indices, self.BOTTLENECK_STRIDE,
            sample=self.training)

        src_feats, src_coords, src_voxels, src_mask, src_index = self._super_points(src_bottleneck, src_centre)
        tgt_feats, tgt_coords, tgt_voxels, tgt_mask, tgt_index = self._super_points(tgt_bottleneck, tgt_centre)

        ################################
        # 2. geometry aware overlap attention
        src_feats, tgt_feats = self.bottle(src_feats), self.bottle(tgt_feats)
        if self.pos_encoding is not None:
            src_feats = src_feats + self.pos_encoding(src_coords, src_mask)
            tgt_feats = tgt_feats + self.pos_encoding(tgt_coords, tgt_mask)
        # the rotary embedding of the attention reads these as voxel indices
        src_feats, tgt_feats = self.attention(src_voxels, tgt_voxels, src_feats, tgt_feats,
                                              src_mask, tgt_mask)
        src_feats, tgt_feats = self.final_proj(src_feats), self.final_proj(tgt_feats)

        if self.use_overlap_head:
            src_super_overlap = self.overlap_head(src_feats, tgt_feats, src_mask, tgt_mask)
            tgt_super_overlap = self.overlap_head(tgt_feats, src_feats, tgt_mask, src_mask)
            gt_corr = correspondences if correspondences is not None else overlap_correspondences
            if self.gt_overlap and gt_corr is not None:
                # Substitute true visibility while retaining the head in the graph.
                seen_s = torch.zeros(src_xyz.shape[0], device=src_xyz.device)
                seen_t = torch.zeros(tgt_xyz.shape[0], device=tgt_xyz.device)
                seen_s[gt_corr[:, 0]] = 1.0
                seen_t[gt_corr[:, 1]] = 1.0
                true_s = true_visibility(src_xyz, stensor_src.indices[:, 0].long(), src_centre,
                                         src_bottleneck.indices[:, 0].long(), seen_s, src_index,
                                         src_mask.shape[0], src_mask.shape[1])
                true_t = true_visibility(tgt_xyz, stensor_tgt.indices[:, 0].long(), tgt_centre,
                                         tgt_bottleneck.indices[:, 0].long(), seen_t, tgt_index,
                                         tgt_mask.shape[0], tgt_mask.shape[1])
                src_super_overlap = true_s + 0 * src_super_overlap
                tgt_super_overlap = true_t + 0 * tgt_super_overlap
        else:
            # the decoder keeps its extra input channel so its shape does not change
            src_super_overlap = src_feats.new_zeros(src_mask.shape)
            tgt_super_overlap = tgt_feats.new_zeros(tgt_mask.shape)

        ################################
        # 3. coarse matching: OT over the feature cost
        if self.similarity == 'inner':          # CoFiNet: F_X F_Y^T / sqrt(d), unnormalised
            cost, epsilon = feature_similarity(src_feats, tgt_feats), None
        elif self.similarity == 'scaled_cosine':
            cost, epsilon = feature_similarity(src_feats, tgt_feats,
                                               self.log_temperature.exp()), None
        else:                                    # 'cosine': distance over a fixed epsilon
            cost, epsilon = normalised_feature_cost(src_feats, tgt_feats), self.sinkhorn_epsilon
        if self.coarse_marginals == 'overlap':
            # Apply a power transform to the predicted overlap before transport.
            def shape(score, mask):
                s = score.pow(self.overlap_sharpen)
                if self.overlap_threshold > 0:
                    keep = (score > self.overlap_threshold).float()
                    # Threshold in the forward pass and preserve gradients through s.
                    s = s + (s * keep - s).detach()
                return s * mask
            src_marginal, tgt_marginal = shape(src_super_overlap, src_mask), shape(tgt_super_overlap, tgt_mask)
        else:
            src_marginal, tgt_marginal = src_mask.float(), tgt_mask.float()
        if self.overlap_cost_weight > 0 and self.use_overlap_head:
            cost = overlap_bias(cost, src_super_overlap * src_mask, tgt_super_overlap * tgt_mask,
                                self.overlap_cost_weight, epsilon)
        coarse_log_plan = overlap_optimal_transport(
            cost, src_marginal, tgt_marginal, self.bin_score,
            iters=self.sinkhorn_iters, epsilon=epsilon,
            dustbin=self.coarse_marginals != 'overlap' or self.coarse_dustbin)

        ################################
        # 4. decoder: super-points (+ their overlap score) -> points
        src_bottleneck = src_bottleneck.replace_feature(from_dense_batch(
            torch.cat([src_feats, src_super_overlap.unsqueeze(-1)], dim=-1), src_index))
        tgt_bottleneck = tgt_bottleneck.replace_feature(from_dense_batch(
            torch.cat([tgt_feats, tgt_super_overlap.unsqueeze(-1)], dim=-1), tgt_index))
        src_out = self.decoder(src_bottleneck, src_skips)
        tgt_out = self.decoder(tgt_bottleneck, tgt_skips)

        output = {
            'src_super_coords': src_coords, 'tgt_super_coords': tgt_coords,
            'src_super_mask': src_mask, 'tgt_super_mask': tgt_mask,
            'src_super_overlap': src_super_overlap, 'tgt_super_overlap': tgt_super_overlap,
            'coarse_log_plan': coarse_log_plan,
            # Super-point descriptors for the overlap-aware circle loss.
            'src_super_feats': src_feats, 'tgt_super_feats': tgt_feats,
            # Normalised features for descriptor loss and raw features for patch matching.
            'src_feats': F.normalize(src_out.features[:, :-1], p=2, dim=1),
            'src_feats_raw': src_out.features[:, :-1],
            'tgt_feats': F.normalize(tgt_out.features[:, :-1], p=2, dim=1),
            'tgt_feats_raw': tgt_out.features[:, :-1],
            'src_overlap': torch.sigmoid(src_out.features[:, -1]),
            'tgt_overlap': torch.sigmoid(tgt_out.features[:, -1]),
        }

        ################################
        # 5. point level: patches around the matched super-points
        output.update(self._patches(src_out, tgt_out, src_bottleneck, tgt_bottleneck,
                                    src_index, tgt_index, src_mask, tgt_mask, output,
                                    correspondences, src_xyz, tgt_xyz, src_centre, tgt_centre))
        return output

    def _patches(self, src_out, tgt_out, src_super, tgt_super, src_index, tgt_index,
                 src_mask, tgt_mask, output, correspondences,
                 src_xyz, tgt_xyz, src_centre, tgt_centre):
        """Group points into patches and solve one OT problem per coarse match, batched."""
        # patch assignment for the whole batch at once (Eq. 4), on real coordinates
        src_patch_id = assign_to_super_points(
            src_xyz, src_out.indices[:, 0].long(), src_centre, src_super.indices[:, 0].long())
        tgt_patch_id = assign_to_super_points(
            tgt_xyz, tgt_out.indices[:, 0].long(), tgt_centre, tgt_super.indices[:, 0].long())
        src_slot, src_slot_row = dense_index_maps(src_index, src_mask.shape[0], src_mask.shape[1])
        tgt_slot, tgt_slot_row = dense_index_maps(tgt_index, tgt_mask.shape[0], tgt_mask.shape[1])

        # which super-point pairs to refine
        if correspondences is not None:
            pairs = ground_truth_coarse_pairs(correspondences, src_patch_id, tgt_patch_id)
        else:
            plan = output['coarse_log_plan'][:, :-1, :-1].exp()
            found = mutual_top_matches(plan, self.coarse_threshold, src_mask, tgt_mask)
            # Apply the top-k fallback independently to each cloud pair.
            counts = torch.bincount(found[:, 0], minlength=plan.shape[0])
            short = counts < self.min_coarse_matches
            if short.any():
                topk = top_k_matches(plan, self.min_coarse_matches, src_mask, tgt_mask)
                found = torch.cat([found[~short[found[:, 0]]], topk[short[topk[:, 0]]]], dim=0)
            pairs = torch.stack([src_slot_row[found[:, 0], found[:, 1]],
                                 tgt_slot_row[found[:, 0], found[:, 2]]], dim=1)
            # Optional coarse confidence weight for the fine matches.
            pair_conf = plan[found[:, 0], found[:, 1], found[:, 2]]
        if self.training and pairs.shape[0] > self.max_coarse_matches:
            pick = torch.randperm(pairs.shape[0], device=pairs.device)[:self.max_coarse_matches]
            pairs = pairs[pick]
            if correspondences is None:
                pair_conf = pair_conf[pick]

        if correspondences is not None:
            pair_conf = pairs.new_ones(pairs.shape[0], dtype=torch.float32)
        fine = {'src_patch_id': src_patch_id, 'tgt_patch_id': tgt_patch_id,
                'src_slot': src_slot, 'tgt_slot': tgt_slot, 'coarse_matches': pairs,
                'patch_coarse_conf': pair_conf,
                'src_super_batch': src_super.indices[:, 0].long(),
                'tgt_super_batch': tgt_super.indices[:, 0].long()}
        if pairs.shape[0] == 0:
            device = src_xyz.device
            fine.update({'patch_log_plan': torch.zeros(0, 1, 1, device=device),
                         'patch_src_index': torch.zeros(0, 1, dtype=torch.long, device=device),
                         'patch_tgt_index': torch.zeros(0, 1, dtype=torch.long, device=device),
                         'patch_src_valid': torch.zeros(0, 1, dtype=torch.bool, device=device),
                         'patch_tgt_valid': torch.zeros(0, 1, dtype=torch.bool, device=device),
                         'patch_batch': torch.zeros(0, dtype=torch.long, device=device),
                         'patch_coarse_conf': torch.zeros(0, device=device)})
            return fine

        # Select members of each Voronoi cell before gathering matched patch pairs.
        scores = None if self.patch_grouping == 'voronoi' else output
        src_patch, src_valid, src_gate = voronoi_patches(
            src_patch_id, src_super.indices.shape[0], self.patch_size,
            None if scores is None else scores['src_overlap'])
        tgt_patch, tgt_valid, tgt_gate = voronoi_patches(
            tgt_patch_id, tgt_super.indices.shape[0], self.patch_size,
            None if scores is None else scores['tgt_overlap'])

        src_take, tgt_take = src_patch[pairs[:, 0]], tgt_patch[pairs[:, 1]]
        src_ok = src_valid[pairs[:, 0]].float() * src_gate[pairs[:, 0]]
        tgt_ok = tgt_valid[pairs[:, 1]].float() * tgt_gate[pairs[:, 1]]

        source = 'src_feats' if self.similarity == 'cosine' else 'src_feats_raw'
        src_patch_feats = output[source][src_take]                          # [P, K, C]
        tgt_patch_feats = output[source.replace('src', 'tgt')][tgt_take]
        # Uniform marginals assign one unit of mass to each valid point.
        src_marginal, tgt_marginal = src_ok, tgt_ok
        if self.fine_marginals == 'overlap':
            src_marginal = output['src_overlap'][src_take] * src_ok
            tgt_marginal = output['tgt_overlap'][tgt_take] * tgt_ok
        if self.patch_refiner is not None:
            # offsets of every patch point from its own super-point, in voxels
            src_voxels = src_out.indices[:, 1:].float()
            tgt_voxels = tgt_out.indices[:, 1:].float()
            # RoPE indexes voxel offsets relative to the patch origin.
            src_origin = src_super.indices[:, 1:].float() * self.BOTTLENECK_STRIDE
            tgt_origin = tgt_super.indices[:, 1:].float() * self.BOTTLENECK_STRIDE
            src_offsets = src_voxels[src_take] - src_origin[pairs[:, 0]][:, None, :]
            tgt_offsets = tgt_voxels[tgt_take] - tgt_origin[pairs[:, 1]][:, None, :]
            src_patch_feats, tgt_patch_feats, src_pair, tgt_pair = self.patch_refiner(
                src_patch_feats, tgt_patch_feats,
                src_ok.detach() > 0, tgt_ok.detach() > 0, src_offsets, tgt_offsets)
            # Pair-specific overlap replaces the global point score when selected.
            if self.fine_marginals != 'uniform' and self.fine_overlap_source == 'pair':
                src_marginal, tgt_marginal = src_pair * src_ok, tgt_pair * tgt_ok
            if self.gt_overlap and correspondences is not None:
                true_src = true_pair_score(src_take, tgt_patch_id[tgt_take[:, 0]],
                                           correspondences, tgt_patch_id, True)
                true_tgt = true_pair_score(tgt_take, src_patch_id[src_take[:, 0]],
                                           correspondences, src_patch_id, False)
                # Only replace the marginals. The overlap loss needs the predicted scores.
                if self.fine_marginals != 'uniform':
                    src_marginal, tgt_marginal = true_src * src_ok, true_tgt * tgt_ok
            fine['patch_src_score'], fine['patch_tgt_score'] = src_pair, tgt_pair

        # Use the same similarity function at both matching levels.
        if self.similarity == 'inner':
            patch_cost, patch_eps = feature_similarity(src_patch_feats, tgt_patch_feats), None
        elif self.similarity == 'scaled_cosine':
            patch_cost, patch_eps = feature_similarity(
                src_patch_feats, tgt_patch_feats, self.log_temperature.exp()), None
        else:
            patch_cost = normalised_feature_cost(src_patch_feats, tgt_patch_feats)
            patch_eps = self.sinkhorn_epsilon
        if self.overlap_cost_weight > 0 and self.use_overlap_head:
            patch_cost = overlap_bias(patch_cost, src_marginal, tgt_marginal,
                                      self.overlap_cost_weight, patch_eps)
        fine.update({
            'patch_log_plan': overlap_optimal_transport(
                patch_cost, src_marginal, tgt_marginal, self.bin_score,
                iters=self.sinkhorn_iters, epsilon=patch_eps,
                dustbin=self.fine_marginals != 'overlap' or self.fine_dustbin),
            'patch_src_index': src_take, 'patch_tgt_index': tgt_take,
            'patch_src_valid': src_ok.detach() > 0, 'patch_tgt_valid': tgt_ok.detach() > 0,
            'patch_batch': src_super.indices[pairs[:, 0], 0].long()})
        return fine

    @torch.no_grad()
    def point_correspondences(self, output, min_score=0.0, beat_slack=None,
                              mutual=None, deduplicate=None):
        """Extract point correspondences and confidence scores from patch plans (Eq. 6).

        Mask padding before selecting maxima. The mutual check requires agreement
        in both directions. The slack check rejects scores below or equal to the
        unmatched score. Deduplication keeps the highest-confidence proposal for
        each source point across all patch pairs.
        """
        beat_slack = self.readout_beat_slack if beat_slack is None else beat_slack
        mutual = self.readout_mutual if mutual is None else mutual
        deduplicate = self.readout_deduplicate if deduplicate is None else deduplicate
        plan = output['patch_log_plan']
        if plan.shape[0] == 0:
            return plan.new_zeros(0, 2, dtype=torch.long), plan.new_zeros(0)
        scores = plan[:, :-1, :-1].exp()                     # drop the slack row/column
        scores = scores.masked_fill(~output['patch_tgt_valid'][:, None, :], -1.0)
        best, col = scores.max(dim=-1)
        keep = output['patch_src_valid'] & (best > min_score)
        if beat_slack:
            keep = keep & (best > plan[:, :-1, -1].exp())
        if mutual:
            # the chosen target must choose this source back
            back = scores.argmax(dim=1)                       # best source per target
            keep = keep & (torch.gather(back, 1, col) ==
                           torch.arange(scores.shape[1], device=scores.device)[None, :])

        src = output['patch_src_index'][keep]
        tgt = torch.gather(output['patch_tgt_index'], 1, col)[keep]
        confidence = best[keep]
        # Scale each direction separately to preserve the flattened match order.
        if self.readout_scale_by_coarse:
            confidence = confidence * output['patch_coarse_conf'][:, None].expand_as(keep)[keep]

        if self.readout_select == 'union' and not mutual:
            # CoFiNet's union adds the best source for each valid target.
            back_best, back_row = scores.max(dim=1)           # best source per target point
            keep_t = output['patch_tgt_valid'] & (back_best > min_score)
            if beat_slack:
                keep_t = keep_t & (back_best > plan[:, -1, :-1].exp())
            src_t = torch.gather(output['patch_src_index'], 1, back_row)[keep_t]
            tgt_t = output['patch_tgt_index'][keep_t]
            conf_t = back_best[keep_t]
            if self.readout_scale_by_coarse:
                conf_t = conf_t * output['patch_coarse_conf'][:, None].expand_as(keep_t)[keep_t]
            src = torch.cat([src, src_t]); tgt = torch.cat([tgt, tgt_t])
            confidence = torch.cat([confidence, conf_t])

        if deduplicate and src.numel():
            # Several target patches can propose matches for the same source point.
            order = torch.argsort(confidence, descending=True)
            src, tgt, confidence = src[order], tgt[order], confidence[order]
            _, first = np.unique(src.cpu().numpy(), return_index=True)
            first = torch.from_numpy(first).to(src.device)
            src, tgt, confidence = src[first], tgt[first], confidence[first]
        return torch.stack([src, tgt], dim=1), confidence


# ---------------------------------------------------------------------------------------
# loss (section 2.4)
# ---------------------------------------------------------------------------------------

class OCFLoss(nn.Module):
    """Coarse and fine matching and overlap losses (Section 2.4).

    Optional terms supervise descriptor distances, correspondence ranking
    and the expected inlier ratio at each matching level.
    """

    def __init__(self, config):
        super().__init__()
        # Circle loss on point descriptors before transport.
        from lib.loss import MetricLoss
        self.circle = MetricLoss(config)
        self.w_descriptor = config.get('w_descriptor_loss', 1.0)
        self.w_patch_infonce = config.get('w_patch_infonce_loss', 1.0)
        self.w_coarse_infonce = config.get('w_coarse_infonce_loss', 1.0)
        self.max_points = config.get('max_points', 256)
        self.w_coarse = config.get('w_coarse_loss', 1.0)
        # overlap-aware circle loss on the super-point features; 0 disables it
        self.w_coarse_circle = config.get('w_coarse_circle_loss', 0.0)
        self.circle_positive_overlap = float(config.get('circle_positive_overlap', 0.1))
        self.circle_pos_margin = float(config.get('circle_pos_margin', 0.1))
        self.circle_neg_margin = float(config.get('circle_neg_margin', 1.4))
        self.circle_pos_optimal = float(config.get('circle_pos_optimal', 0.1))
        self.circle_neg_optimal = float(config.get('circle_neg_optimal', 1.4))
        self.circle_log_scale = float(config.get('circle_log_scale', 24.0))
        self.w_fine = config.get('w_fine_loss', 1.0)
        self.w_inlier = config.get('w_inlier_loss', 1.0)
        self.w_coarse_inlier = config.get('w_coarse_inlier_loss', 1.0)
        # Slack targets must match the transport plan at each level.
        self.coarse_dustbin = (config.get('coarse_marginals', 'uniform') != 'overlap'
                               or config.get('coarse_dustbin', False))
        self.fine_dustbin = (config.get('fine_marginals', 'uniform') != 'overlap'
                             or config.get('fine_dustbin', False))
        # Skip overlap BCE when the head is disabled.
        self.use_overlap_head = config.get('use_overlap_head', True)
        self.w_coarse_overlap = config.get('w_coarse_overlap_loss', 1.0)
        self.w_fine_overlap = config.get('w_fine_overlap_loss', 1.0)
        # Distance threshold in metres for fine correspondence supervision.
        self.matching_radius = config.get('matching_radius', 0.1)

    def descriptor_loss(self, output, batch, device):
        """Circle loss over the ground-truth correspondences, as in Predator."""
        correspondence = batch['correspondences'].long().to(device)
        if correspondence.shape[0] < 2:
            return output['src_feats'].new_zeros(())
        if correspondence.shape[0] > self.max_points:
            pick = torch.randperm(correspondence.shape[0], device=device)[:self.max_points]
            correspondence = correspondence[pick]

        # the batch is concatenated, so pair every point with its own transform
        rot, trans = batch['rot'].to(device), batch['trans'].to(device)
        lengths = torch.as_tensor([int(n) for n, _ in batch['len_batch']], device=device)
        bounds = torch.cumsum(lengths, 0)
        src_owner = torch.searchsorted(bounds, correspondence[:, 0].contiguous(), right=True)

        src_pcd = batch['pcd_src'].to(device)[correspondence[:, 0]]
        tgt_pcd = batch['pcd_tgt'].to(device)[correspondence[:, 1]]
        src_pcd = torch.einsum('pij,pj->pi', rot[src_owner], src_pcd) + trans[src_owner].squeeze(-1)

        coords_dist = torch.sqrt(square_distance(src_pcd[None], tgt_pcd[None]).squeeze(0))
        feats_dist = torch.sqrt(square_distance(output['src_feats'][correspondence[:, 0]][None],
                                                output['tgt_feats'][correspondence[:, 1]][None],
                                                normalised=True)).squeeze(0)
        return self.circle.get_circle_loss(coords_dist, feats_dist, 1.0)

    @staticmethod
    def inlier_ratio_loss(log_plan, hit, src_valid, tgt_valid, eps=1e-8):
        """Minimise the negative log probability of an inlier in each valid row.

        Normalise over valid targets excluding the dustbin. Only source points
        with at least one inlier contribute to the mean.
        """
        scores = log_plan[:, :-1, :-1].masked_fill(~tgt_valid[:, None, :], -float('inf'))
        row = torch.softmax(scores, dim=-1)
        soft_ir = (row * hit).sum(-1)
        rows = src_valid & (hit.sum(-1) > 0)
        if not bool(rows.any()):
            return log_plan.new_zeros(())
        return -(soft_ir[rows].clamp(min=eps).log()).mean()

    @staticmethod
    def patch_infonce(log_plan, hit, src_valid):
        """Row-wise cross entropy over valid matches within a patch."""
        rows = hit.any(-1) & src_valid                    # source points with a true partner
        if rows.sum() == 0:
            return log_plan.new_zeros(())
        scores = log_plan[:, :-1, :-1][rows]              # [R, K] log scores over the patch
        target = hit[rows].float()
        log_probability = scores - torch.logsumexp(scores, dim=-1, keepdim=True)
        return -(target * log_probability).sum() / target.sum().clamp(min=1)

    @staticmethod
    def _balanced_bce(prediction, target):
        """Balance positive and negative overlap labels by class frequency, as in Predator."""
        loss = F.binary_cross_entropy(prediction, target, reduction='none')
        positive = target.mean()
        weight = torch.where(target >= 0.5, 1 - positive, positive)
        return (weight * loss).sum() / weight.sum().clamp(min=1e-6)

    def overlap_circle_loss(self, src_feats, tgt_feats, ratio, src_mask, tgt_mask):
        """Overlap-aware circle loss on the super-point features (GeoTransformer, Eq. 12).

        Weight positive pairs by the square root of the overlap ratio and
        use zero-overlap pairs as negatives. Both weights are detached.
        """
        valid = src_mask[:, :, None].bool() & tgt_mask[:, None, :].bool()
        pos = (ratio > self.circle_positive_overlap) & valid
        neg = (ratio == 0) & valid
        # distance between L2-normalised features, in [0, 2]
        d = torch.cdist(F.normalize(src_feats, dim=-1), F.normalize(tgt_feats, dim=-1))

        pos_w = (F.relu(d - self.circle_pos_optimal) * ratio.clamp(min=0).sqrt()).detach()
        neg_w = F.relu(self.circle_neg_optimal - d).detach()
        big = torch.finfo(d.dtype).max
        lse_p = torch.logsumexp(torch.where(
            pos, self.circle_log_scale * (d - self.circle_pos_margin) * pos_w, -big * torch.ones_like(d)), dim=-1)
        lse_n = torch.logsumexp(torch.where(
            neg, self.circle_log_scale * (self.circle_neg_margin - d) * neg_w, -big * torch.ones_like(d)), dim=-1)
        rows = pos.any(-1) & neg.any(-1)          # a row needs both to contribute
        if not bool(rows.any()):
            return d.new_zeros(())
        return (F.softplus(lse_p + lse_n)[rows] / self.circle_log_scale).mean()

    @staticmethod
    def _matching_loss(log_plan, weights):
        """-sum(w * log G) / sum(w), the form used at both levels."""
        total = weights.sum()
        if total <= 0:
            return log_plan.new_zeros(())
        return -(weights * log_plan).sum() / total

    @staticmethod
    def coarse_targets(correspondence, patch_id, other_patch_id, slot, other_slot,
                       batch_of_patch, other_batch_of_patch, shape):
        """Compute patch overlap and visibility from point correspondences (Eq. 7).

        Following CoFiNet, normalise counts by row and column, scale each by
        patch visibility and take the smaller value for each patch pair.
        """
        device = patch_id.device
        n_patches, n_other = slot.shape[0], other_slot.shape[0]
        sizes = torch.bincount(patch_id, minlength=n_patches).clamp(min=1).float()
        other_sizes = torch.bincount(other_patch_id, minlength=n_other).clamp(min=1).float()

        counts = torch.zeros(shape, device=device)
        seen = torch.zeros(patch_id.shape[0], device=device)
        other_seen = torch.zeros(other_patch_id.shape[0], device=device)
        if correspondence.numel():
            src_patch = patch_id[correspondence[:, 0]]
            tgt_patch = other_patch_id[correspondence[:, 1]]
            counts.index_put_((batch_of_patch[src_patch], slot[src_patch], other_slot[tgt_patch]),
                              torch.ones(src_patch.shape[0], device=device), accumulate=True)
            seen[correspondence[:, 0]] = 1.0
            other_seen[correspondence[:, 1]] = 1.0

        def padded(values, batch_index, position, width):
            out = torch.zeros(shape[0], width, device=device)
            out[batch_index, position] = values
            return out

        visibility = padded(torch.zeros(n_patches, device=device).index_add_(
            0, patch_id, seen) / sizes, batch_of_patch, slot, shape[1])
        other_visibility = padded(torch.zeros(n_other, device=device).index_add_(
            0, other_patch_id, other_seen) / other_sizes, other_batch_of_patch,
            other_slot, shape[2])

        by_row = counts / counts.sum(dim=2, keepdim=True).clamp(min=1e-10) * visibility[..., None]
        by_column = counts / counts.sum(dim=1, keepdim=True).clamp(min=1e-10) * other_visibility[:, None, :]
        ratio = torch.minimum(by_row, by_column)
        return ratio, visibility, other_visibility

    def forward(self, output, batch):
        """`batch` is the dict produced by datasets.dataloader.collate_pair_fn."""
        device = output['src_feats'].device
        correspondence = batch['correspondences'].long().to(device)
        src_mask, tgt_mask = output['src_super_mask'], output['tgt_super_mask']
        B, n_super = src_mask.shape
        m_super = tgt_mask.shape[1]

        src_batch = output['src_super_batch']
        tgt_batch = output['tgt_super_batch']
        ratio, src_visibility, tgt_visibility = self.coarse_targets(
            correspondence, output['src_patch_id'], output['tgt_patch_id'],
            output['src_slot'], output['tgt_slot'], src_batch, tgt_batch, (B, n_super, m_super))

        # ---- coarse level -------------------------------------------------------------
        # Assign the invisible fraction of each patch to the dustbin when enabled.
        if self.coarse_dustbin:
            coarse_row_slack = (1 - src_visibility) * src_mask
            coarse_col_slack = (1 - tgt_visibility) * tgt_mask
            coarse_target = torch.cat([
                torch.cat([ratio, coarse_row_slack[..., None]], dim=-1),
                torch.cat([coarse_col_slack[:, None, :],
                           torch.zeros_like(coarse_row_slack[:, :1, None])], dim=-1)], dim=1)
        else:
            coarse_target = torch.zeros_like(output['coarse_log_plan'])
            coarse_target[:, :-1, :-1] = ratio
        coarse_loss = self._matching_loss(output['coarse_log_plan'], coarse_target)
        if self.w_coarse_circle > 0:
            coarse_circle_loss = self.overlap_circle_loss(
                output['src_super_feats'], output['tgt_super_feats'], ratio, src_mask, tgt_mask)
        else:
            coarse_circle_loss = output['coarse_log_plan'].new_zeros(())
        coarse_infonce_loss = self.patch_infonce(output['coarse_log_plan'], ratio > 0, src_mask)
        # A coarse match is an inlier if the two patches overlap.
        coarse_inlier_loss = self.inlier_ratio_loss(
            output['coarse_log_plan'], (ratio > 0).float(), src_mask.bool(), tgt_mask.bool())
        with torch.no_grad():
            coarse_scores = output['coarse_log_plan'][:, :-1, :-1].masked_fill(
                ~tgt_mask.bool()[:, None, :], -float('inf'))
            coarse_pick = coarse_scores.argmax(dim=-1, keepdim=True)
            coarse_rows = src_mask.bool() & ((ratio > 0).sum(-1) > 0)
            coarse_ir = ((ratio > 0).float().gather(-1, coarse_pick).squeeze(-1)[coarse_rows].mean()
                         if bool(coarse_rows.any()) else output['coarse_log_plan'].new_zeros(()))
        if self.use_overlap_head:
            coarse_overlap_loss = 0.5 * (
                self._balanced_bce(output['src_super_overlap'][src_mask], src_visibility[src_mask])
                + self._balanced_bce(output['tgt_super_overlap'][tgt_mask], tgt_visibility[tgt_mask]))
        else:
            coarse_overlap_loss = output['coarse_log_plan'].new_zeros(())

        # ---- point level overlap, Eq. (10) --------------------------------------------
        src_gt = torch.zeros_like(output['src_overlap'])
        tgt_gt = torch.zeros_like(output['tgt_overlap'])
        src_gt[correspondence[:, 0]] = 1.0
        tgt_gt[correspondence[:, 1]] = 1.0
        fine_overlap_loss = (0.5 * (F.binary_cross_entropy(output['src_overlap'], src_gt)
                                    + F.binary_cross_entropy(output['tgt_overlap'], tgt_gt))
                             if self.use_overlap_head
                             else output['coarse_log_plan'].new_zeros(()))

        # ---- point matching inside the patches, Eq. (8) and (9) -----------------------
        plan = output['patch_log_plan']
        if plan.shape[0] > 0:
            pair = output['patch_batch']
            rot, trans = batch['rot'].to(device), batch['trans'].to(device)
            src_xyz = batch['pcd_src'].to(device)[output['patch_src_index']]
            tgt_xyz = batch['pcd_tgt'].to(device)[output['patch_tgt_index']]
            src_xyz = torch.einsum('pij,pkj->pki', rot[pair], src_xyz) + trans[pair].transpose(1, 2)
            hit = (torch.cdist(src_xyz, tgt_xyz) < self.matching_radius).float()
            hit = hit * output['patch_src_valid'][..., None] * output['patch_tgt_valid'][:, None, :]
            if 'patch_src_score' in output:
                # Supervise visibility within the paired patch.
                src_here = (hit.sum(-1) > 0).float()
                tgt_here = (hit.sum(-2) > 0).float()
                pair_overlap_loss = 0.5 * (
                    self._balanced_bce(output['patch_src_score'][output['patch_src_valid']],
                                       src_here[output['patch_src_valid']])
                    + self._balanced_bce(output['patch_tgt_score'][output['patch_tgt_valid']],
                                         tgt_here[output['patch_tgt_valid']]))
            else:
                pair_overlap_loss = plan.new_zeros(())

            row_slack = (1 - hit.sum(-1)).clamp(min=0) * output['patch_src_valid']
            col_slack = (1 - hit.sum(-2)).clamp(min=0) * output['patch_tgt_valid']
            if not self.fine_dustbin:
                row_slack = torch.zeros_like(row_slack); col_slack = torch.zeros_like(col_slack)
            target = torch.cat([
                torch.cat([hit, row_slack[..., None]], dim=-1),
                torch.cat([col_slack[:, None, :], torch.zeros_like(row_slack[:, :1, None])],
                          dim=-1)], dim=1)
            fine_loss = self._matching_loss(plan, target)
            infonce_loss = self.patch_infonce(plan, hit.bool(), output['patch_src_valid'])
            inlier_loss = self.inlier_ratio_loss(plan, hit, output['patch_src_valid'],
                                                 output['patch_tgt_valid'])
            with torch.no_grad():
                # Inlier ratio of row-wise matches at the configured matching radius.
                picked = plan[:, :-1, :-1].masked_fill(
                    ~output['patch_tgt_valid'][:, None, :], -float('inf')).argmax(dim=-1, keepdim=True)
                valid = output['patch_src_valid']
                correct = hit.gather(-1, picked).squeeze(-1)[valid]
                inlier_ratio = correct.mean() if correct.numel() else plan.new_zeros(())

                # Compare with the fraction that can be matched and the expected
                # inlier ratio under uniform sampling within each patch.
                reachable = (hit.sum(-1) > 0).float()[valid].mean()
                chance = (hit.sum(-1) / output['patch_tgt_valid'].sum(-1, keepdim=True)
                          .clamp(min=1))[valid].mean()
        else:
            fine_loss = infonce_loss = pair_overlap_loss = plan.new_zeros(())
            inlier_loss = plan.new_zeros(())
            inlier_ratio = reachable = chance = plan.new_zeros(())

        descriptor_loss = self.descriptor_loss(output, batch, device)

        loss = (self.w_coarse * coarse_loss + self.w_fine * fine_loss
                + self.w_coarse_overlap * coarse_overlap_loss
                + self.w_fine_overlap * fine_overlap_loss
                + self.w_descriptor * descriptor_loss
                + self.w_patch_infonce * infonce_loss
                + self.w_coarse_infonce * coarse_infonce_loss
                + self.w_coarse_circle * coarse_circle_loss
                + self.w_coarse_inlier * coarse_inlier_loss
                + self.w_fine_overlap * pair_overlap_loss
                + self.w_inlier * inlier_loss)
        return {'loss': loss, 'coarse_loss': coarse_loss, 'fine_loss': fine_loss,
                'coarse_circle_loss': coarse_circle_loss,
                'coarse_infonce_loss': coarse_infonce_loss,
                'coarse_inlier_loss': coarse_inlier_loss, 'coarse_ir': coarse_ir,
                'coarse_overlap_loss': coarse_overlap_loss, 'fine_overlap_loss': fine_overlap_loss,
                'descriptor_loss': descriptor_loss, 'infonce_loss': infonce_loss,
                'pair_overlap_loss': pair_overlap_loss, 'inlier_loss': inlier_loss,
                'inlier_ratio': inlier_ratio, 'ir_ceiling': reachable,
                'ir_chance': chance}
