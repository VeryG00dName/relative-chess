"""Relational transformer for unbounded-board chess; no graph layers or pretrained weights.

Tokens are pieces plus one global token. Geometry enters only as attention
bias: pair relations r_ij (exact line incidence, clipped local offsets, exact
attack bits) are embedded ONCE per forward into relation templates E_ij, and
each layer/head mixes those templates with static, board-summary and per-query
weights, optionally scaled per channel by the attended piece's state
(a relational analogue of Chessformer's Geometric Attention Bias; the
templates are indexed by relations instead of absolute square pairs, so the
model stays translation and colour-mirror invariant). Policy is a
source-destination dot product: the moving piece's query against a key built
from the move's features and a light pooling of the pieces seen from its
destination. Value is WDL from the global token and mean piece token.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import threading
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gpu_schema import SCHEMA
PIECE_DIM, REL_DIM, GLOBAL_DIM, ACTION_DIM = 18, 20, 44, 36
REL_SCALE = [1.] * 8 + [8., 8., 1., 8., 8., 8., 1., 1.] + [1.] * 4


ARCHITECTURE = 'relational-gab-v1'


@dataclass
class ModelConfig:
    width: int = 256
    layers: int = 8
    heads: int = 8
    template_dim: int = 32
    # Templates are layer-normalised in groups of template_dim // template_groups
    # channels, so a warm start that widens them (32 -> 64) keeps the source's
    # channels exact (initial_weights).
    template_groups: int = 1
    # Each layer's attended piece also scales the template channels:
    # bias_ij = <mix(x_i), E_ij * (1 + key_mix(x_j))>, key_mix starting at zero.
    bias_key_mix: bool = False
    mlp_ratio: int = 2
    policy_dim: int = 128
    policy_heads: int = 4
    policy_head_dim: int = 16
    policy_value_dim: int = 32
    # Width of the policy head's destination templates; 0 is the earlier head,
    # whose pooling logits are linear in the destination relations.
    policy_destination_dim: int = 16
    # LayerNorm on each template. Without it (rebuild-v2d, rebuild-v3b) nothing
    # bounded their scale: their pooled view reached 30-100x the key's other
    # inputs and its gradient swamped the value's.
    policy_destination_norm: bool = True
    moves_left: bool = True
    # 'rms': RMSNorm instead of LayerNorm in the trunk, its relation templates and
    # the value/moves-left heads (the policy head keeps its folded LayerNorm).
    norm: str = 'layer'
    # Gated attention (Qiu et al. 2025, arXiv:2505.06708, their G1): the attention
    # output times sigmoid(x W_g), elementwise per head channel, x the block's
    # normalised input, before the output projection.
    gated_attention: bool = False
    # Two-stage policy (0: off): a cheap scorer (moving piece and global token against the
    # action's own features; no (action, piece) work) ranks every action, the full head scores
    # only its top policy_prune_k, and actions outside keep their cheap logits in one softmax.
    # The cheap scorer also gets its own cross-entropy (policy_cheap_weight) so it stays a ranker.
    policy_prune_k: int = 0
    policy_cheap_dim: int = 64
    policy_cheap_weight: float = 0.5
    # Line policy head (gpu_line_policy.LineConfig fields) instead of the dense destination
    # head: its native inputs replace the (action, piece) relations.
    policy_lines: dict | None = None


def make_norm(kind, dim):
    if kind == 'layer':
        return nn.LayerNorm(dim)
    if kind == 'rms':
        return nn.RMSNorm(dim)
    raise ValueError(f'Unknown norm {kind!r}')


# Moves-left targets/predictions are in units of this many plies.
MOVES_LEFT_SCALE = 64.


def configure(seed=42):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)


def pack_rel(tensor):
    """Losslessly compress [..., 20] relative features into [..., 5] int8 (the flag
    byte's bits 4-7 are the x-ray bits; bit 7 is the sign bit)."""
    if not isinstance(tensor, torch.Tensor):
        tensor = torch.tensor(tensor, dtype=torch.float32)
    if tensor.dtype == torch.int8 and (tensor.numel() == 0 or tensor.shape[-1] == 5):
        return tensor
    i8 = tensor.to(torch.int8)
    if not torch.equal(i8.to(tensor.dtype), tensor):
        return tensor.to(torch.float32)
    if i8.numel() == 0:
        return i8.reshape(0)
    if i8.shape[-1] != REL_DIM:
        return i8
    cdx, cdy, cdm, cdp = i8[..., 8], i8[..., 9], i8[..., 12], i8[..., 13]
    bits = (i8[..., (7, 10, 14, 15, 16, 17, 18, 19)].to(torch.int16) & 1) << torch.arange(8, dtype=torch.int16)
    flags = bits.sum(-1)
    flags = torch.where(flags > 127, flags - 256, flags).to(torch.int8)  # bit 7 as the sign bit
    compact = torch.stack([cdx, cdy, cdm, cdp, flags], dim=-1)
    if torch.equal(unpack_rel(compact, dtype=torch.int8), i8):
        return compact
    return i8


def unpack_rel(tensor, dtype=torch.float32):
    """Expand compact [..., 5] int8 relative features back to [..., 20]."""
    if not isinstance(tensor, torch.Tensor):
        tensor = torch.tensor(tensor, dtype=dtype)
    if tensor.numel() == 0 or tensor.shape[-1] == REL_DIM:
        return tensor.to(dtype)
    cdx, cdy, cdm, cdp, flags = tensor.unbind(-1)
    return torch.stack([
        cdx.sign(), cdy.sign(), cdm.sign(), cdp.sign(),
        (cdx == 0).to(torch.int8), (cdy == 0).to(torch.int8),
        ((cdm == 0) | (cdp == 0)).to(torch.int8),
        flags & 1,
        cdx, cdy,
        (flags >> 1) & 1,
        torch.maximum(cdx.abs(), cdy.abs()),
        cdm, cdp,
        (flags >> 2) & 1,
        (flags >> 3) & 1,
        (flags >> 4) & 1,
        (flags >> 5) & 1,
        (flags >> 6) & 1,
        (flags >> 7) & 1,
    ], dim=-1).to(dtype)


def pack(item):
    """Convert a replay item once; reuse compact CPU tensors across optimizer updates."""
    if isinstance(item['pieces'], torch.Tensor) and item.get('_packed'):
        return item
    out = {}
    for k, v in item.items():
        if k == '_packed':
            continue
        if k == 'schema':
            out[k] = v
        elif k in ('relations', 'destinations'):
            out[k] = pack_rel(v)
        elif isinstance(v, torch.Tensor):
            out[k] = v.to(dtype=torch.long if k == 'from_indices' else torch.float32)
        else:
            out[k] = torch.tensor(v, dtype=torch.long if k == 'from_indices' else torch.float32)
    out['_packed'] = True
    return out


def normalized_relations(tensor, dtype=torch.float32, scale=None):
    """Decode compact/raw int8 on the destination device; floats are normalized."""
    if tensor.dtype != torch.int8:
        return tensor.to(dtype)
    if tensor.shape[-1] == 5:
        if tensor.is_cuda and tensor.is_contiguous():
            from gpu_policy_input import decode_policy_relations
            return decode_policy_relations(tensor, dtype)
        valid = tensor.ne(0).any(-1, keepdim=True)
        expanded = unpack_rel(tensor) * valid
    else:
        expanded = tensor.float()
    if scale is None:
        scale = torch.tensor(REL_SCALE, device=tensor.device)
    return (expanded / scale).to(dtype)


def pick_actions(tensor, index):
    """tensor[b, a, ...] at the actions index[b, k] (two-stage policy: the full head's inputs)."""
    b, k = index.shape
    return tensor.gather(1, index.view(b, k, *([1] * (tensor.dim() - 2))).expand(-1, -1, *tensor.shape[2:]))


def collate(items, device, token_multiple=0):
    """Preserve all pieces/actions; masks handle variable sizes and terminal rows. `token_multiple`
    pads the action axis (masked moves) so 1 + pieces + actions is a multiple of it, for models whose
    trunk holds every token (aligned attention; one compiled variant instead of two)."""
    if not items:
        raise ValueError('Empty inference batch')
    if any(x['schema'] != SCHEMA for x in items):
        raise ValueError('Unsupported relative tensor schema')
    batch = len(items)
    items = [pack(x) for x in items]
    pieces = max(len(x['pieces']) for x in items)
    actions = max(1, max(len(x['actions']) for x in items))
    if token_multiple:
        actions += -(1 + pieces + actions) % token_multiple
    relation_dtype = (torch.int8 if all(x['relations'].dtype == torch.int8 for x in items) else torch.float32)
    destination_dtype = (torch.int8 if all(x['destinations'].dtype == torch.int8 for x in items) else torch.float32)
    destination_width = (5 if destination_dtype == torch.int8 and all(
        x['destinations'].numel() == 0 or x['destinations'].shape[-1] == 5 for x in items) else REL_DIM)
    result = {
        'pieces': torch.zeros(batch, pieces, PIECE_DIM),
        'relations': torch.zeros(batch, pieces, pieces, REL_DIM, dtype=relation_dtype),
        'proximity': torch.zeros(batch, pieces, pieces),
        'global': torch.zeros(batch, GLOBAL_DIM),
        'actions': torch.zeros(batch, actions, ACTION_DIM),
        'destinations': torch.zeros(batch, actions, pieces, destination_width, dtype=destination_dtype),
        'destination_approach': torch.zeros(batch, actions, pieces, 2),
        'from_indices': torch.zeros(batch, actions, dtype=torch.long),
        'piece_mask': torch.zeros(batch, pieces, dtype=torch.bool),
        'action_mask': torch.zeros(batch, actions, dtype=torch.bool),
    }
    for i, x in enumerate(items):
        n, a = len(x['pieces']), len(x['actions'])
        if not n or len(x['from_indices']) != a or len(x['destinations']) != a:
            raise ValueError('Malformed relative tensors')
        result['pieces'][i,:n] = x['pieces']
        result['relations'][i,:n,:n] = unpack_rel(x['relations'], relation_dtype)
        result['proximity'][i,:n,:n] = x['proximity']
        result['global'][i] = x['global']
        result['piece_mask'][i,:n] = True
        if a:
            result['actions'][i,:a] = x['actions']
            result['destinations'][i,:a,:n] = (x['destinations'] if destination_width == 5
                                               else unpack_rel(x['destinations'], destination_dtype))
            result['destination_approach'][i,:a,:n] = x['destination_approach']
            result['from_indices'][i,:a] = x['from_indices']
            result['action_mask'][i,:a] = True
    if any('records' in x for x in items):
        from gpu_line_policy import collate_lines
        result.update(collate_lines(items, pieces, actions))
    scale = torch.tensor(REL_SCALE)
    if relation_dtype != torch.int8:
        result['relations'] /= scale
    if destination_dtype != torch.int8:
        result['destinations'] /= scale
    return {k:v.to(device, non_blocking=True) for k,v in result.items()}


def wdl_targets(values):
    """Map scalar outcome targets in [-1, 1] to (loss, draw, win) distributions."""
    loss_p = (-values).clamp(0., 1.)
    win_p = values.clamp(0., 1.)
    draw_p = (1. - values.abs()).clamp(0., 1.)
    return torch.stack((loss_p, draw_p, win_p), dim=-1)


def masked_mean(x, mask, dim):
    """Mean of x over `dim` where mask (broadcastable, bool) is True."""
    weights = mask.to(x.dtype)
    return (x * weights).sum(dim) / weights.sum(dim).clamp_min(1)


class RelationTemplates(nn.Module):
    """E_ij = LN(GELU(W r_ij + U f_i + V f_j)), shared by every layer; with
    groups > 1 each group of t // groups channels is normalised separately."""

    def __init__(self, source_dim, target_dim, t, groups=1, norm='layer'):
        super().__init__()
        if groups != 1 and norm != 'layer':
            raise ValueError('Grouped templates are layer-normalised')
        self.relation = nn.Linear(REL_DIM, t)
        self.approach = nn.Linear(1, t, bias=False)
        nn.init.zeros_(self.approach.weight)
        self.source = nn.Linear(source_dim, t, bias=False)
        self.target = nn.Linear(target_dim, t, bias=False)
        self.norm = make_norm(norm, t)
        self.groups = groups

    def forward(self, relations, source, target, proximity):
        # relations [b, q, k, REL]; source [b, q, *]; target [b, k, *]
        e = (self.relation(relations) + self.source(source)[:, :, None] + self.target(target)[:, None]
             + self.approach(proximity[..., None]))
        if self.groups == 1:
            return self.norm(F.gelu(e))
        e = F.gelu(e).unflatten(-1, (self.groups, -1))
        return F.layer_norm(e, e.shape[-1:], eps=self.norm.eps).flatten(-2) * self.norm.weight + self.norm.bias


class GABAttention(nn.Module):
    """Self-attention whose bias mixes shared relation templates per head.

    bias[h,i,j] = <query_mix(x_i)[h] + board_mix(x_global)[h], E_ij> / sqrt(t)
    (query_mix's bias is the static per-head template weight). E includes a
    learned row/column for the global token, built once per forward, so no
    per-layer concatenation is needed. One fused projection yields q, k, v and
    both mixing weights. With key_mix the attended token's state scales each
    template channel, shared by the heads: E_ij * (1 + key_mix(x_j)), so the
    bias depends on both tokens' current states, not only the query's. It
    starts at zero, so the bias begins as without it.
    """

    def __init__(self, width, heads, t, key_mix=False, gated=False):
        super().__init__()
        self.heads, self.dim, self.t = heads, width // heads, t
        self.mix_width = heads * t
        self.gate_width = width if gated else 0
        self.projection = nn.Linear(width, 3 * width + 2 * self.mix_width + self.gate_width)
        self.output = nn.Linear(width, width)
        self.key_mix = nn.Linear(width, t) if key_mix else None
        if key_mix:
            nn.init.zeros_(self.key_mix.weight)
            nn.init.zeros_(self.key_mix.bias)

    def forward(self, x, templates, key_bias):
        # x [b, n1, w]; templates [b, n1, n1, t]; key_bias [b, 1, 1, n1]
        b, n1, width = x.shape
        h, t = self.heads, self.t
        q, k, v, qm, bm, gate = self.projection(x).split(
            (width, width, width, self.mix_width, self.mix_width, self.gate_width), -1)
        q, k, v = (z.view(b, n1, h, self.dim).transpose(1, 2) for z in (q, k, v))
        mix = (qm + bm[:, :1]).view(b, n1, h, t)
        if self.key_mix is not None:
            templates = templates * (1 + self.key_mix(x))[:, None]          # [b, i, j, t] * [b, 1, j, t]
        # [b, i, h, t] @ [b, i, t, j] -> [b, i, h, j] -> [b, h, i, j] (j contiguous)
        pair = torch.matmul(mix, templates.transpose(-1, -2)).transpose(1, 2)
        bias = pair * (t ** -0.5) + key_bias
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(b, n1, width)
        if self.gate_width:
            out = out * torch.sigmoid(gate)  # head-major channels, as the gate's
        return self.output(out)


class Block(nn.Module):
    def __init__(self, width, heads, t, mlp_ratio, key_mix=False, norm='layer', gated=False):
        super().__init__()
        self.norm = make_norm(norm, width)
        self.attention = GABAttention(width, heads, t, key_mix, gated)
        self.ff_norm = make_norm(norm, width)
        self.ff = nn.Sequential(nn.Linear(width, mlp_ratio * width), nn.GELU(),
                                nn.Linear(mlp_ratio * width, width))

    def forward(self, x, templates, key_bias):
        x = x + self.attention(self.norm(x), templates, key_bias)
        return x + self.ff(self.ff_norm(x))


class PolicyHead(nn.Module):
    """Source-destination policy over grouped relative moves.

    logit(move) = <Q(x_from, global), K(move)> / sqrt(d), with
    K(move) = MLP(action features, pooled destination view). The destination
    view pools piece values with a few small heads. With destination templates
    (destination_dim > 0) each (move, piece) pair first gets
    D_aj = LN(GELU(W d_aj + U x_from + V x_j)), like the trunk's relation
    templates: d_aj are the move's destination relations to piece j (attack
    bits after the move included) and x the trunk's piece states. The LayerNorm
    is folded into D's two uses rather than applied over every (move, piece)
    pair: torch's kernel tripled the head's GPU time at this width, and writing
    it out cost 23% of self-play throughput.
    Heads built without it (destination_norm False, rebuild-v2d and
    rebuild-v3b) let D grow until its pooled view swamped the key's other
    inputs and gradients. The pooling logits
    are a linear function of D plus a content term between the moving piece and
    that piece, and the pooled view also carries sum_j weight_hj D_aj, so what a
    move sees of a piece depends on how it relates to it, not only on the piece.
    D is pooled before any projection, so the per-(move, piece) work stays at
    width destination_dim; per-piece projections are computed once and gathered
    per move. Without templates (checkpoints from before them) the pooling
    logits are linear in d_aj and the pooled view holds piece values only.
    """

    def __init__(self, width, t, dim, heads, head_dim, value_dim, destination_dim=0, destination_norm=False):
        super().__init__()
        self.register_buffer('_relation_scale', torch.tensor(REL_SCALE), persistent=False)
        self.heads, self.head_dim, self.value_dim, self.dim = heads, head_dim, value_dim, dim
        self.destination_dim = destination_dim
        self.approach = nn.Linear(2, destination_dim or REL_DIM, bias=False)
        nn.init.zeros_(self.approach.weight)
        if destination_dim:
            self.destination = nn.Linear(REL_DIM, destination_dim)
            self.destination_from = nn.Linear(width, destination_dim, bias=False)
            self.destination_piece = nn.Linear(width, destination_dim, bias=False)
            self.destination_norm = nn.LayerNorm(destination_dim) if destination_norm else None
        self.relation_logit = nn.Linear(destination_dim or REL_DIM, heads)
        self.pool_q = nn.Linear(width, heads * head_dim, bias=False)
        self.pool_k = nn.Linear(width, heads * head_dim, bias=False)
        self.pool_v = nn.Linear(width, heads * value_dim)
        self.action = nn.Linear(ACTION_DIM, dim)
        self.key = nn.Sequential(nn.Linear(dim + heads * (value_dim + destination_dim), dim), nn.GELU(),
                                 nn.Linear(dim, dim))
        self.query = nn.Linear(2 * width, dim)

    def forward(self, pieces, global_token, piece_mask, actions, destinations, from_indices, action_mask, destination_approach, fused=False):
        b, n, width = pieces.shape
        a, h = actions.shape[1], self.heads
        gather = lambda per_piece: per_piece.gather(
            1, from_indices[..., None].expand(-1, -1, per_piece.shape[-1]))
        query = gather(self.query(torch.cat((pieces, global_token[:, None].expand(-1, n, -1)), -1)))
        content = torch.matmul(gather(self.pool_q(pieces)).view(b, a, h, -1).transpose(1, 2),
                               self.pool_k(pieces).view(b, n, h, -1).permute(0, 2, 3, 1))
        relations = normalized_relations(destinations, content.dtype, self._relation_scale)  # [b, a, n, REL]
        scale = None
        fused_logits = None
        if self.destination_dim:
            relations = F.gelu(self.destination(relations) + gather(self.destination_from(pieces))[:, :, None]
                               + self.destination_piece(pieces)[:, None] + self.approach(destination_approach))
            norm = self.destination_norm
            if norm is not None:
                # LayerNorm, folded into D's two uses (the pooling logits' linear map and
                # the pooled sum) so that LN(D) over every (move, piece) pair is never
                # written out: LN(D) = (D - mean) * scale * gain + bias.
                relations = relations - relations.mean(-1, keepdim=True, dtype=torch.float32).to(relations.dtype)
                variance = torch.linalg.vector_norm(relations, dim=-1, dtype=torch.float32).square() / self.destination_dim
                scale = torch.rsqrt(variance + norm.eps)                  # [b, a, n]
                w = self.relation_logit.weight
                if fused:
                    if torch.is_grad_enabled() or not pieces.is_cuda:
                        raise ValueError('Policy fusion is CUDA inference only')
                    from gpu_policy_ops import normalized_logits
                    projected = F.linear(relations, (w * norm.weight).to(relations.dtype))
                    bias = w @ norm.bias + self.relation_logit.bias
                    fused_logits = normalized_logits(projected, scale, bias, content, piece_mask,
                                                     self.head_dim ** -0.5)
                else:
                    relation = (F.linear(relations, (w * norm.weight).to(relations.dtype)).float() * scale[..., None]
                                + (w @ norm.bias + self.relation_logit.bias)).permute(0, 3, 1, 2)
        if scale is None:
            if not self.destination_dim:
                relations = relations + self.approach(destination_approach)
            relation = self.relation_logit(relations).permute(0, 3, 1, 2)
        if fused_logits is None:
            logits = relation + content * (self.head_dim ** -0.5)            # [b, h, a, n]
            weights = logits.float().masked_fill(~piece_mask[:, None, None, :], -1e9).softmax(-1)
        else:
            weights = fused_logits.softmax(-1)
        values = self.pool_v(pieces).view(b, n, h, self.value_dim).transpose(1, 2)
        weights = weights.to(values.dtype)
        pooled = torch.matmul(weights, values).transpose(1, 2).reshape(b, a, -1)
        if self.destination_dim:
            # [b, a, h, n] @ [b, a, n, t] -> [b, a, h, t]
            if scale is None:
                templates = torch.matmul(weights.transpose(1, 2), relations.to(values.dtype))
            else:  # the weights sum to one over pieces, so the bias passes through once
                if fused:
                    from gpu_policy_ops import scaled_weights, template_affine
                    scaled = scaled_weights(weights, scale)
                    templates = template_affine(torch.matmul(scaled, relations), norm.weight, norm.bias)
                else:
                    scaled = (weights.transpose(1, 2).float() * scale[:, :, None, :]).to(relations.dtype)
                    templates = (torch.matmul(scaled, relations).float() * norm.weight + norm.bias).to(values.dtype)
            pooled = torch.cat((pooled, templates.reshape(b, a, -1)), -1)
        key = self.key(torch.cat((self.action(actions), pooled), -1))
        out = (query * key).sum(-1).float() * (self.dim ** -0.5)
        return out.masked_fill(~action_mask, -1e9)


class RelativeTransformer(nn.Module):
    def __init__(self, config=ModelConfig()):
        super().__init__()
        # Move this constant with the model, rather than synchronously uploading
        # a tiny CPU tensor on every learner forward.
        self.register_buffer('_relation_scale', torch.tensor(REL_SCALE), persistent=False)
        if config.width % config.heads:
            raise ValueError('Width must be divisible by head count')
        if config.template_dim % config.template_groups:
            raise ValueError('Template width must be divisible by its group count')
        self.config = config
        w, t = config.width, config.template_dim
        self.templates = RelationTemplates(PIECE_DIM, PIECE_DIM, t, config.template_groups, config.norm)
        self.embedding = nn.Linear(PIECE_DIM, w)
        self.relation_summary = nn.Linear(t, w)
        # Template rows for global->piece, piece->global and global->global pairs.
        self.global_templates = nn.Parameter(torch.zeros(3, t))
        self.global_embedding = nn.Linear(GLOBAL_DIM, w)
        self.blocks = nn.ModuleList(Block(w, config.heads, t, config.mlp_ratio, config.bias_key_mix, config.norm,
                                          config.gated_attention)
                                    for _ in range(config.layers))
        self.norm = make_norm(config.norm, w)
        if config.policy_lines is not None:
            from gpu_line_policy import LineConfig, LinePolicyHead
            if config.policy_prune_k:
                raise ValueError('The line policy head has no two-stage ranker')
            self.policy = LinePolicyHead(w, ACTION_DIM, LineConfig(**config.policy_lines))
        else:
            self.policy = PolicyHead(w, t, config.policy_dim, config.policy_heads,
                                     config.policy_head_dim, config.policy_value_dim, config.policy_destination_dim,
                                     config.policy_destination_norm)
        if config.policy_prune_k:
            c = config.policy_cheap_dim
            self.cheap_query = nn.Linear(2 * w, c)
            self.cheap_key = nn.Sequential(nn.Linear(ACTION_DIM, c), nn.GELU(), nn.Linear(c, c))
        self.value = nn.Sequential(make_norm(config.norm, 2 * w), nn.Linear(2 * w, 128), nn.ReLU(), nn.Linear(128, 3))
        # Plies until the game ends (Lc0-style moves-left head), same inputs as value.
        self.moves_left = (nn.Sequential(make_norm(config.norm, 2 * w), nn.Linear(2 * w, 128), nn.ReLU(),
                                         nn.Linear(128, 1))
                           if config.moves_left else None)
        # Residual branches start small so a deep stack begins near identity.
        for block in self.blocks:
            for layer in (block.attention.output, block.ff[2]):
                nn.init.normal_(layer.weight, std=0.02 / (2 * config.layers) ** 0.5)
                nn.init.zeros_(layer.bias)

    def trunk(self, batch, policy_only=False):
        """Encoder: (global token, piece tokens, value scalar, WDL logits,
        moves left in MOVES_LEFT_SCALE units)."""
        pieces, mask = batch['pieces'], batch['piece_mask']
        b, n = mask.shape
        templates = self.templates(normalized_relations(batch['relations'], scale=self._relation_scale), pieces, pieces,
                                   batch['proximity'])
        x = self.embedding(pieces) + self.relation_summary(masked_mean(templates, mask[:, None, :, None], 2))
        x = torch.cat((self.global_embedding(batch['global']).unsqueeze(1), x), dim=1)
        # Learned template row/column for the global token: [b, n+1, n+1, t].
        g = self.global_templates.to(templates.dtype)
        top = torch.cat((g[2].expand(b, 1, 1, -1), g[0].expand(b, 1, n, -1)), 2)
        rest = torch.cat((g[1].expand(b, n, 1, -1), templates), 2)
        # LayerNorm runs in float32 under autocast; convert once, not per layer.
        templates = torch.cat((top, rest), 1).to(x.dtype)
        key_bias = F.pad((~mask).to(x.dtype) * -10000., (1, 0))[:, None, None, :]
        for block in self.blocks:
            x = block(x, templates, key_bias)
        x = self.norm(x)
        global_token, tokens = x[:, 0], x[:, 1:]
        if policy_only:
            # Separate labelled-state batches provide the actual head losses.
            # Policy-only microbatches need no value/moves-left MLP graph.
            raw = global_token.new_zeros((b,3),dtype=torch.float32)
            return global_token,tokens,raw[:,0],raw,raw[:,0]
        summary = torch.cat((global_token, masked_mean(tokens, mask[..., None], 1)), -1)
        raw = self.value(summary).float()
        probs = raw.softmax(-1)
        moves = (F.softplus(self.moves_left(summary).float().squeeze(-1)) if self.moves_left is not None
                 else torch.zeros_like(raw[:, 0]))
        return global_token, tokens, probs[:, 2] - probs[:, 0], raw, moves

    def policy_head(self, pieces, global_token, piece_mask, actions, destinations, from_indices, action_mask, destination_approach, fused=False):
        k = self.config.policy_prune_k
        self._cheap_policy_logits = None
        if not k:
            return self.policy(pieces, global_token, piece_mask, actions, destinations, from_indices, action_mask,
                               destination_approach, fused=fused)
        cheap, index = self.cheap_policy(pieces, global_token, actions, from_indices, action_mask)
        self._cheap_policy_logits = cheap
        pick = lambda t: pick_actions(t, index)
        full = self.policy(pieces, global_token, piece_mask, pick(actions), pick(destinations), pick(from_indices),
                           pick(action_mask), pick(destination_approach), fused=fused)
        return cheap.scatter(1, index, full)

    def cheap_policy(self, pieces, global_token, actions, from_indices, action_mask):
        """Two-stage policy, first stage: the ranker's logits on every action and the indices of its
        top policy_prune_k (the actions the full head scores). Needs no (move, piece) inputs."""
        b, n, _ = pieces.shape
        query = self.cheap_query(torch.cat((pieces, global_token[:, None].expand(-1, n, -1)), -1))
        query = query.gather(1, from_indices[..., None].expand(-1, -1, query.shape[-1]))
        cheap = ((query * self.cheap_key(actions)).sum(-1).float() * query.shape[-1] ** -0.5).masked_fill(~action_mask, -1e9)
        k = min(self.config.policy_prune_k, actions.shape[1])
        return cheap, cheap.detach().topk(k, -1).indices                     # [b, k]; padded actions rank last

    def forward(self, batch, value_only=False, return_wdl_logits=False, return_moves_left=False, policy_only=False):
        global_token, pieces, value, raw, moves = self.trunk(batch,policy_only=policy_only)
        if value_only:
            logits = pieces.new_empty((pieces.shape[0], 0), dtype=torch.float32)
        elif getattr(self.config, 'policy_lines', None) is not None:
            logits = self.policy(pieces, global_token, batch['piece_mask'], batch)
        else:
            logits = self.policy_head(pieces, global_token, batch['piece_mask'], batch['actions'],
                                      batch['destinations'], batch['from_indices'], batch['action_mask'], batch['destination_approach'])
        out = (logits, value, raw) if return_wdl_logits else (logits, value)
        return out + (moves,) if return_moves_left else out

    def save(self, path, ema=None, **metadata):
        """Atomic: write a temporary file, then rename over the target."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + '.tmp')
        torch.save({'format': ARCHITECTURE, 'schema': SCHEMA, 'config': asdict(self.config),
                    'model': self.state_dict(), 'moves_left_trained':getattr(self,'moves_left_trained',False),
                    **({'ema': ema} if ema is not None else {}),
                    **metadata}, temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path, device, weights='ema'):
        """`weights='ema'` loads the EMA weights when the checkpoint has them.
        `model.moves_left_trained` is False when those weights lack the
        moves-left head (it then keeps a fresh initialisation) or the head has
        had no update since it was added."""
        saved = torch.load(path, map_location=device, weights_only=True)
        if saved.get('format') != ARCHITECTURE or saved.get('schema') not in (3, 4, SCHEMA):
            raise ValueError(f'Unsupported checkpoint: {saved.get("format")} (expected {ARCHITECTURE}); '
                             'pre-rebuild checkpoints run only from tag pre-rebuild-20261021')
        # Configs saved before destination templates existed used the linear head;
        # those saved before their LayerNorm existed used unnormalised templates.
        model = cls(ModelConfig(**{'policy_destination_dim': 0, 'policy_destination_norm': False,
                                   **saved['config']})).to(device)
        state = saved['ema']['model'] if weights == 'ema' and 'ema' in saved else saved['model']
        state = migrate_input_features(state, saved['schema'])
        missing = load_compatible(model, state)
        model.moves_left_trained = (model.moves_left is not None
                                    and inherited_moves_left_training(saved,weights,missing))
        return model, saved


def widen_templates(state, fresh, source, config):
    """A source state with `source['template_dim']` template channels in a model
    with `config['template_dim']`: the source's channels keep their weights and
    LayerNorm group, new channels get the fresh model's template weights (`fresh`,
    its state dict) and zero mixing weights, summary columns and global rows, so
    the widened model computes the source's outputs exactly. The bias is scaled
    by t ** -0.5, so the source's mixing weights are scaled by sqrt(t1 / t0)."""
    t0, t1, heads, width = source['template_dim'], config['template_dim'], config['heads'], config['width']
    if t1 <= t0 or t1 // config['template_groups'] != t0 // source.get('template_groups', 1):
        raise ValueError(f'Cannot widen {t0} template channels to {t1} in groups of {config["template_groups"]}; '
                         'the source channels must keep their LayerNorm group')
    out = dict(state)
    for k in ('templates.relation.weight', 'templates.relation.bias', 'templates.approach.weight', 'templates.source.weight',
              'templates.target.weight', 'templates.norm.weight', 'templates.norm.bias'):
        out[k] = torch.cat((state[k], fresh[k][t0:].to(state[k])))
    out['global_templates'] = F.pad(state['global_templates'], (0, t1 - t0))
    out['relation_summary.weight'] = F.pad(state['relation_summary.weight'], (0, t1 - t0))
    for layer in range(config['layers']):
        for suffix in ('weight', 'bias'):
            k = f'blocks.{layer}.attention.projection.{suffix}'
            v = state[k]
            # Rows: q, k, v (3 x width), then query and board mixing weights, head-major.
            mix = v[3 * width:].unflatten(0, (2, heads, t0)) * (t1 / t0) ** .5
            out[k] = torch.cat((v[:3 * width], F.pad(mix, (0, 0) * (v.dim() - 1) + (0, t1 - t0)).flatten(0, 2)))
    return out


def initial_weights(path, device, weights='ema', overrides=None):
    """A new run's model from another run's checkpoint (warm start): its config
    with `overrides`, its EMA or online weights. Parameters the source lacks
    (a destination-template LayerNorm, a moves-left head, key mixes) keep their
    fresh initialisation; wider templates are widened exactly (widen_templates).
    Returns (model, record of the source)."""
    import hashlib
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved.get('format') != ARCHITECTURE or saved.get('schema') not in (3, 4, SCHEMA):
        raise ValueError(f'Unsupported checkpoint: {saved.get("format")}')
    # The source's own defaults for fields its config predates, then the overrides.
    source = {'policy_destination_dim': 0, 'policy_destination_norm': False, **saved['config']}
    config = {**asdict(ModelConfig()), **source, **(overrides or {})}
    model = RelativeTransformer(ModelConfig(**config)).to(device)
    state = saved['ema']['model'] if weights == 'ema' else saved['model']
    state = migrate_input_features(state, saved['schema'])
    widened = config['template_dim'] != source['template_dim']
    if widened:
        state = widen_templates(state, model.state_dict(), source, config)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not k.startswith(('policy.destination_norm.', 'moves_left.')) and '.attention.key_mix.' not in k
                         for k in missing):
        raise ValueError(f'Checkpoint/model mismatch: missing {missing}, unexpected {unexpected}')
    model.moves_left_trained = (model.moves_left is not None
                                and inherited_moves_left_training(saved,weights,missing))
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return model, dict(checkpoint=str(path), sha256=digest, weights=weights, iteration=saved.get('iteration'),
                       updates=saved.get('updates_done'), fresh_parameters=sorted(missing),
                       moves_left_trained=model.moves_left_trained,
                       input_schema_source=saved['schema'], input_schema=SCHEMA,
                       **({'zero_initialized_input_parameters': (['templates.approach.weight', 'policy.approach.weight']
                                                                  if saved['schema'] == 3 else []) +
                           ['zero input columns: relation x-ray bits, pinned/skewered piece flags']}
                          if saved['schema'] != SCHEMA else {}),
                       **({'widened_templates': [source['template_dim'], config['template_dim']]} if widened else {}))


def inherited_moves_left_training(saved, weights, missing):
    """Head readiness belongs to the weights, independently of a new run's clock."""
    if any(k.startswith('moves_left.') for k in missing):
        return False
    if saved.get('moves_left_trained',False):
        return True
    ema=saved.get('ema') or {}
    added=[v for k,v in ema.get('added',{}).items() if k.startswith('moves_left.')]
    updates=(ema.get('updates',saved.get('updates_done',0)) if weights=='ema'
             else saved.get('updates_done',0))
    return updates>max(added,default=0)


def migrate_input_features(state, source_schema):
    """Explicit input-schema weight conversions, each retaining every learned tensor
    with zero weights for the new inputs, so outputs are unchanged: schema3 ->4 adds
    zero additive geometry projections; schema4 ->5 adds zero input columns for the
    x-ray relation bits and the pinned/skewered piece flags. Old replay is never
    reinterpreted. Also lets the website inspect archived checkpoints.
    """
    if source_schema == SCHEMA:
        return state
    if source_schema == 4:
        return pad_input_widths(state)
    if source_schema != 3:
        raise ValueError(f'Unsupported input schema: {source_schema}')
    return pad_input_widths(add_geometry_projections(state))


def pad_input_widths(state, relation_inputs=('templates.relation.weight', 'policy.destination.weight'),
                     piece_inputs=('templates.source.weight', 'templates.target.weight', 'embedding.weight')):
    """Schema4 ->5: zero input columns for the four relation and two piece features
    appended at the end. A head without destination templates reads raw relations
    through relation_logit, and its approach projection has one row per relation."""
    result = dict(state)
    # Tensors already at the schema5 width are kept as they are.
    pad = lambda w, width: w if w.shape[1] == width else torch.cat([w, w.new_zeros(w.shape[0], width - w.shape[1])], 1)
    linear = 'policy.destination.weight' not in state
    for name in relation_inputs + (('policy.relation_logit.weight',) if linear else ()):
        if name in state:
            result[name] = pad(state[name], REL_DIM)
    for name in piece_inputs:
        result[name] = pad(state[name], PIECE_DIM)
    if linear and 'policy.approach.weight' in state and state['policy.approach.weight'].shape[0] != REL_DIM:
        w = state['policy.approach.weight']
        result['policy.approach.weight'] = torch.cat([w, w.new_zeros(REL_DIM - w.shape[0], w.shape[1])], 0)
    return result


def add_geometry_projections(state):
    """Schema3 ->4: zero additive geometry projections (schema4 widths: 16 relation features)."""
    result = dict(state)
    result['templates.approach.weight'] = state['templates.relation.weight'].new_zeros(
        state['templates.relation.weight'].shape[0], 1)
    destination = state.get('policy.destination.weight')
    result['policy.approach.weight'] = state['policy.action.weight'].new_zeros(
        destination.shape[0] if destination is not None else 16, 2)
    return result


def load_compatible(model, state):
    """Load weights; a checkpoint from before the moves-left head may lack
    only that head, which then keeps its fresh initialisation."""
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not k.startswith('moves_left.') for k in missing):
        raise ValueError(f'Checkpoint/model mismatch: missing {missing}, unexpected {unexpected}')
    return missing


class EMA:
    """Exponential moving average of weights, with the usual warm-up ramp
    decay_t = min(decay, (1 + t) / (10 + t)) so early updates are not frozen.
    Parameters a resumed state lacked (a newly added head) get their own ramp,
    t counted from the update at which they were added; otherwise their
    average would stay near the random initialisation for ~100 updates."""

    def __init__(self, model, decay, state=None, warmup=True):
        import copy
        self.decay = decay
        self.warmup = state.get('warmup', True) if state else warmup
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.updates = 0
        self.added = {}
        if state:
            missing = load_compatible(self.model, state['model'])
            self.updates = state['updates']
            self.added = {**state.get('added', {}), **{k: self.updates for k in missing}}

    def updates_of(self, prefix):
        """Updates received by the parameters under `prefix` (since added)."""
        return self.updates - max((v for k, v in self.added.items() if k.startswith(prefix)), default=0)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        for (name, shadow), live in zip(self.model.named_parameters(), model.parameters()):
            t = self.updates - self.added.get(name, 0)
            decay = min(self.decay, (1 + t) / (10 + t)) if self.warmup else self.decay
            shadow.lerp_(live.detach(), 1 - decay)
        for shadow, live in zip(self.model.buffers(), model.buffers()):
            shadow.copy_(live)

    def state(self):
        return {'model': self.model.state_dict(), 'updates': self.updates, 'decay': self.decay,
                'warmup': self.warmup, 'added': self.added}


class Evaluator:
    def __init__(self, model, device='cuda', amp=True, inference_mode='bucketed'):
        if inference_mode != 'bucketed':
            raise ValueError('Only the bucketed native inference layout exists')
        self.model, self.device, self.amp = model, device, amp
        self.inference_mode = inference_mode
        self.calls = self.positions = self.policy_calls = 0
        self.tensor_seconds = self.forward_seconds = 0.
        # Two self-play lanes may share one evaluator from separate threads.
        self.lock = threading.Lock()
        self._scale = None
        self.fuse_policy = False

    @torch.inference_mode()
    def __call__(self, items):
        if not items:
            return []
        # Do not pad cheap value-only leaves to another leaf's full policy size.
        result=[None]*len(items)
        for value_only in (False,True):
            indices=[i for i,x in enumerate(items) if bool(x.get('value_only',False))==value_only]
            if indices:
                predictions=self.evaluate_group([items[i] for i in indices],value_only)
                for i,prediction in zip(indices,predictions): result[i]=prediction
        return result

    @torch.inference_mode()
    def evaluate_group(self,items,value_only):
        from time import perf_counter
        self.model.eval()
        start = perf_counter()
        batch = collate([x['tensors'] for x in items],self.device)
        if self.device == 'cuda':
            torch.cuda.synchronize()
        self.tensor_seconds += perf_counter()-start
        start = perf_counter()
        with torch.autocast(self.device,dtype=torch.bfloat16,enabled=self.amp):
            logits,values = self.model(batch,value_only=value_only)
        probabilities = [[] for _ in items] if value_only else logits.softmax(dim=-1).cpu().tolist()
        values = values.cpu().tolist()
        self.forward_seconds += perf_counter()-start
        self.calls += 1
        self.positions += len(items)
        return [(p[:len(x['actions'])],v) for x,p,v in zip(items,probabilities,values)]

    def upload(self, array):
        """One host array -> device tensor. Every inference upload goes through
        here, so a subclass can stage them (GraphEvaluator's pinned arena)."""
        return torch.from_numpy(array).to(self.device, non_blocking=True)

    def device_relations(self, array):
        """Raw int8 relation features -> float32 / REL_SCALE on the device.

        IEEE division gives exactly the values the CPU used to pre-compute, at a
        quarter of the host->device bytes. Legacy float32 arrays pass through."""
        tensor = self.upload(array)
        if tensor.dtype != torch.int8:
            return tensor
        if tensor.shape[-1] == 5:
            if tensor.is_cuda:
                from gpu_policy_input import decode_policy_relations
                return decode_policy_relations(tensor, torch.bfloat16 if self.amp else torch.float32)
            # The all-zero packet denotes padding. Actual coincident squares
            # have parity/near flags set, so this sentinel is unambiguous.
            valid = (tensor != 0).any(-1, keepdim=True)
            tensor = unpack_rel(tensor) * valid
        if self._scale is None:
            self._scale = torch.tensor(REL_SCALE, device=self.device)
        return tensor.float() / self._scale

    def trunk_batch(self, arrays):
        return {'pieces': self.upload(arrays['pieces']),
                'relations': self.device_relations(arrays['relations']),
                'proximity': self.upload(arrays['proximity']),
                'global': self.upload(arrays['global']),
                'piece_mask': self.upload(arrays['piece_mask'])}

    def trunk_packed(self, arrays):
        """One bucketed trunk group -> (value, global token, piece tokens, mask, moves left,
        draw probability), on device."""
        batch = self.trunk_batch(arrays)
        with torch.autocast(self.device,dtype=torch.bfloat16,enabled=self.amp):
            global_token, pieces, value, raw, moves = self.model.trunk(batch)
        return value, global_token, pieces, batch['piece_mask'], moves, raw.softmax(-1)[:, 1]

    def policy_inputs(self, arrays):
        if 'row_meta' in arrays:
            if self.device == 'cuda':
                from gpu_policy_input import expand_policy_inputs
                return expand_policy_inputs(arrays, torch.bfloat16 if self.amp else torch.float32, self.upload)
            from policy_transport import dense_policy_arrays
            arrays = dense_policy_arrays(arrays)
        return (self.upload(arrays['actions']),
                self.device_relations(arrays['destinations']),
                self.upload(arrays['from_indices']),
                self.upload(arrays['action_mask']),
                self.upload(arrays['destination_approach']))

    def policy_packed(self, pieces, global_token, piece_mask, arrays):
        with torch.autocast(self.device,dtype=torch.bfloat16,enabled=self.amp):
            logits = self.model.policy_head(pieces, global_token, piece_mask, *self.policy_inputs(arrays),
                                           fused=self.fuse_policy)
        return logits.softmax(-1)

    def line_policy(self, tokens, global_tokens, group, masks, counts):
        """Flat move probabilities of one line group (gpu_line_policy.LinePolicyHead.flat)."""
        from gpu_line_policy import LINE_INPUTS, WAVE_PIECES, refine_shape
        arrays, extra = group['arrays'], {}
        if self.model.policy.refine is not None:
            shape = refine_shape(group['index'], counts, tokens.shape[1])
            rows = np.zeros(shape[0], np.int64)
            rows[:len(group['index'])] = group['index']
            extra = dict(rows=self.upload(rows), masks=masks, shape=(shape[0], shape[1], tokens.shape[1]))
        tokens = F.pad(tokens, (0, 0, 0, WAVE_PIECES - tokens.shape[1]))
        with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.amp):
            return self.model.policy.flat(tokens, global_tokens, *(self.upload(arrays[k]) for k in LINE_INPUTS), **extra)

    @torch.inference_mode()
    def evaluate_bucketed(self, event):
        """Trunk groups (by piece count) then policy groups (by action count).

        Piece tokens stay on the device between the two passes; a policy row
        reads its own trunk output, so regrouping changes only padding. The
        wave synchronises with the host once, not once per group."""
        from time import perf_counter
        import numpy as np
        self.model.eval()
        counts = event['counts']
        rows = len(counts)
        priors = np.zeros((rows, max(counts, default=0)), np.float32)
        if not rows:
            return priors, np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
        start = perf_counter()
        trunk_groups, policy_groups = event['trunk_groups'], event['policy_groups']
        values = torch.zeros(rows, dtype=torch.float32, device=self.device)
        moves_left = torch.zeros(rows, dtype=torch.float32, device=self.device)
        draws = torch.zeros(rows, dtype=torch.float32, device=self.device)
        wanted = {i for g in policy_groups for i in g['indices']}
        tokens = global_tokens = masks = None
        device_index = lambda g: self.upload(g['index'] if 'index' in g else np.asarray(g['indices'], np.int64))
        for group in trunk_groups:
            index = device_index(group)
            value, global_token, pieces, mask, moves, draw = self.trunk_packed(group['arrays'])
            values[index] = value.float()
            moves_left[index] = moves.float()
            draws[index] = draw.float()
            if wanted.intersection(group['indices']):
                if tokens is None:
                    width = max(g['arrays']['pieces'].shape[1] for g in trunk_groups)
                    tokens = pieces.new_zeros((rows, width, pieces.shape[-1]))
                    global_tokens = global_token.new_zeros((rows, global_token.shape[-1]))
                    masks = torch.zeros((rows, width), dtype=torch.bool, device=self.device)
                n = pieces.shape[1]
                tokens[index, :n] = pieces
                global_tokens[index] = global_token
                masks[index, :n] = mask
        outputs = []
        for group in policy_groups:
            index = device_index(group)
            if 'links' in group['arrays']:
                outputs.append((group['index'], self.line_policy(tokens, global_tokens, group, masks, counts)))
                continue
            n = group['pieces']
            outputs.append((group.get('index', group['indices']), self.policy_packed(
                tokens[index, :n], global_tokens[index], masks[index, :n], group['arrays'])))
        # One packed device->host copy and completion boundary for the wave.
        # Input arrays/event buffers remain alive until this copy completes, so
        # their nonblocking H2D copies are safe without hot-path pinning.
        packed = torch.cat([values, moves_left * MOVES_LEFT_SCALE, draws]
                           + [p.reshape(-1) for _, p in outputs]).cpu().numpy()
        result, plies, draw_result = packed[:rows], packed[rows:2 * rows], packed[2 * rows:3 * rows]
        offset = 3 * rows
        for indices, probabilities in outputs:
            count = probabilities.numel()
            probabilities = packed[offset:offset + count].reshape(probabilities.shape)
            offset += count
            if probabilities.ndim == 1:
                from gpu_line_policy import unpack_flat
                unpack_flat(priors, indices, counts, probabilities)
                continue
            # Padded actions have exactly zero probability.
            priors[np.asarray(indices), :probabilities.shape[1]] = probabilities
        with self.lock:
            self.forward_seconds += perf_counter() - start
            self.calls += len(trunk_groups)
            self.policy_calls += len(policy_groups)
            self.positions += rows
        return priors, result, plies, draw_result


def evaluate_wave(evaluator, event):
    """Answer one native work ticket: (priors, values, plies to the end, draw probabilities).
    Terminal-only work still needs an empty response to commit native backups."""
    return evaluator.evaluate_bucketed(event)


def _value_terms(model, predicted, raw_value, target):
    """WDL cross-entropy against observed or separately certified (-1,0,1) targets."""
    return -(wdl_targets(target) * raw_value.log_softmax(dim=-1)).sum(dim=-1)


def _moves_left_terms(predicted, rows, device):
    """Huber loss on plies-to-end (MOVES_LEFT_SCALE units); rows without a
    target (capped games, rows from before the head existed) are masked."""
    from gpu_targets import has_moves_left_target
    targets = [r.get('moves_left') if has_moves_left_target(r) else None for r in rows]
    mask = torch.tensor([t is not None for t in targets], device=device)
    target = torch.tensor([0. if t is None else float(t) / MOVES_LEFT_SCALE for t in targets], device=device)
    return F.smooth_l1_loss(predicted.float(), target, reduction='none') * mask, mask


def loss(model, rows, device, amp=True, value_rows=None, batch_targets=True, micro_batch_size=0, backward=False,
         value_weight=1., moves_left_weight=0., policy_only=False, return_metrics=True):
    from gpu_targets import policy_target, value_target
    if micro_batch_size:
        return grouped_loss(model,rows,device,amp,value_rows,batch_targets,micro_batch_size,backward=backward,
                            value_weight=value_weight,moves_left_weight=moves_left_weight)
    fast_policy_micro = bool(not return_metrics and policy_only and value_rows is not None and not value_rows)
    batch = collate([r['input'] for r in rows],device,getattr(model,'token_multiple',0))
    # Assemble on the CPU and transfer once instead of issuing one tiny CUDA
    # transfer per policy row. False preserves the timing/reference path.
    targets = torch.zeros(batch['action_mask'].shape,dtype=torch.float32,
                          device='cpu' if batch_targets else device)
    policy_mask, value_mask, values = [], [], []
    for i,r in enumerate(rows):
        policy = policy_target(r)
        if len(policy) != len(r['input']['actions']):
            raise ValueError('Policy target/action alignment mismatch')
        if len(policy):
            target = policy.to(dtype=torch.float32, device='cpu') if isinstance(policy, torch.Tensor) else torch.tensor(policy)
            if not torch.isfinite(target).all() or (target<0).any() or abs(target.sum().item()-1)>1e-4:
                raise ValueError('Invalid search-policy distribution')
            targets[i,:len(policy)] = target if batch_targets else target.to(device)
        policy_mask.append(bool(len(policy)))
        if not fast_policy_micro:
            value_mask.append(value_rows is None and r['value'] is not None)
            v = 0. if r['value'] is None else float(value_target(r))
            if not -1 <= v <= 1:
                raise ValueError('Invalid game outcome target')
            values.append(v)
    if batch_targets:targets=targets.to(device)
    with torch.autocast(device,dtype=torch.bfloat16,enabled=amp):
        logits,predicted,raw_value,moves = model(batch,return_wdl_logits=True,return_moves_left=True,
                                               policy_only=policy_only or bool(value_rows))
    pm = torch.tensor(policy_mask,device=device)
    policy_loss = -(targets*logits.log_softmax(dim=-1)).sum(dim=-1)
    policy_loss = (policy_loss*pm).sum()/pm.sum().clamp_min(1)
    cheap = getattr(model, '_cheap_policy_logits', None)
    if cheap is not None and logits.shape[1] and torch.is_grad_enabled():
        # Two-stage policy: the cheap ranker's own cross-entropy (reported policy loss excludes it).
        cheap_loss = (-(targets * cheap.log_softmax(dim=-1)).sum(dim=-1) * pm).sum() / pm.sum().clamp_min(1)
        cheap_term = model.config.policy_cheap_weight * cheap_loss
    else:
        cheap_term = 0.
    if fast_policy_micro:
        total = policy_loss + cheap_term
        if backward:
            total.backward()
            total = total.detach()
        return total, None
    vm = torch.tensor(value_mask,device=device)
    val_terms = _value_terms(model,predicted,raw_value,torch.tensor(values,device=device))
    value_loss = (val_terms*vm).sum()/vm.sum().clamp_min(1)
    value_count=vm.sum().item()
    moves_loss = 0.
    if value_rows is None and moves_left_weight:
        terms, mask = _moves_left_terms(moves, rows, device)
        mask = mask & vm
        moves_loss = (terms * vm).sum() / mask.sum().clamp_min(1)
    if value_rows:
        if any(r['value'] is None for r in value_rows):
            raise ValueError('Censored episodes cannot enter value supervision')
        value_targets=[float(value_target(r)) for r in value_rows]
        if any(not -1<=v<=1 for v in value_targets): raise ValueError('Invalid value target')
        states=[{k:v for k,v in r['input'].items() if k in ('schema','pieces','relations','proximity','global')}
                | {'actions':[],'destinations':[],'from_indices':[]} for r in value_rows]
        value_batch=collate(states,device)
        with torch.autocast(device,dtype=torch.bfloat16,enabled=amp):
            _,value_predicted,value_raw,moves=model(value_batch,value_only=True,return_wdl_logits=True,return_moves_left=True)
        value_loss=_value_terms(model,value_predicted,value_raw,torch.tensor(value_targets,device=device)).mean()
        if moves_left_weight:
            terms,mask=_moves_left_terms(moves,value_rows,device)
            moves_loss=terms.sum()/mask.sum().clamp_min(1)
        value_count=len(value_rows)
    # The same objective as grouped_loss: the moves-left weight is independent of the value weight.
    total = policy_loss + cheap_term + value_weight * value_loss + moves_left_weight * moves_loss
    if backward:
        total.backward()
        total = total.detach()
    return total, {'policy':policy_loss.detach().item(),
        'value':value_loss.detach().item(),'moves_left':float(torch.as_tensor(moves_loss).detach()),
        'policy_rows':pm.sum().item(),'value_rows':value_count}


def grouped_loss(model,rows,device,amp,value_rows,batch_targets,size,backward=False,value_weight=1.,moves_left_weight=0.):
    """Shape groups of an ALREADY sampled logical batch, preserving both means.

    No sampler calls, label changes or intermediate optimizer steps. When backward=True,
    each micro-batch immediately accumulates gradients and frees its activation graph
    before the caller's single clip/step; backward=False retains graphs for tests.
    """
    from gpu_targets import value_target, has_moves_left_target
    if size<1 or value_rows is None:raise ValueError('Shape grouping requires separate policy/value batches')
    policy_rows=[r for r in rows if len(r['policy'])]
    if not policy_rows:raise ValueError('Empty policy batch')
    policy_rows=sorted(policy_rows,key=lambda r:(len(r['input']['pieces']),len(r['policy'])))
    policy_total=None
    for i in range(0,len(policy_rows),size):
        part=policy_rows[i:i+size]
        subtotal,_=loss(model,part,device,amp,value_rows=[],batch_targets=batch_targets,policy_only=bool(value_rows),
                        return_metrics=False)
        term=subtotal*(len(part)/len(policy_rows))
        if backward:
            term.backward()
            term=term.detach()
        policy_total=term if policy_total is None else policy_total+term
    value_total=policy_total*0
    moves_total_gpu=policy_total*0
    ordered=sorted(value_rows,key=lambda r:len(r['input']['pieces']))
    labelled=max(1,sum(has_moves_left_target(r) for r in ordered))
    for i in range(0,len(ordered),size):
        part=ordered[i:i+size]
        if any(r['value'] is None or not -1<=r['value']<=1 for r in part):raise ValueError('Invalid completed-game value target')
        states=[{k:v for k,v in r['input'].items() if k in ('schema','pieces','relations','proximity','global')}
            | {'actions':[],'destinations':[],'from_indices':[]} for r in part]
        batch=collate(states,device)
        with torch.autocast(device,dtype=torch.bfloat16,enabled=amp):
            _,predicted,raw_value,moves=model(batch,value_only=True,return_wdl_logits=True,return_moves_left=True)
        target=torch.tensor([value_target(r) for r in part],device=device)
        v_term=_value_terms(model,predicted,raw_value,target).sum()/len(ordered)*value_weight
        if moves_left_weight:
            terms,_=_moves_left_terms(moves,part,device)
            m_term=terms.sum()/labelled
            moves_total_gpu=moves_total_gpu+m_term.detach()
            v_term=v_term+moves_left_weight*m_term
        if backward:
            v_term.backward()
            v_term=v_term.detach()
        value_total=value_total+v_term
    moves_total=moves_total_gpu.item() if (moves_left_weight and ordered) else 0.
    value_only_total=value_total.detach().item()-moves_left_weight*moves_total
    return policy_total+value_total,{'policy':policy_total.detach().item(),
        'value':(value_only_total/value_weight if value_weight else 0.),'moves_left':moves_total,
        'policy_rows':len(policy_rows),'value_rows':len(value_rows)}
