"""Relational transformer with legal-move tokens (the new architecture of the from-scratch comparison).

Same inputs, relation templates and policy head as gpu_model.RelativeTransformer (no graph
layers; translation and colour-mirror invariant), with three changes:

- RMSNorm instead of LayerNorm in the trunk, its relation templates and the value heads.
- Gated attention (Qiu et al. 2025, arXiv:2505.06708, their best variant): every attention
  output is multiplied elementwise by sigmoid(X W_g) before the output projection, X being
  the block's normalised input, so each head channel has its own query-dependent gate.
- Move tokens: after `move_layer` blocks every legal move of the side to move becomes a
  token, built like the policy head's move key from the move's features, the moving piece's
  state and what that piece sees from its destination. The global and piece tokens then
  cross-attend to these tokens and a learned null token (gated like self-attention), with a
  per-head bias <mix(x_i), D_ai>: D_ai is the move's template for piece i, built from the
  destination's relation to i after the move (exact attack bits included) and whether i is
  the moving piece. Value and moves-left therefore read the legal moves, so even a value
  needs the full encoding.

The policy head is gpu_model.PolicyHead, unchanged, on the final piece states.
"""
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from gpu_model import (ACTION_DIM, GLOBAL_DIM, PIECE_DIM, REL_DIM, REL_SCALE, PolicyHead, RelativeTransformer,
                       masked_mean, normalized_relations)
from gpu_model import ARCHITECTURE as CURRENT_ARCHITECTURE
from gpu_schema import SCHEMA

ARCHITECTURE = 'relational-gab-moves-v1'


@dataclass
class MoveModelConfig:
    width: int = 256
    layers: int = 8
    heads: int = 8
    template_dim: int = 32
    mlp_ratio: int = 2
    gated: bool = True
    # Blocks run before the move tokens join; 0 leaves them out.
    move_layer: int = 4
    # Width of the move tokens (the policy head's move keys use policy_dim = 128):
    # positions have ~13x more legal moves than pieces, so per-move work dominates.
    move_dim: int = 128
    move_template_dim: int = 16
    move_pool_heads: int = 4
    move_pool_head_dim: int = 16
    move_pool_value_dim: int = 32
    policy_dim: int = 128
    policy_heads: int = 4
    policy_head_dim: int = 16
    policy_value_dim: int = 32
    policy_destination_dim: int = 16
    moves_left: bool = True


class RelationTemplates(nn.Module):
    """E_ij = RMSNorm(GELU(W r_ij + U f_i + V f_j + a p_ij)), shared by every layer."""

    def __init__(self, t):
        super().__init__()
        self.relation = nn.Linear(REL_DIM, t)
        self.approach = nn.Linear(1, t, bias=False)
        self.source = nn.Linear(PIECE_DIM, t, bias=False)
        self.target = nn.Linear(PIECE_DIM, t, bias=False)
        self.norm = nn.RMSNorm(t)

    def forward(self, relations, pieces, proximity):
        e = (self.relation(relations) + self.source(pieces)[:, :, None] + self.target(pieces)[:, None]
             + self.approach(proximity[..., None]))
        return self.norm(F.gelu(e))


class GatedGABAttention(nn.Module):
    """gpu_model.GABAttention with an elementwise, query-dependent output gate.

    One fused projection yields q, k, v, both template-mixing weights and the gate."""

    def __init__(self, width, heads, t, gated):
        super().__init__()
        self.heads, self.dim, self.t = heads, width // heads, t
        self.mix_width = heads * t
        self.gate_width = width if gated else 0
        self.projection = nn.Linear(width, 3 * width + 2 * self.mix_width + self.gate_width)
        self.output = nn.Linear(width, width)

    def forward(self, x, templates, key_bias):
        # x [b, n1, w]; templates [b, n1, n1, t]; key_bias [b, 1, 1, n1]
        b, n1, width = x.shape
        h, t = self.heads, self.t
        q, k, v, qm, bm, gate = self.projection(x).split(
            (width, width, width, self.mix_width, self.mix_width, self.gate_width), -1)
        q, k, v = (z.view(b, n1, h, self.dim).transpose(1, 2) for z in (q, k, v))
        mix = (qm + bm[:, :1]).view(b, n1, h, t)
        pair = torch.matmul(mix, templates.transpose(-1, -2)).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=pair * (t ** -0.5) + key_bias)
        out = out.transpose(1, 2).reshape(b, n1, width)  # head-major channels, as the gate's
        if self.gate_width:
            out = out * torch.sigmoid(gate)
        return self.output(out)


class Block(nn.Module):
    def __init__(self, width, heads, t, mlp_ratio, gated):
        super().__init__()
        self.norm = nn.RMSNorm(width)
        self.attention = GatedGABAttention(width, heads, t, gated)
        self.ff_norm = nn.RMSNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, mlp_ratio * width), nn.GELU(), nn.Linear(mlp_ratio * width, width))

    def forward(self, x, templates, key_bias):
        x = x + self.attention(self.norm(x), templates, key_bias)
        return x + self.ff(self.ff_norm(x))


class MoveCrossAttention(nn.Module):
    """Legal-move tokens and the trunk tokens' cross-attention to them (module docstring)."""

    def __init__(self, c):
        super().__init__()
        w, t, hp, md = c.width, c.move_template_dim, c.move_pool_heads, c.move_dim
        self.heads, self.t, self.gated = c.heads, t, c.gated
        self.pool_heads, self.pool_head_dim = hp, c.move_pool_head_dim
        self.norm = nn.RMSNorm(w)
        # Move-to-piece templates D_aj.
        self.destination = nn.Linear(REL_DIM, t)
        self.destination_approach = nn.Linear(2, t, bias=False)
        self.destination_from = nn.Linear(w, t, bias=False)
        self.destination_piece = nn.Linear(w, t, bias=False)
        self.own = nn.Parameter(torch.zeros(t))  # added where j is the moving piece
        self.destination_norm = nn.RMSNorm(t)
        # The moved piece's view from its destination: pooling over pieces.
        self.pool_q = nn.Linear(w, hp * c.move_pool_head_dim, bias=False)
        self.pool_k = nn.Linear(w, hp * c.move_pool_head_dim, bias=False)
        self.pool_v = nn.Linear(w, hp * c.move_pool_value_dim)
        self.pool_relation = nn.Linear(t, hp)
        self.action = nn.Linear(ACTION_DIM, md)
        self.mover = nn.Linear(w, md, bias=False)
        self.token = nn.Sequential(nn.Linear(md + hp * (c.move_pool_value_dim + t), md), nn.GELU(), nn.Linear(md, md))
        self.null = nn.Parameter(torch.randn(md) * .02)
        self.null_bias = nn.Parameter(torch.zeros(c.heads))
        # Queries, per-query template mixes and gates from the trunk; keys/values from the moves.
        self.query = nn.Linear(w, w + c.heads * t + (w if c.gated else 0))
        self.move_norm = nn.RMSNorm(md)
        self.key_value = nn.Linear(md, 2 * w)
        self.output = nn.Linear(w, w)

    def forward(self, x, piece_mask, actions, destinations, from_indices, action_mask, destination_approach):
        b, n1, w = x.shape
        n, a, h, t, hp = n1 - 1, actions.shape[1], self.heads, self.t, self.pool_heads
        hx = self.norm(x)
        pieces = hx[:, 1:]
        mover = pieces.gather(1, from_indices[..., None].expand(-1, -1, w))           # [b, a, w]
        relations = normalized_relations(destinations, pieces.dtype)                   # [b, a, n, REL]
        own = (torch.arange(n, device=x.device) == from_indices[..., None]).to(pieces.dtype)
        d = (self.destination(relations) + self.destination_from(mover)[:, :, None]
             + self.destination_piece(pieces)[:, None] + self.destination_approach(destination_approach)
             + own[..., None] * self.own)
        d = self.destination_norm(F.gelu(d))                                            # [b, a, n, t]
        content = torch.matmul(self.pool_q(mover).view(b, a, hp, -1).transpose(1, 2),
                               self.pool_k(pieces).view(b, n, hp, -1).permute(0, 2, 3, 1))  # [b, hp, a, n]
        logits = content * self.pool_head_dim ** -0.5 + self.pool_relation(d).permute(0, 3, 1, 2)
        weights = logits.float().masked_fill(~piece_mask[:, None, None, :], -1e9).softmax(-1)
        values = self.pool_v(pieces).view(b, n, hp, -1).transpose(1, 2)
        pooled = torch.matmul(weights.to(values.dtype), values).transpose(1, 2).reshape(b, a, -1)
        seen = torch.matmul(weights.transpose(1, 2).to(d.dtype), d).reshape(b, a, -1)   # [b, a, hp * t]
        token = self.token(torch.cat((self.action(actions) + self.mover(mover), pooled, seen.to(pooled.dtype)), -1))
        token = torch.cat((self.null.to(token.dtype).expand(b, 1, -1), token), 1)      # [b, 1 + a, move_dim]
        q, mix, gate = self.query(hx).split((w, h * t, w if self.gated else 0), -1)
        k, v = self.key_value(self.move_norm(token)).split((w, w), -1)
        q = q.view(b, n1, h, -1).transpose(1, 2)
        k, v = (z.view(b, a + 1, h, -1).transpose(1, 2) for z in (k, v))
        # bias[b, h, i, a] = <mix_h(x_i), D_ai> / sqrt(t); the global row has no geometry.
        mix = mix.view(b, n1, h, t)[:, 1:]
        pair = torch.matmul(mix, d.permute(0, 2, 3, 1).to(mix.dtype)).transpose(1, 2) * t ** -0.5  # [b, h, n, a]
        bias = torch.cat((pair.new_zeros(b, h, 1, a), pair), 2)
        bias = torch.cat((self.null_bias.to(bias.dtype).view(1, h, 1, 1).expand(b, h, n1, 1), bias), 3)
        bias = bias.masked_fill(~F.pad(action_mask, (1, 0), value=True)[:, None, None, :], -10000.)
        out = F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype), attn_mask=bias.to(q.dtype))
        out = out.transpose(1, 2).reshape(b, n1, w)
        if self.gated:
            out = out * torch.sigmoid(gate)
        return self.output(out)


class MoveTransformer(nn.Module):
    def __init__(self, config=MoveModelConfig()):
        super().__init__()
        self.register_buffer('_relation_scale', torch.tensor(REL_SCALE), persistent=False)
        if config.width % config.heads:
            raise ValueError('Width must be divisible by head count')
        if not 0 <= config.move_layer < config.layers:
            raise ValueError('Move tokens join before one of the blocks')
        self.config = config
        w, t = config.width, config.template_dim
        self.templates = RelationTemplates(t)
        self.embedding = nn.Linear(PIECE_DIM, w)
        self.relation_summary = nn.Linear(t, w)
        self.global_templates = nn.Parameter(torch.zeros(3, t))
        self.global_embedding = nn.Linear(GLOBAL_DIM, w)
        self.blocks = nn.ModuleList(Block(w, config.heads, t, config.mlp_ratio, config.gated)
                                    for _ in range(config.layers))
        self.moves = MoveCrossAttention(config) if config.move_layer else None
        self.norm = nn.RMSNorm(w)
        self.policy = PolicyHead(w, t, config.policy_dim, config.policy_heads, config.policy_head_dim,
                                 config.policy_value_dim, config.policy_destination_dim, True)
        self.value = nn.Sequential(nn.RMSNorm(2 * w), nn.Linear(2 * w, 128), nn.ReLU(), nn.Linear(128, 3))
        self.moves_left = (nn.Sequential(nn.RMSNorm(2 * w), nn.Linear(2 * w, 128), nn.ReLU(), nn.Linear(128, 1))
                           if config.moves_left else None)
        residuals = [layer for block in self.blocks for layer in (block.attention.output, block.ff[2])]
        for layer in residuals + ([self.moves.output] if self.moves is not None else []):
            nn.init.normal_(layer.weight, std=0.02 / (2 * config.layers) ** 0.5)
            nn.init.zeros_(layer.bias)

    @property
    def reads_moves(self):
        """True when values need each position's legal moves (full encodings)."""
        return self.moves is not None

    def trunk(self, batch, policy_only=False):
        pieces, mask = batch['pieces'], batch['piece_mask']
        b, n = mask.shape
        templates = self.templates(normalized_relations(batch['relations'], scale=self._relation_scale), pieces,
                                   batch['proximity'])
        x = self.embedding(pieces) + self.relation_summary(masked_mean(templates, mask[:, None, :, None], 2))
        x = torch.cat((self.global_embedding(batch['global']).unsqueeze(1), x), dim=1)
        g = self.global_templates.to(templates.dtype)
        top = torch.cat((g[2].expand(b, 1, 1, -1), g[0].expand(b, 1, n, -1)), 2)
        rest = torch.cat((g[1].expand(b, n, 1, -1), templates), 2)
        templates = torch.cat((top, rest), 1).to(x.dtype)
        key_bias = F.pad((~mask).to(x.dtype) * -10000., (1, 0))[:, None, None, :]
        for i, block in enumerate(self.blocks):
            if self.moves is not None and i == self.config.move_layer:
                x = x + self.moves(x, mask, batch['actions'], batch['destinations'], batch['from_indices'],
                                   batch['action_mask'], batch['destination_approach'])
            x = block(x, templates, key_bias)
        x = self.norm(x)
        global_token, tokens = x[:, 0], x[:, 1:]
        if policy_only:
            raw = global_token.new_zeros((b, 3), dtype=torch.float32)
            return global_token, tokens, raw[:, 0], raw, raw[:, 0]
        summary = torch.cat((global_token, masked_mean(tokens, mask[..., None], 1)), -1)
        raw = self.value(summary).float()
        probs = raw.softmax(-1)
        moves = (F.softplus(self.moves_left(summary).float().squeeze(-1)) if self.moves_left is not None
                 else torch.zeros_like(raw[:, 0]))
        return global_token, tokens, probs[:, 2] - probs[:, 0], raw, moves

    def policy_head(self, pieces, global_token, piece_mask, actions, destinations, from_indices, action_mask,
                    destination_approach, fused=False):
        return self.policy(pieces, global_token, piece_mask, actions, destinations, from_indices, action_mask,
                           destination_approach, fused=fused)

    forward = RelativeTransformer.forward

    def save(self, path, ema=None, **metadata):
        """Atomic: write a temporary file, then rename over the target."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + '.tmp')
        torch.save({'format': ARCHITECTURE, 'schema': SCHEMA, 'config': asdict(self.config),
                    'model': self.state_dict(), **({'ema': ema} if ema is not None else {}), **metadata}, temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path, device, weights='ema'):
        saved = torch.load(path, map_location=device, weights_only=True)
        if saved.get('format') != ARCHITECTURE or saved.get('schema') not in (4, SCHEMA):
            raise ValueError(f'Unsupported checkpoint: {saved.get("format")} schema {saved.get("schema")}')
        model = cls(MoveModelConfig(**saved['config'])).to(device)
        state = saved['ema']['model'] if weights == 'ema' and 'ema' in saved else saved['model']
        if saved['schema'] != SCHEMA:
            state = pad_to_inputs(state, model.state_dict())
        model.load_state_dict(state)
        return model, saved


def pad_to_inputs(state, expected):
    """Schema4 ->5 for this architecture: zero weights for the appended relation and
    piece inputs (columns of input projections, rows of the relation-sized approach
    projections), so the converted model's outputs are unchanged."""
    result = dict(state)
    for name, w in state.items():
        shape = expected[name].shape
        if w.dim() == 2 and w.shape != shape:
            if w.shape[0] == shape[0] and (w.shape[1], shape[1]) in ((16, REL_DIM), (16, PIECE_DIM)):
                result[name] = torch.cat([w, w.new_zeros(w.shape[0], shape[1] - w.shape[1])], 1)
            elif w.shape[1] == shape[1] and (w.shape[0], shape[0]) == (16, REL_DIM):
                result[name] = torch.cat([w, w.new_zeros(shape[0] - w.shape[0], w.shape[1])], 0)
            else:
                raise ValueError(f'{name}: cannot convert {tuple(w.shape)} to {tuple(shape)}')
    return result


def load_any(path, device, weights='ema'):
    """Any architecture's checkpoint: (model, saved)."""
    fmt = torch.load(path, map_location='cpu', weights_only=True, mmap=True).get('format')
    if fmt == ARCHITECTURE:
        return MoveTransformer.load(path, device, weights)
    if fmt == CURRENT_ARCHITECTURE:
        return RelativeTransformer.load(path, device, weights)
    from gpu_model_actions import ARCHITECTURE as ACTION_ARCHITECTURE, ActionTokenTransformer
    if fmt == ACTION_ARCHITECTURE:
        return ActionTokenTransformer.load(path, device, weights)
    from gpu_model_relations import ARCHITECTURE as RELATION_ARCHITECTURE, RelationTokenTransformer
    if fmt == RELATION_ARCHITECTURE:
        return RelationTokenTransformer.load(path, device, weights)
    raise ValueError(f'Unknown checkpoint format {fmt}')


def reads_moves(model):
    return bool(getattr(model, 'reads_moves', False))
