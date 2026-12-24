"""Relational transformer with legal-move tokens from the first block ("action tokens").

The global token, every piece and every legal move group of the side to move are tokens of
one self-attention stack (no graph layers; relative inputs only). Attention bias is
relational and exact: each query mixes per head over a pair template,
bias_h(q, k) = <mix_h(x_q), P_qk> / sqrt(t), with
- piece-piece pairs: gpu_model's relation templates E_ij (and its learned global rows);
- move-piece pairs, both directions: D_aj from the move's destination relations to piece j
  (direct attack and x-ray bits after the move, approach), piece j's and the mover's input
  features and whether j is the mover, plus a learned per-direction offset;
- move-move pairs: a learned template for the same moving piece or a different one;
- global-move pairs: learned templates.
Move tokens start from the move's features, the mover's input features and the mean of
their D row. Policy: one logit per final move token. Value and moves-left: the global token
and the mean piece token, which attend to the moves in every block, so a value needs the
full encoding (reads_moves).
"""
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from gpu_model import (ACTION_DIM, GLOBAL_DIM, PIECE_DIM, REL_DIM, REL_SCALE, RelationTemplates, masked_mean,
                       normalized_relations)
from gpu_schema import SCHEMA

ARCHITECTURE = 'relational-gab-actions-v1'


@dataclass
class ActionModelConfig:
    width: int = 256
    layers: int = 8
    heads: int = 8
    template_dim: int = 32
    mlp_ratio: int = 2
    moves_left: bool = True


class MoveTemplates(nn.Module):
    """D_aj = LN(GELU(W d_aj + A approach_aj + U f_j + V f_mover + own_aj u)): [b, a, n, t]."""

    def __init__(self, t):
        super().__init__()
        self.relation = nn.Linear(REL_DIM, t)
        self.approach = nn.Linear(2, t, bias=False)
        self.piece = nn.Linear(PIECE_DIM, t, bias=False)
        self.mover = nn.Linear(PIECE_DIM, t, bias=False)
        self.own = nn.Parameter(torch.zeros(t))
        self.norm = nn.LayerNorm(t)

    def forward(self, destinations, approach, pieces, movers, from_indices, scale):
        n = pieces.shape[1]
        own = (torch.arange(n, device=pieces.device) == from_indices[..., None]).to(pieces.dtype)
        d = (self.relation(normalized_relations(destinations, pieces.dtype, scale)) + self.approach(approach)
             + self.piece(pieces)[:, None] + self.mover(movers)[:, :, None] + own[..., None] * self.own)
        return self.norm(F.gelu(d))


_flex_attention = None
# The RTX 3090 has 101 KB of shared memory per block; the default tiles need more.
FLEX_KERNEL = dict(BLOCK_M=64, BLOCK_N=64, num_stages=1)


def compiled_flex_attention():
    """torch.compile'd FlexAttention (dynamic shapes: token counts vary per batch)."""
    global _flex_attention
    if _flex_attention is None:
        from torch.nn.attention.flex_attention import flex_attention
        _flex_attention = torch.compile(flex_attention, dynamic=True)
    return _flex_attention


class ActionAttention(nn.Module):
    """Self-attention over [global, pieces, moves] with the composite relational bias.

    Two implementations of the same function: `flex` (CUDA) builds each score's bias inside
    a fused FlexAttention kernel from small tables (every query against the n1 global/piece
    keys, piece queries against move keys, two numbers per move query and the movers), so
    the [tokens x tokens] bias is never materialised; otherwise the bias is materialised
    for scaled_dot_product_attention."""

    def __init__(self, width, heads, t):
        super().__init__()
        self.heads, self.dim, self.t = heads, width // heads, t
        self.projection = nn.Linear(width, 3 * width + heads * t)
        self.output = nn.Linear(width, width)
        self.flex = False

    def forward(self, x, n1, pair_pp, pair_pa, pair_ap, same_mover, move_pairs, key_bias, from_indices=None,
                valid=None):
        if self.flex and x.is_cuda:
            return self.flex_forward(x, n1, pair_pp, pair_pa, pair_ap, move_pairs, from_indices, valid)
        return self.dense_forward(x, n1, pair_pp, pair_pa, pair_ap, same_mover, move_pairs, key_bias)

    def flex_forward(self, x, n1, pair_pp, pair_pa, pair_ap, move_pairs, from_indices, valid):
        b, total, width = x.shape
        h, t, a = self.heads, self.t, total - n1
        scale = t ** -0.5
        q, k, v, mix = self.projection(x).split((width, width, width, h * t), -1)
        q, k, v = (z.view(b, total, h, self.dim).transpose(1, 2) for z in (q, k, v))
        mix = mix.view(b, total, h, t)
        rows = [torch.matmul(mix[:, :n1], pair_pp.transpose(-1, -2))]                    # [b, n1, h, n1]
        if a:
            rows.append(torch.matmul(mix[:, n1:], pair_ap.transpose(-1, -2)))              # [b, a, h, n1]
        to_pieces = (torch.cat(rows, 1).transpose(1, 2) * scale).float()                    # [b, h, T, n1]
        first = torch.tensor(n1, device=x.device)
        if a:
            to_moves = (torch.matmul(mix[:, :n1], pair_pa.transpose(-1, -2)).transpose(1, 2) * scale).float()
            different, same = (mix[:, n1:] @ move_pairs.to(mix.dtype).T).unbind(-1)        # [b, a, h]
            base = (different.transpose(1, 2) * scale).float()                              # [b, h, a]
            extra = ((same - different).transpose(1, 2) * scale).float()

            def score_mod(score, bi, hi, qi, ki):
                piece_key = ki < first
                kp, ka = torch.minimum(ki, first - 1), torch.clamp(ki - first, min=0)
                qp, qa = torch.minimum(qi, first - 1), torch.clamp(qi - first, min=0)
                movers = (from_indices[bi, qa] == from_indices[bi, ka]).to(torch.float32)
                bias = torch.where(piece_key, to_pieces[bi, hi, qi, kp],
                                   torch.where(qi < first, to_moves[bi, hi, qp, ka],
                                               base[bi, hi, qa] + movers * extra[bi, hi, qa]))
                return torch.where(valid[bi, ki], score + bias, -float('inf'))
        else:
            def score_mod(score, bi, hi, qi, ki):
                return torch.where(valid[bi, ki], score + to_pieces[bi, hi, qi, ki], -float('inf'))
        out = compiled_flex_attention()(q, k, v, score_mod=score_mod, kernel_options=FLEX_KERNEL)
        return self.output(out.transpose(1, 2).reshape(b, total, width))

    def dense_forward(self, x, n1, pair_pp, pair_pa, pair_ap, same_mover, move_pairs, key_bias):
        # x [b, T, w], T = n1 + a; pair_pp [b, n1, n1, t]; pair_pa [b, n1, a, t]; pair_ap [b, a, n1, t];
        # same_mover [b, a, a]; move_pairs [2, t] (different mover, same mover); key_bias [b, 1, 1, T].
        b, total, width = x.shape
        h, t, a = self.heads, self.t, total - n1
        q, k, v, mix = self.projection(x).split((width, width, width, h * t), -1)
        q, k, v = (z.view(b, total, h, self.dim).transpose(1, 2) for z in (q, k, v))
        mix = mix.view(b, total, h, t)
        top = torch.matmul(mix[:, :n1], pair_pp.transpose(-1, -2)).transpose(1, 2)        # [b, h, n1, n1]
        if a:
            top = torch.cat((top, torch.matmul(mix[:, :n1], pair_pa.transpose(-1, -2)).transpose(1, 2)), -1)
            moves = mix[:, n1:]                                                            # [b, a, h, t]
            to_pieces = torch.matmul(moves, pair_ap.transpose(-1, -2)).transpose(1, 2)    # [b, h, a, n1]
            different, same = (moves @ move_pairs.to(moves.dtype).T).unbind(-1)            # [b, a, h] each
            to_moves = (different.permute(0, 2, 1)[..., None]
                        + same_mover[:, None] * (same - different).permute(0, 2, 1)[..., None])  # [b, h, a, a]
            bias = torch.cat((top, torch.cat((to_pieces, to_moves), -1)), 2)
        else:
            bias = top
        bias = bias * (t ** -0.5) + key_bias
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        return self.output(out.transpose(1, 2).reshape(b, total, width))


class Block(nn.Module):
    def __init__(self, width, heads, t, mlp_ratio):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = ActionAttention(width, heads, t)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, mlp_ratio * width), nn.GELU(), nn.Linear(mlp_ratio * width, width))

    def forward(self, x, *pairs, **flex):
        x = x + self.attention(self.norm(x), *pairs, **flex)
        return x + self.ff(self.ff_norm(x))


class ActionTokenTransformer(nn.Module):
    def __init__(self, config=ActionModelConfig()):
        super().__init__()
        self.register_buffer('_relation_scale', torch.tensor(REL_SCALE), persistent=False)
        if config.width % config.heads:
            raise ValueError('Width must be divisible by head count')
        self.config = config
        w, t = config.width, config.template_dim
        self.templates = RelationTemplates(PIECE_DIM, PIECE_DIM, t)
        self.move_templates = MoveTemplates(t)
        self.embedding = nn.Linear(PIECE_DIM, w)
        self.relation_summary = nn.Linear(t, w)
        self.global_embedding = nn.Linear(GLOBAL_DIM, w)
        self.action_embedding = nn.Linear(ACTION_DIM, w)
        self.mover_embedding = nn.Linear(PIECE_DIM, w, bias=False)
        self.move_summary = nn.Linear(t, w, bias=False)
        # Learned templates: global->piece, piece->global, global->global (as gpu_model),
        # global->move, move->global, piece->move and move->piece offsets, move-move
        # (different mover, same mover).
        self.global_templates = nn.Parameter(torch.zeros(3, t))
        self.move_global = nn.Parameter(torch.zeros(4, t))
        self.move_pairs = nn.Parameter(torch.zeros(2, t))
        self.blocks = nn.ModuleList(Block(w, config.heads, t, config.mlp_ratio) for _ in range(config.layers))
        self.norm = nn.LayerNorm(w)
        self.policy = nn.Linear(w, 1)
        self.value = nn.Sequential(nn.LayerNorm(2 * w), nn.Linear(2 * w, 128), nn.ReLU(), nn.Linear(128, 3))
        self.moves_left = (nn.Sequential(nn.LayerNorm(2 * w), nn.Linear(2 * w, 128), nn.ReLU(), nn.Linear(128, 1))
                           if config.moves_left else None)
        for block in self.blocks:
            for layer in (block.attention.output, block.ff[2]):
                nn.init.normal_(layer.weight, std=0.02 / (2 * config.layers) ** 0.5)
                nn.init.zeros_(layer.bias)

    @property
    def reads_moves(self):
        """Values need each position's legal moves (full encodings)."""
        return True

    # Cost scales with every token (pieces and moves): micro-batches are formed by token count.
    sorts_by_tokens = True

    def use_flex_attention(self, enabled=True):
        """FlexAttention on CUDA (the same function; module ActionAttention)."""
        for block in self.blocks:
            block.attention.flex = enabled
        return self

    def forward(self, batch, value_only=False, return_wdl_logits=False, return_moves_left=False, policy_only=False):
        pieces, mask = batch['pieces'], batch['piece_mask']
        actions, action_mask, from_indices = batch['actions'], batch['action_mask'], batch['from_indices']
        b, n = mask.shape
        a = actions.shape[1]
        t = self.config.template_dim
        templates = self.templates(normalized_relations(batch['relations'], scale=self._relation_scale), pieces,
                                   pieces, batch['proximity'])
        x = self.embedding(pieces) + self.relation_summary(masked_mean(templates, mask[:, None, :, None], 2))
        x = torch.cat((self.global_embedding(batch['global']).unsqueeze(1), x), dim=1)
        g = self.global_templates.to(templates.dtype)
        top = torch.cat((g[2].expand(b, 1, 1, -1), g[0].expand(b, 1, n, -1)), 2)
        rest = torch.cat((g[1].expand(b, n, 1, -1), templates), 2)
        pair_pp = torch.cat((top, rest), 1).to(x.dtype)                                    # [b, n1, n1, t]
        pair_pa = pair_ap = same_mover = None
        if a:
            movers = pieces.gather(1, from_indices[..., None].expand(-1, -1, PIECE_DIM))      # [b, a, PIECE_DIM]
            d = self.move_templates(batch['destinations'], batch['destination_approach'], pieces, movers,
                                    from_indices, self._relation_scale)                     # [b, a, n, t]
            moves = (self.action_embedding(actions) + self.mover_embedding(movers)
                     + self.move_summary(masked_mean(d, mask[:, None, :, None], 2)))
            x = torch.cat((x, moves.to(x.dtype)), 1)
            mg = self.move_global.to(d.dtype)
            pair_pa = torch.cat((mg[0].expand(b, 1, a, -1), d.transpose(1, 2) + mg[2]), 1).to(x.dtype)
            pair_ap = torch.cat((mg[1].expand(b, a, 1, -1), d + mg[3]), 2).to(x.dtype)
            same_mover = (from_indices[:, :, None] == from_indices[:, None, :]).to(x.dtype)
        padding = torch.cat((F.pad(~mask, (1, 0)), ~action_mask), 1) if a else F.pad(~mask, (1, 0))
        key_bias = padding.to(x.dtype)[:, None, None, :] * -10000.
        flex = dict(from_indices=from_indices, valid=~padding)
        for block in self.blocks:
            x = block(x, n + 1, pair_pp, pair_pa, pair_ap, same_mover, self.move_pairs, key_bias, **flex)
        x = self.norm(x)
        global_token, tokens = x[:, 0], x[:, 1:n + 1]
        if value_only or not a:
            logits = x.new_empty((b, a if not value_only else 0), dtype=torch.float32)
        else:
            logits = self.policy(x[:, n + 1:]).squeeze(-1).float().masked_fill(~action_mask, -1e9)
        if policy_only:
            raw = global_token.new_zeros((b, 3), dtype=torch.float32)
            value, moves = raw[:, 0], raw[:, 0]
        else:
            summary = torch.cat((global_token, masked_mean(tokens, mask[..., None], 1)), -1)
            raw = self.value(summary).float()
            probs = raw.softmax(-1)
            value = probs[:, 2] - probs[:, 0]
            moves = (F.softplus(self.moves_left(summary).float().squeeze(-1)) if self.moves_left is not None
                     else torch.zeros_like(raw[:, 0]))
        out = (logits, value, raw) if return_wdl_logits else (logits, value)
        return out + (moves,) if return_moves_left else out

    def save(self, path, ema=None, **metadata):
        """Atomic: write a temporary file, then rename over the target."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + '.tmp')
        torch.save({'format': ARCHITECTURE, 'schema': SCHEMA, 'config': asdict(self.config),
                    'model': self.state_dict(), 'moves_left_trained': getattr(self, 'moves_left_trained', False),
                    **({'ema': ema} if ema is not None else {}), **metadata}, temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path, device, weights='ema'):
        saved = torch.load(path, map_location=device, weights_only=True)
        if saved.get('format') != ARCHITECTURE or saved.get('schema') != SCHEMA:
            raise ValueError(f'Unsupported checkpoint: {saved.get("format")} schema {saved.get("schema")}')
        model = cls(ActionModelConfig(**saved['config'])).to(device)
        model.load_state_dict(saved['ema']['model'] if weights == 'ema' and 'ema' in saved else saved['model'])
        return model, saved
