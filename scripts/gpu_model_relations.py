"""Relation-token transformer (an experimental teacher design).

Tokens: the global token, one per piece and one per unordered piece pair (n(n-1)/2, 496 at 32 pieces). A pair
token is built from the exact encoder inputs of both directions (relations r_ij and r_ji, proximity both ways) and
both endpoints' piece features, through a small MLP, plus the endpoints' identity embeddings id_i + id_j; a piece
token is its features plus id_i. The identity embeddings index the encoder's piece order within a position: they
label which pieces a pair joins, not squares (inputs stay relative). The trunk is plain gated self-attention over
all tokens with only a padding mask: no pair bias and no move tokens, so attention never builds a [tokens x tokens]
or [moves x pieces] tensor. No graph layers.

Policy: gpu_model.PolicyHead, unchanged, on the final piece tokens. Value and moves-left: the global token, the mean
piece token and the mean pair token. The value does not read legal moves (reads_moves False)."""
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from gpu_model import (GLOBAL_DIM, PIECE_DIM, REL_DIM, REL_SCALE, PolicyHead, RelativeTransformer, masked_mean,
                       normalized_relations)
from gpu_schema import SCHEMA

ARCHITECTURE = 'relation-tokens-v1'


@dataclass
class RelationModelConfig:
    width: int = 512
    layers: int = 8
    heads: int = 8
    mlp_ratio: int = 2
    gated: bool = True
    activation: str = 'gelu'  # 'mish' (Lc0's default) or 'relu2' (squared ReLU, Primer): block and pair MLPs
    max_pieces: int = 64
    template_dim: int = 32
    policy_dim: int = 128
    policy_heads: int = 4
    policy_head_dim: int = 16
    policy_value_dim: int = 32
    policy_destination_dim: int = 16
    moves_left: bool = True
    # CUDA under bf16/fp16 autocast: run the trunk on the micro-batch's valid tokens packed into one sequence,
    # attention by FlashAttention varlen (torch.nn.attention.varlen) per position; no padded token is computed.
    # The same function as the padded path (which keeps a padding mask); other devices/dtypes use that path.
    packed: bool = False


class Attention(nn.Module):
    """Gated self-attention (as gpu_model_v2's, without the relational bias): one fused projection gives q, k, v
    and an elementwise, query-dependent sigmoid gate on the output.

    Padded: x [b, tokens, width] with key_mask [b, 1, 1, tokens]. Packed: x [total, width] with `packing`
    (cumulative sequence starts [positions + 1] int32, longest sequence)."""

    def __init__(self, width, heads, gated):
        super().__init__()
        self.heads, self.dim = heads, width // heads
        self.gate_width = width if gated else 0
        self.projection = nn.Linear(width, 3 * width + self.gate_width)
        self.output = nn.Linear(width, width)

    def forward(self, x, key_mask=None, packing=None):
        width = x.shape[-1]
        q, k, v, gate = self.projection(x).split((width, width, width, self.gate_width), -1)
        if packing is not None:
            from torch.nn.attention.varlen import varlen_attn
            starts, longest = packing
            total = x.shape[0]
            q, k, v = (z.view(total, self.heads, self.dim) for z in (q, k, v))
            out = varlen_attn(q, k, v, starts, starts, longest, longest).reshape(total, width)
        else:
            b, tokens = x.shape[:2]
            q, k, v = (z.view(b, tokens, self.heads, self.dim).transpose(1, 2) for z in (q, k, v))
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask)
            out = out.transpose(1, 2).reshape(b, tokens, width)
        if self.gate_width:
            out = out * torch.sigmoid(gate)
        return self.output(out)


class SquaredReLU(nn.Module):
    def forward(self, x):
        return F.relu(x).square()


ACTIVATIONS = dict(gelu=nn.GELU, mish=nn.Mish, relu2=SquaredReLU)


class Block(nn.Module):
    def __init__(self, width, heads, mlp_ratio, gated, activation='gelu'):
        super().__init__()
        self.norm = nn.RMSNorm(width)
        self.attention = Attention(width, heads, gated)
        self.ff_norm = nn.RMSNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, mlp_ratio * width), ACTIVATIONS[activation](),
                                nn.Linear(mlp_ratio * width, width))

    def forward(self, x, key_mask=None, packing=None):
        x = x + self.attention(self.norm(x), key_mask, packing)
        return x + self.ff(self.ff_norm(x))


class RelationTokenTransformer(nn.Module):
    def __init__(self, config=RelationModelConfig()):
        super().__init__()
        self.register_buffer('_relation_scale', torch.tensor(REL_SCALE), persistent=False)
        if config.width % config.heads:
            raise ValueError('Width must be divisible by head count')
        self.config = config
        w = config.width
        self.identity = nn.Parameter(torch.randn(config.max_pieces, w) * .1)
        self.piece = nn.Linear(PIECE_DIM, w)
        if config.activation not in ACTIVATIONS:
            raise ValueError(f'Unknown activation {config.activation}')
        self.pair = nn.Sequential(nn.Linear(2 * REL_DIM + 2 + 2 * PIECE_DIM, w), ACTIVATIONS[config.activation](),
                                  nn.Linear(w, w))
        self.global_embedding = nn.Linear(GLOBAL_DIM, w)
        self.blocks = nn.ModuleList(Block(w, config.heads, config.mlp_ratio, config.gated, config.activation)
                                    for _ in range(config.layers))
        self.norm = nn.RMSNorm(w)
        self.policy = PolicyHead(w, config.template_dim, config.policy_dim, config.policy_heads, config.policy_head_dim,
                                 config.policy_value_dim, config.policy_destination_dim, True)
        self.value = nn.Sequential(nn.RMSNorm(3 * w), nn.Linear(3 * w, 128), nn.ReLU(), nn.Linear(128, 3))
        self.moves_left = (nn.Sequential(nn.RMSNorm(3 * w), nn.Linear(3 * w, 128), nn.ReLU(), nn.Linear(128, 1))
                           if config.moves_left else None)
        for block in self.blocks:
            for layer in (block.attention.output, block.ff[2]):
                nn.init.normal_(layer.weight, std=0.02 / (2 * config.layers) ** 0.5)
                nn.init.zeros_(layer.bias)

    reads_moves = False

    def trunk(self, batch, policy_only=False):
        pieces, mask = batch['pieces'], batch['piece_mask']
        b, n = mask.shape
        if n > self.config.max_pieces:
            raise ValueError(f'{n} pieces exceed max_pieces {self.config.max_pieces}')
        relations = normalized_relations(batch['relations'], scale=self._relation_scale)       # [b, n, n, REL]
        proximity = batch['proximity'].to(relations.dtype)
        i, j = torch.triu_indices(n, n, 1, device=pieces.device)                                # unordered pairs
        pair_inputs = torch.cat((relations[:, i, j], relations[:, j, i], proximity[:, i, j, None],
                                 proximity[:, j, i, None], pieces[:, i], pieces[:, j]), -1)        # [b, m, ...]
        ids = self.identity[:n]
        x = torch.cat((self.global_embedding(batch['global']).unsqueeze(1), self.piece(pieces) + ids,
                       self.pair(pair_inputs) + ids[i] + ids[j]), 1)
        valid = torch.cat((mask.new_ones(b, 1), mask, mask[:, i] & mask[:, j]), 1)
        if self.config.packed and x.is_cuda and torch.is_autocast_enabled('cuda'):
            # Valid tokens in row-major order: each position's tokens are contiguous (global, pieces, pairs).
            tokens = valid.shape[1]
            index = valid.flatten().nonzero().squeeze(1)
            starts = F.pad(valid.sum(1, dtype=torch.int32).cumsum(0, dtype=torch.int32), (1, 0))
            packed = x.reshape(b * tokens, -1).index_select(0, index)  # residual dtype as the padded path
            for block in self.blocks:
                packed = block(packed, packing=(starts, tokens))  # the longest position has n pieces: all tokens
            x = x.new_zeros(b * tokens, packed.shape[-1], dtype=packed.dtype).index_copy(0, index, packed)
            x = x.view(b, tokens, -1)
        else:
            key_mask = valid[:, None, None, :]
            for block in self.blocks:
                x = block(x, key_mask)
        x = self.norm(x)
        global_token, tokens, pairs = x[:, 0], x[:, 1:n + 1], x[:, n + 1:]
        if policy_only:
            raw = global_token.new_zeros((b, 3), dtype=torch.float32)
            return global_token, tokens, raw[:, 0], raw, raw[:, 0]
        pair_mask = valid[:, n + 1:]
        summary = torch.cat((global_token, masked_mean(tokens, mask[..., None], 1),
                             masked_mean(pairs, pair_mask[..., None], 1)), -1)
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
        if saved.get('format') != ARCHITECTURE or saved.get('schema') != SCHEMA:
            raise ValueError(f'Unsupported checkpoint: {saved.get("format")} schema {saved.get("schema")}')
        model = cls(RelationModelConfig(**saved['config'])).to(device)
        model.load_state_dict(saved['ema']['model'] if weights == 'ema' and 'ema' in saved else saved['model'])
        return model, saved
