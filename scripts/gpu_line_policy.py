"""Policy head that reads each move's surroundings along its destination's four lines.

No (move, piece) tensor: a move looks up at most 21 pieces (four per line, the captured
piece, four attack contacts) plus the native geometry features of src/line_policy.rs.
"""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

STEP_DIM, EXTRA_DIM, SLOT_DIM = 8, 32, 56
GEOMETRY_DIM = STEP_DIM + EXTRA_DIM + SLOT_DIM
CONTACTS = 4
# Flat inference inputs (bindings packing::line_group): pieces kept per wave row, and the
# columns of `links`: from, four lines, capture, contacts, row.
WAVE_PIECES = 64
LINE_INPUTS = ('line_pieces', 'lift', 'records', 'links', 'features')


@dataclass
class LineConfig:
    role: int = 32
    record: int = 48
    mover: int = 64
    hidden: int = 256
    dim: int = 128
    # Re-score this many leading moves after they attend to each other and to the pieces (0: off).
    refine: int = 0
    refine_dim: int = 128
    refine_heads: int = 4


def lookup(table, ids):
    """table [b, m, c], ids [b, q, k] -> [b, q, k * c]."""
    b, m, c = table.shape
    rows = ids.long().flatten(1) + torch.arange(0, b * m, m, device=ids.device)[:, None]
    return table.reshape(b * m, c).index_select(0, rows.flatten()).reshape(*ids.shape[:2], -1)


# Replay inputs of the padded training forward: name -> trailing shape.
LINE_ROWS = dict(records=(4,), lift=(4,), lines=(4,), capture=(), contacts=(CONTACTS,), geometry=(GEOMETRY_DIM,))


def collate_lines(items, pieces, actions):
    """Padded line inputs of replay rows (native encode_rows with lines=True); rows without moves stay empty."""
    records = max((len(x['records']) for x in items if 'records' in x), default=1)
    size = dict(records=records, lift=pieces)
    out = {k: torch.zeros(len(items), size.get(k, actions), *shape, dtype=torch.float32 if k == 'geometry' else torch.long)
           for k, shape in LINE_ROWS.items()}
    for i, x in enumerate(items):
        if 'records' in x:
            for k in LINE_ROWS:
                out[k][i, :len(x[k])] = x[k]
        elif len(x['actions']):
            raise ValueError('A row with moves lacks line policy inputs')
    return out


def refine_shape(indices, counts, pieces, bucket=lambda n: 1 << (max(1, n) - 1).bit_length()):
    """Power-of-two (policy rows, moves, pieces) that hold one line group."""
    return bucket(max(16, len(indices))), bucket(max(256, int(np.asarray(counts)[indices].max()))), bucket(max(32, pieces))


def unpack_flat(priors, indices, counts, flat):
    """Write one line group's flat probabilities into the wave's [rows, moves] host priors."""
    lengths = np.asarray(counts)[indices]
    part = np.zeros((len(indices), priors.shape[1]), np.float32)
    part[np.arange(priors.shape[1]) < lengths[:, None]] = flat[:lengths.sum()]
    priors[indices] = part


class Refine(nn.Module):
    """One block over the leading moves: self-attention, attention to pieces, MLP."""

    def __init__(self, width, source, c):
        super().__init__()
        d = c.refine_dim
        self.heads = c.refine_heads
        self.enter = nn.Linear(source, d)
        self.rank = nn.Linear(1, d, bias=False)
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(d) for _ in range(3))
        self.self_qkv = nn.Linear(d, 3 * d, bias=False)
        self.query = nn.Linear(d, d, bias=False)
        self.pieces = nn.Linear(width, 2 * d, bias=False)
        self.out1, self.out2 = nn.Linear(d, d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.score = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        nn.init.zeros_(self.score[1].weight)
        nn.init.zeros_(self.score[1].bias)

    def attend(self, q, k, v, mask):
        split = lambda x: x.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        bias = (~mask)[:, None, None].to(q.dtype) * -10000.
        out = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=bias)
        return out.transpose(1, 2).flatten(2)

    def forward(self, moves, logits, mask, pieces, piece_mask):
        # A gap to the best move beyond 10 nats carries no further information.
        gap = (logits - logits.amax(-1, keepdim=True)).clamp_min(-10.) / 10.
        x = self.enter(moves) + self.rank(gap[..., None].to(moves.dtype))
        q, k, v = self.self_qkv(self.norm1(x)).chunk(3, -1)
        x = x + self.out1(self.attend(q, k, v, mask))
        k, v = self.pieces(pieces).chunk(2, -1)
        x = x + self.out2(self.attend(self.query(self.norm2(x)), k, v, piece_mask))
        x = x + self.ff(self.norm3(x))
        return self.score(x).squeeze(-1).float()


class LinePolicyHead(nn.Module):
    def __init__(self, width, action_dim, config=LineConfig()):
        super().__init__()
        c = self.config = config
        self.role = nn.Linear(width, c.role)
        self.record = nn.Sequential(nn.Linear(4 * c.role, 2 * c.role), nn.GELU(),
                                    nn.Linear(2 * c.role, c.record, bias=False))
        self.mover = nn.Linear(width, c.mover)
        self.query = nn.Sequential(nn.Linear(2 * width + 4 * c.record, c.hidden), nn.GELU(),
                                   nn.Linear(c.hidden, c.dim))
        source = action_dim + GEOMETRY_DIM + 4 * c.record + (1 + CONTACTS) * c.role + c.mover
        self.enter = nn.Linear(source, c.hidden)
        self.key = nn.Sequential(nn.GELU(), nn.Linear(c.hidden, c.hidden), nn.GELU())
        self.out = nn.Linear(c.hidden, c.dim + 1)
        self.refine = Refine(width, c.hidden + c.dim, c) if c.refine else None

    def forward(self, pieces, global_token, piece_mask, b):
        near = F.pad(self.role(pieces), (0, 0, 1, 0))  # row 0: no piece
        table = self.record(lookup(near, b['records']))
        table = table * b['records'].any(-1, keepdim=True)
        origin = b['from_indices'][..., None]
        query = self.query(torch.cat((pieces, global_token[:, None].expand_as(pieces), lookup(table, b['lift'])), -1))
        query = lookup(query, origin)
        logits, hidden, product = self.score(query, (
            b['actions'].to(pieces.dtype), b['geometry'].to(pieces.dtype), lookup(table, b['lines']),
            lookup(near, b['capture'][..., None]), lookup(near, b['contacts']),
            lookup(self.mover(pieces), origin)))
        logits = logits.masked_fill(~b['action_mask'], -1e9)
        if self.refine is None:
            return logits
        first, index = logits.detach().topk(min(self.config.refine, logits.shape[1]), -1)
        moves = lookup(torch.cat((hidden, product), -1), index[..., None])
        keep = b['action_mask'].gather(1, index)
        delta = self.refine(moves, first, keep, pieces, piece_mask).masked_fill(~keep, 0.)
        return logits.scatter_add(1, index, delta)

    def score(self, query, inputs):
        hidden = self.key(self.enter(torch.cat(inputs, -1)))
        key, bias = self.out(hidden).split((self.config.dim, 1), -1)
        product = query * key
        return product.sum(-1).float() * self.config.dim ** -0.5 + bias.squeeze(-1).float(), hidden, product

    def flat(self, tokens, global_tokens, line_pieces, lift, records, links, features, rows=None, masks=None, shape=None):
        """Move probabilities [moves] of a whole wave: tokens [rows, WAVE_PIECES, width]. The same
        arithmetic as forward without its padding; row 0 of the pieces and records means nothing.
        A refining head also needs `rows` (the wave row of each policy row), the wave's piece
        `masks` and `shape`: (policy rows, moves, pieces) no smaller than any in the wave."""
        take = lambda table, ids: table.index_select(0, ids.flatten()).reshape(*ids.shape[:-1], -1)
        if features.dtype == torch.int16:
            features = features.view(torch.bfloat16)
        pieces = tokens.flatten(0, 1).index_select(0, line_pieces)
        near = F.pad(self.role(pieces)[1:], (0, 0, 1, 0))
        table = self.record(take(near, records)) * records.any(-1, keepdim=True)
        query = self.query(torch.cat((pieces, global_tokens.index_select(0, line_pieces // WAVE_PIECES), take(table, lift)), -1))
        origin, lines, capture, contacts, row = links.split((1, 4, 1, CONTACTS, 1), -1)
        logits, hidden, product = self.score(take(query, origin), (
            features, take(table, lines), take(near, capture), take(near, contacts), take(self.mover(pieces), origin)))
        row = row.flatten().long()
        if self.refine is not None:
            count, width, n = shape
            size = torch.zeros(max(len(tokens), count) + 1, dtype=torch.long, device=row.device).scatter_add(0, row, torch.ones_like(row))
            start = size.cumsum(0) - size
            column = torch.arange(len(row), device=row.device) - start[row]
            # Moves of the padding row go to an extra last row that is cut off again.
            place = row.clamp_max(count) * width + column.clamp_max(width - 1)
            table = logits.new_full(((count + 1) * width,), -1e9).scatter(0, place, logits)[:count * width].view(count, width)
            first, index = table.topk(min(self.config.refine, width), -1)
            keep = index < size[:count, None]
            index = (start[:count, None] + index).clamp_max(len(row) - 1)
            moves = torch.cat((hidden, product), -1)[index]
            delta = self.refine(moves, first, keep, tokens[rows, :n], masks[rows, :n]).masked_fill(~keep, 0.)
            logits = logits.scatter_add(0, index.flatten(), delta.flatten())
        top = logits.new_full((len(tokens) + 1,), -1e9).scatter_reduce(0, row, logits, 'amax')
        weights = (logits - top[row]).exp()
        return weights / torch.zeros_like(top).scatter_add(0, row, weights)[row]
