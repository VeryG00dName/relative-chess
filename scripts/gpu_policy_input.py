"""Lossless policy relation decoding for native compact inference packets.

Four clipped offsets and eight flags reconstruct the 20 relation features (16
geometry/attack features and 4 x-ray bits; the flag byte's bit 7 is its sign bit).
Zero packets remain zero padding. The fused kernel decodes, scales by exact
powers of two and casts to the policy dtype without float32 intermediates.
Only the fixed feature width/block and output dtype specialize the kernel;
policy batch/action/piece sizes do not create a graph cache.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['pairs', 'actions', 'pieces'])
def _decode(SOURCE, OUTPUT, META, APPROACH, APPROACH_OUT, pairs, actions, pieces,
            RAGGED: tl.constexpr, WITH_APPROACH: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if RAGGED:
        row = r // (actions * pieces)
        a = r // pieces % actions
        j = r % pieces
        count = tl.load(META + row * 4, r < pairs, 0)
        width = tl.load(META + row * 4 + 1, r < pairs, 0)
        base = tl.load(META + row * 4 + 3, r < pairs, 0)
        source = base + a * width + j
        keep = (r < pairs) & (a < count) & (j < width)
    else:
        source = r
        keep = r < pairs
    dx = tl.load(SOURCE + source * 5, keep, 0).to(tl.int32)
    dy = tl.load(SOURCE + source * 5 + 1, keep, 0).to(tl.int32)
    dm = tl.load(SOURCE + source * 5 + 2, keep, 0).to(tl.int32)
    dp = tl.load(SOURCE + source * 5 + 3, keep, 0).to(tl.int32)
    flags = tl.load(SOURCE + source * 5 + 4, keep, 0).to(tl.int32)
    valid = (dx != 0) | (dy != 0) | (dm != 0) | (dp != 0) | (flags != 0)
    d = tl.arange(0, 32)  # 20 features; Triton ranges are powers of two
    sx = (dx > 0).to(tl.int32) - (dx < 0).to(tl.int32)
    sy = (dy > 0).to(tl.int32) - (dy < 0).to(tl.int32)
    sm = (dm > 0).to(tl.int32) - (dm < 0).to(tl.int32)
    sp = (dp > 0).to(tl.int32) - (dp < 0).to(tl.int32)
    v = tl.where(d[None, :] == 0, sx[:, None], 0)
    v = tl.where(d[None, :] == 1, sy[:, None], v)
    v = tl.where(d[None, :] == 2, sm[:, None], v)
    v = tl.where(d[None, :] == 3, sp[:, None], v)
    v = tl.where(d[None, :] == 4, (dx == 0)[:, None], v)
    v = tl.where(d[None, :] == 5, (dy == 0)[:, None], v)
    v = tl.where(d[None, :] == 6, ((dm == 0) | (dp == 0))[:, None], v)
    v = tl.where(d[None, :] == 7, (flags & 1)[:, None], v)
    v = tl.where(d[None, :] == 8, dx[:, None], v)
    v = tl.where(d[None, :] == 9, dy[:, None], v)
    v = tl.where(d[None, :] == 10, ((flags >> 1) & 1)[:, None], v)
    v = tl.where(d[None, :] == 11, tl.maximum(tl.abs(dx), tl.abs(dy))[:, None], v)
    v = tl.where(d[None, :] == 12, dm[:, None], v)
    v = tl.where(d[None, :] == 13, dp[:, None], v)
    v = tl.where(d[None, :] == 14, ((flags >> 2) & 1)[:, None], v)
    v = tl.where(d[None, :] == 15, ((flags >> 3) & 1)[:, None], v)
    v = tl.where(d[None, :] == 16, ((flags >> 4) & 1)[:, None], v)
    v = tl.where(d[None, :] == 17, ((flags >> 5) & 1)[:, None], v)
    v = tl.where(d[None, :] == 18, ((flags >> 6) & 1)[:, None], v)
    v = tl.where(d[None, :] == 19, ((flags >> 7) & 1)[:, None], v).to(tl.float32)
    scaled = (d == 8) | (d == 9) | (d == 11) | (d == 12) | (d == 13)
    v = tl.where(scaled[None, :], v * 0.125, v)
    tl.store(OUTPUT + r[:, None] * 20 + d[None, :], tl.where(valid[:, None], v, 0),
             (r < pairs)[:, None] & (d < 20)[None, :])
    if WITH_APPROACH:
        e = tl.arange(0, 2)
        extra = tl.load(APPROACH + source[:, None] * 2 + e[None, :], keep[:, None], 0)
        tl.store(APPROACH_OUT + r[:, None] * 2 + e[None, :], extra, (r < pairs)[:, None])


def decode_policy_relations(source, dtype=torch.bfloat16):
    assert source.is_cuda and source.dtype == torch.int8 and source.shape[-1] == 5 and source.is_contiguous()
    output = torch.empty(source.shape[:-1] + (20,), device=source.device, dtype=dtype)
    pairs = source.numel() // 5
    if pairs:
        _decode[(triton.cdiv(pairs, 64),)](source, output, None, None, None, pairs, 0, 0,
                                         RAGGED=False, WITH_APPROACH=False, BLOCK=64)
    return output


@triton.jit(do_not_specialize=['count', 'actions'])
def _actions(SOURCE, ORIGINS, META, OUTPUT, FROM, MASK, count, actions, BLOCK: tl.constexpr):
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = r // actions
    a = r % actions
    limit = tl.load(META + row * 4, r < count, 0)
    base = tl.load(META + row * 4 + 2, r < count, 0)
    valid = (r < count) & (a < limit)
    d = tl.arange(0, 64)
    features = tl.load(SOURCE + (base + a)[:, None] * 36 + d[None, :], valid[:, None] & (d < 36)[None, :], 0)
    origin = tl.load(ORIGINS + base + a, valid, 0)
    tl.store(OUTPUT + r[:, None] * 36 + d[None, :], features, (r < count)[:, None] & (d < 36)[None, :])
    tl.store(FROM + r, origin, r < count)
    tl.store(MASK + r, valid, r < count)


def expand_policy_inputs(arrays, dtype, upload=None):
    from policy_transport import policy_shape
    b, a, n = policy_shape(arrays)
    upload = upload or (lambda x: torch.from_numpy(x).to('cuda', non_blocking=True))
    return expand_device(upload(arrays['actions']), upload(arrays['destinations']), upload(arrays['from_indices']),
                         upload(arrays['row_meta']), upload(arrays['destination_approach']), b, a, n, dtype)


def expand_device(source, relations, origins, meta, approach, b, a, n, dtype):
    """Dense (b, a, n) policy tensors from device-resident compact packets. Rows
    of `meta` with a zero count are empty, so b, a and n may be a padded bucket
    (CUDA-graph policy replays) as long as `meta` has b rows."""
    actions = torch.empty((b, a, 36), device=source.device)
    destinations = torch.empty((b, a, n, 20), device=source.device, dtype=dtype)
    from_indices = torch.empty((b, a), device=source.device, dtype=torch.int64)
    mask = torch.empty((b, a), device=source.device, dtype=torch.bool)
    destination_approach = torch.empty((b, a, n, 2), device=source.device)
    _actions[(triton.cdiv(b * a, 32),)](source, origins, meta, actions, from_indices, mask, b * a, a, BLOCK=32)
    _decode[(triton.cdiv(b * a * n, 64),)](relations, destinations, meta, approach, destination_approach,
                                         b * a * n, a, n, RAGGED=True, WITH_APPROACH=True, BLOCK=64)
    return actions, destinations, from_indices, mask, destination_approach


@triton.jit(do_not_specialize=['pairs', 'selected', 'pieces'])
def _decode_selected(SOURCE, OUTPUT, META, APPROACH, APPROACH_OUT, INDEX, pairs, selected, pieces,
                     BLOCK: tl.constexpr):
    """_decode's ragged branch for chosen actions only: output (b, selected, pieces) holds action
    INDEX[row, s] of each row (two-stage policy: the full head's top-K)."""
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = r // (selected * pieces)
    s = r // pieces % selected
    j = r % pieces
    a = tl.load(INDEX + row * selected + s, r < pairs, 0)
    count = tl.load(META + row * 4, r < pairs, 0)
    width = tl.load(META + row * 4 + 1, r < pairs, 0)
    base = tl.load(META + row * 4 + 3, r < pairs, 0)
    source = base + a * width + j
    keep = (r < pairs) & (a < count) & (j < width)
    dx = tl.load(SOURCE + source * 5, keep, 0).to(tl.int32)
    dy = tl.load(SOURCE + source * 5 + 1, keep, 0).to(tl.int32)
    dm = tl.load(SOURCE + source * 5 + 2, keep, 0).to(tl.int32)
    dp = tl.load(SOURCE + source * 5 + 3, keep, 0).to(tl.int32)
    flags = tl.load(SOURCE + source * 5 + 4, keep, 0).to(tl.int32)
    valid = (dx != 0) | (dy != 0) | (dm != 0) | (dp != 0) | (flags != 0)
    d = tl.arange(0, 32)
    sx = (dx > 0).to(tl.int32) - (dx < 0).to(tl.int32)
    sy = (dy > 0).to(tl.int32) - (dy < 0).to(tl.int32)
    sm = (dm > 0).to(tl.int32) - (dm < 0).to(tl.int32)
    sp = (dp > 0).to(tl.int32) - (dp < 0).to(tl.int32)
    v = tl.where(d[None, :] == 0, sx[:, None], 0)
    v = tl.where(d[None, :] == 1, sy[:, None], v)
    v = tl.where(d[None, :] == 2, sm[:, None], v)
    v = tl.where(d[None, :] == 3, sp[:, None], v)
    v = tl.where(d[None, :] == 4, (dx == 0)[:, None], v)
    v = tl.where(d[None, :] == 5, (dy == 0)[:, None], v)
    v = tl.where(d[None, :] == 6, ((dm == 0) | (dp == 0))[:, None], v)
    v = tl.where(d[None, :] == 7, (flags & 1)[:, None], v)
    v = tl.where(d[None, :] == 8, dx[:, None], v)
    v = tl.where(d[None, :] == 9, dy[:, None], v)
    v = tl.where(d[None, :] == 10, ((flags >> 1) & 1)[:, None], v)
    v = tl.where(d[None, :] == 11, tl.maximum(tl.abs(dx), tl.abs(dy))[:, None], v)
    v = tl.where(d[None, :] == 12, dm[:, None], v)
    v = tl.where(d[None, :] == 13, dp[:, None], v)
    v = tl.where(d[None, :] == 14, ((flags >> 2) & 1)[:, None], v)
    v = tl.where(d[None, :] == 15, ((flags >> 3) & 1)[:, None], v)
    v = tl.where(d[None, :] == 16, ((flags >> 4) & 1)[:, None], v)
    v = tl.where(d[None, :] == 17, ((flags >> 5) & 1)[:, None], v)
    v = tl.where(d[None, :] == 18, ((flags >> 6) & 1)[:, None], v)
    v = tl.where(d[None, :] == 19, ((flags >> 7) & 1)[:, None], v).to(tl.float32)
    scaled = (d == 8) | (d == 9) | (d == 11) | (d == 12) | (d == 13)
    v = tl.where(scaled[None, :], v * 0.125, v)
    tl.store(OUTPUT + r[:, None] * 20 + d[None, :], tl.where(valid[:, None], v, 0),
             (r < pairs)[:, None] & (d < 20)[None, :])
    e = tl.arange(0, 2)
    extra = tl.load(APPROACH + source[:, None] * 2 + e[None, :], keep[:, None], 0)
    tl.store(APPROACH_OUT + r[:, None] * 2 + e[None, :], extra, (r < pairs)[:, None])


def expand_actions_device(source, origins, meta, b, a):
    """expand_device's per-action tensors only: features, origins and mask (b, a)."""
    actions = torch.empty((b, a, 36), device=source.device)
    from_indices = torch.empty((b, a), device=source.device, dtype=torch.int64)
    mask = torch.empty((b, a), device=source.device, dtype=torch.bool)
    _actions[(triton.cdiv(b * a, 32),)](source, origins, meta, actions, from_indices, mask, b * a, a, BLOCK=32)
    return actions, from_indices, mask


def expand_selected_device(relations, meta, approach, index, b, n, dtype):
    """expand_device's (move, piece) tensors for the chosen actions `index` (b, k) only: exactly the
    rows expand_device would give at those actions (gathered), without decoding the rest."""
    k = index.shape[1]
    index = index.contiguous()
    destinations = torch.empty((b, k, n, 20), device=relations.device, dtype=dtype)
    destination_approach = torch.empty((b, k, n, 2), device=relations.device)
    _decode_selected[(triton.cdiv(b * k * n, 64),)](relations, destinations, meta, approach, destination_approach,
                                                    index, b * k * n, k, n, BLOCK=64)
    return destinations, destination_approach
