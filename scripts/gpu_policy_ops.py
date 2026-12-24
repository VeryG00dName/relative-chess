"""Inference-only pointwise policy fusion; GEMM and softmax layouts stay eager.

Each kernel keeps the original BF16/FP32 rounding boundaries. Variable outer
dimensions are runtime scalars, so exact policy shapes need no replay cache.
Training and CPU execution keep the ordinary autograd implementation.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['count', 'actions', 'pieces'])
def _logits(RELATION, SCALE, BIAS, CONTENT, MASK, OUTPUT, count, actions, pieces,
            HEADS: tl.constexpr, HEAD_SCALE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = i % pieces
    a = i // pieces % actions
    h = i // (pieces * actions) % HEADS
    b = i // (pieces * actions * HEADS)
    pair = (b * actions + a) * pieces + j
    rel = tl.load(RELATION + pair * HEADS + h, i < count, 0).to(tl.float32)
    scale = tl.load(SCALE + pair, i < count, 0)
    bias = tl.load(BIAS + h, i < count, 0)
    content = tl.load(CONTENT + i, i < count, 0)
    # Eager multiplication returns BF16 before adding the FP32 relation.
    content = (content.to(tl.float32) * HEAD_SCALE).to(CONTENT.dtype.element_ty).to(tl.float32)
    value = (rel * scale + bias) + content
    mask = tl.load(MASK + b * pieces + j, i < count, 0)
    tl.store(OUTPUT + i, tl.where(mask, value, -1.e9), i < count)


def normalized_logits(relation, scale, bias, content, piece_mask, head_scale):
    assert relation.is_contiguous() and scale.is_contiguous() and content.is_contiguous()
    b, h, a, n = content.shape
    output = torch.empty((b, h, a, n), device=content.device, dtype=torch.float32)
    _logits[(triton.cdiv(output.numel(), 256),)](
        relation, scale, bias, content, piece_mask.contiguous(), output, output.numel(), a, n,
        HEADS=h, HEAD_SCALE=head_scale, BLOCK=256, enable_fp_fusion=False)
    return output


@triton.jit(do_not_specialize=['count', 'actions', 'pieces'])
def _scale_weights(WEIGHTS, SCALE, OUTPUT, count, actions, pieces, HEADS: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = i % pieces
    a = i // pieces % actions
    b = i // (pieces * actions * HEADS)
    weight = tl.load(WEIGHTS + i, i < count, 0).to(tl.float32)
    scale = tl.load(SCALE + (b * actions + a) * pieces + j, i < count, 0)
    tl.store(OUTPUT + i, weight * scale, i < count)


def scaled_weights(weights, scale):
    assert weights.is_contiguous() and scale.is_contiguous()
    b, h, a, n = weights.shape
    output = torch.empty_like(weights)
    _scale_weights[(triton.cdiv(weights.numel(), 256),)](
        weights, scale, output, weights.numel(), a, n, HEADS=h, BLOCK=256, enable_fp_fusion=False)
    # Preserve the eager transpose's storage order for the following GEMM.
    return output.transpose(1, 2)


@triton.jit(do_not_specialize=['count'])
def _affine(INPUT, WEIGHT, BIAS, OUTPUT, count, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(INPUT + i, i < count, 0).to(tl.float32)
    gain = tl.load(WEIGHT + i % WIDTH, i < count, 0)
    bias = tl.load(BIAS + i % WIDTH, i < count, 0)
    tl.store(OUTPUT + i, value * gain + bias, i < count)


def template_affine(templates, weight, bias):
    assert templates.is_contiguous()
    output = torch.empty_like(templates)
    _affine[(triton.cdiv(templates.numel(), 256),)](
        templates, weight, bias, output, templates.numel(), WIDTH=templates.shape[-1], BLOCK=256,
        enable_fp_fusion=False)
    return output
