"""CPU helpers for lossless, unpadded policy inference transport.

The dense output shape stays unchanged. Only actual actions and actual
move/piece relations cross the host/device boundary; row offsets restore
the exact zero-padded tensors used by the original head.
"""
import numpy as np


def policy_shape(arrays):
    if 'policy_shape' in arrays:
        return tuple(map(int, arrays['policy_shape']))
    return arrays['destinations'].shape[:3]


def dense_policy_arrays(arrays):
    if 'row_meta' not in arrays:
        return arrays
    b, a, n = policy_shape(arrays)
    actions = np.zeros((b, a, arrays['actions'].shape[-1]), np.float32)
    destinations = np.zeros((b, a, n, 5), np.int8)
    approach = np.zeros((b, a, n, 2), np.float32)
    origins = np.zeros((b, a), np.int64)
    mask = np.zeros((b, a), np.bool_)
    for i, (count, pieces, action_base, pair_base) in enumerate(arrays['row_meta']):
        count, pieces, action_base, pair_base = map(int, (count, pieces, action_base, pair_base))
        actions[i, :count] = arrays['actions'][action_base:action_base + count]
        origins[i, :count] = arrays['from_indices'][action_base:action_base + count]
        mask[i, :count] = True
        destinations[i, :count, :pieces] = arrays['destinations'][pair_base:pair_base + count * pieces].reshape(count, pieces, 5)
        approach[i, :count, :pieces] = arrays['destination_approach'][pair_base:pair_base + count * pieces].reshape(count, pieces, 2)
    return dict(actions=actions, destinations=destinations, from_indices=origins, action_mask=mask,
                destination_approach=approach)
