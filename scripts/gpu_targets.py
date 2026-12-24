"""Effective proved teaching targets, separate from observed game outcomes."""
import torch


def value_target(row):
    observed = row['value']
    if observed is None:return None  # capped games remain censored
    oracle = row.get('oracle')
    if not oracle:return observed
    value = oracle['value']
    if value not in (-1.,0.,1.) or len(oracle.get('proof_sha256','')) != 64:
        raise ValueError('Invalid certified value target')
    return value


def policy_target(row):
    policy = row['policy']
    oracle = row.get('oracle')
    if not oracle or 'policy_index' not in oracle:return policy
    index, weight = oracle['policy_index'], oracle['policy_weight']
    if not isinstance(index,int) or not 0 <= index < len(policy) or not 0 <= weight <= 1:
        raise ValueError('Invalid certified policy target')
    target = torch.as_tensor(policy,dtype=torch.float32).clone()
    target *= 1-weight;target[index] += weight
    return target


def has_moves_left_target(row):
    return row.get('moves_left') is not None and row['value'] is not None and value_target(row) == row['value']


def search_wdl(row, min_visits=1):
    """(loss, draw, win) of the best root move after the row's search, for the side to move: the most
    visited move (ties: the higher value), as Lc0 blends its best move's Q and D into the value target.
    None when the row recorded no searched moves (`children`: index, visits, value, draw per visited
    root move) or the best one has fewer than `min_visits` visits. The root's own averaged value is not
    used: Gumbel search spreads visits over its sampled moves, so it sits below the best move's."""
    children = row.get('children')
    if not children or not children['visits']:
        return None
    visits, values, draws = children['visits'], children['value'], children['draw']
    best = max(range(len(visits)), key=lambda i: (visits[i], values[i]))
    if visits[best] < min_visits:
        return None
    draw = min(max(float(draws[best]), 0.), 1.)
    value = min(max(float(values[best]), draw - 1.), 1. - draw)
    return ((1. - draw - value) / 2., draw, (1. - draw + value) / 2.)


def blended_wdl(row, weight, min_visits=1):
    """Value target (loss, draw, win): (1 - weight) * outcome + weight * search_wdl. Certified rows and
    rows without a searched best move keep their outcome (or certificate) alone."""
    value = value_target(row)
    outcome = (max(-value, 0.), 1. - abs(value), max(value, 0.))
    searched = None if (not weight or row.get('oracle')) else search_wdl(row, min_visits)
    if searched is None:
        return outcome
    return tuple((1. - weight) * o + weight * s for o, s in zip(outcome, searched))
