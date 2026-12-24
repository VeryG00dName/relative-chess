"""Explicit optional training/search settings; actual WDL outcomes stay unchanged."""
import math


def parse_schedule(text):
    """'11:512,21:800' -> [(11, 512), (21, 800)] (from-round, value), sorted."""
    entries = []
    for part in filter(None, (text or '').split(',')):
        round_number, value = part.split(':')
        entries.append((int(round_number), int(value)))
    entries.sort()
    if any(r < 1 or v < 2 for r, v in entries):
        raise ValueError('Visit schedule entries need round >= 1 and visits >= 2')
    return entries


def visits_for_round(round_number, base, schedule=''):
    """A round's value of a scheduled setting (visits, round size, ply cap): `base`,
    overridden from each scheduled round on."""
    visits = base
    for start, value in parse_schedule(schedule):
        if round_number >= start:
            visits = value
    return visits


scheduled = visits_for_round


def learning_rate(update, base, minimum=0., warmup=0, decay_updates=0):
    """Linear warmup over `warmup` updates, then cosine from `base` to `minimum`
    over `decay_updates` updates (0 = constant `base`), then `minimum`."""
    if warmup and update < warmup:
        return base * (update + 1) / warmup
    if not decay_updates:
        return base
    progress = min(1., (update - warmup) / decay_updates)
    return minimum + (base - minimum) * 0.5 * (1 + math.cos(math.pi * progress))


def dirichlet_alpha(actions, scale=0.):
    return min(.30,scale/max(actions,1)) if scale else .15


def update_budget(policy_positions, batch_size, fixed, ratio=0., minimum=1, maximum=128, cover_fresh=False):
    """Optimizer updates for a round: ratio x new policy rows / batch, rounded.
    `cover_fresh` (fresh-first sampling, ratio >= 1): at least enough batches for
    every new row; rounding alone left 1 of 1,025 rows unseen at ratio 1."""
    if ratio < 0 or not math.isfinite(ratio) or minimum < 1 or maximum < minimum:
        raise ValueError('Invalid update budget')
    if not ratio:
        return fixed
    updates = round(policy_positions*ratio/batch_size)
    if cover_fresh and ratio >= 1:
        updates = max(updates, math.ceil(policy_positions/batch_size))
    return max(minimum,min(maximum,updates))


# Rounds recorded before each round stored its own update budget all used ratio 1.
LEGACY_REPLAY_RATIO = 1.


def round_target_met(entry, training):
    """Whether a recorded round collected its position target. Concurrent curriculum
    collection ends the round on the ordinary quota alone: the curriculum stops starting
    games at its own quota but can finish short of it (arm B round 5, Nov 1: 585 of 614),
    so there only the ordinary source is held to its target."""
    sources = entry.get('source_collection')
    if entry.get('collection') == 'concurrent' and sources:
        return sources['normal']['admitted_policy_positions'] >= sources['normal']['target_positions']
    return entry['admitted_policy_positions'] >= entry.get('target_positions', training.get('round_positions', 30000))


def round_update_budget(entry, training):
    """(expected updates, budget) for a recorded round, from the budget that round ran
    with, so a later config change never invalidates earlier rounds. The controller
    and the watchdog both check rounds with this."""
    budget = entry.get('update_budget') or dict(
        batch_size=training.get('batch_size', 1024), ratio=LEGACY_REPLAY_RATIO,
        minimum=training.get('minimum_updates', 1), maximum=training.get('maximum_updates', 128))
    expected = update_budget(entry['admitted_policy_positions'], budget['batch_size'], 0, budget['ratio'],
                             budget['minimum'], budget['maximum'], budget.get('cover_fresh', False))
    return expected, budget


def configure_decay(optimizer, model, enabled):
    """Keep parameter order and per-parameter Adam moments intact on resume.

    Store parameter names so regrouped checkpoints map moments to the correct
    parameters on their next resume; preserve every other optimizer option.
    """
    if not enabled:
        return
    names={id(p):name for name,p in model.named_parameters()}
    groups={}
    for group in optimizer.param_groups:
        for parameter in group['params']:
            copied={k:v for k,v in group.items() if k not in ('params','param_names')}
            name=names[id(parameter)]
            copied['weight_decay']=0. if parameter.ndim==1 or 'rel_bias' in name else group['weight_decay']
            key=tuple((k,repr(v)) for k,v in sorted(copied.items()))
            if key not in groups:
                groups[key]=dict(copied,params=[],param_names=[])
            groups[key]['params'].append(parameter)
            groups[key]['param_names'].append(name)
    optimizer.param_groups[:]=list(groups.values())


def make_optimizer(model, lr, saved=None, exclude_decay=False):
    """AdamW over the model, restoring saved moments by parameter name.

    Parameters the saved optimizer never saw (a newly added head) join with
    fresh moments; every other parameter keeps its exact Adam state."""
    import torch
    parameters=list(model.parameters())
    names=dict(model.named_parameters())
    groups=parameters
    added=[]
    if saved and len(saved['param_groups']) > 1:
        groups=[];offset=0
        for group in saved['param_groups']:
            size=len(group['params'])
            members=([names[name] for name in group['param_names']] if group.get('param_names')
                     else parameters[offset:offset+size])
            groups.append({'params':members})
            offset+=size
        known={id(p) for g in groups for p in g['params']}
        added=[p for p in parameters if id(p) not in known]
        if offset+len(added)!=len(parameters):
            raise ValueError('Optimizer parameter layout changed')
    elif saved and len(saved['param_groups'][0]['params'])!=len(parameters):
        raise ValueError('Optimizer parameter layout changed')
    optimizer=torch.optim.AdamW(groups,lr=lr,weight_decay=1e-4)
    if saved:
        optimizer.load_state_dict(saved)
        # load_state_dict restores every saved hyperparameter, including lr, so a
        # resumed run used to ignore --lr silently. Moments/steps stay restored.
        for group in optimizer.param_groups:
            group['lr']=lr
        if added:
            # Use the decayed group's options; configure_decay then exempts 1-D params.
            source=max(optimizer.param_groups,key=lambda g:g['weight_decay'])
            template={k:v for k,v in source.items() if k not in ('params','param_names')}
            group=dict(template,params=added)
            if any('param_names' in g for g in optimizer.param_groups):
                group['param_names']=[n for n,q in model.named_parameters() if any(q is a for a in added)]
            optimizer.add_param_group(group)
    configure_decay(optimizer,model,exclude_decay)
    return optimizer
