"""Batched PUCT self-play: one Rust rules worker feeds one CUDA evaluator.

Each wave selects at most one leaf from each game, avoiding duplicate pending
leaves or virtual-loss changes. Trees survive actual moves. Completed games
provide outcomes; capped games contribute search policies with no value target.
"""
from dataclasses import dataclass, field
from copy import deepcopy
import math
import random
import time


class Rules:
    def __init__(self, engine, seed=42, verify_mate=False):
        self.engine, self.seed = engine, seed
        self.calls = self.positions = 0
        self.seconds = 0.
        self.verify_mate=verify_mate
        self.mate_checks=self.mate_witnesses=0
        self.mate_check_seconds=0.

    def __call__(self, items):
        result = []
        start = time.perf_counter()
        for offset in range(0,len(items),64):
            chunk = items[offset:offset+64]
            if self.verify_mate: chunk=[dict(x,verify_mate=True) for x in chunk]
            result.extend(self.engine.request('neural-batch',items=chunk,
                config={'seed':self.seed})['items'])
            self.calls += 1
            self.positions += len(chunk)
        self.seconds += time.perf_counter()-start
        self.mate_checks+=sum(x.get('mate_checks',0) for x in result)
        self.mate_witnesses+=sum(x.get('mate_in_one') is not None for x in result)
        self.mate_check_seconds+=sum(x.get('mate_check_ms',0) for x in result)/1000.
        return result


def terminal_value(item):
    status = item['status']
    if status['state'] == 'playing':
        return None
    winner = status['winner']
    return 0. if winner is None else (1. if winner == item['position']['turn'] else -1.)


@dataclass
class Node:
    item: dict
    priors: list
    estimate: float
    n: int = 0
    w: float = 0.
    children: dict = field(default_factory=dict)
    order: list = field(default_factory=list)

    def __post_init__(self):
        self.initialized=not self.item.get('value_only',False)
        if self.item.get('mate_in_one') is not None:
            self.estimate = 1.
        self.order = sorted(range(len(self.priors)),key=lambda i:(-self.priors[i],i))

    @property
    def mean(self):
        return self.w/self.n if self.n else self.estimate


def backup(path, value):
    for node in reversed(path):
        node.n += 1
        node.w += value
        value = -value


def correct_backup(path, delta):
    for node in reversed(path):
        node.w += delta
        delta = -delta


def noisy_priors(node, rng, fraction, alpha):
    if not node.priors or fraction == 0:
        return node.priors
    noise = [rng.gammavariate(alpha,1) for _ in node.priors]
    total = sum(noise)
    return [(1-fraction)*p+fraction*n/total for p,n in zip(node.priors,noise)]


def search_batch(roots, rules, evaluator, simulations, rng, noise=0.25,
                 alpha=0.15, cpuct=1.5, base=4, scale=1.5, max_depth=128, lazy=True,
                 use_fpu=True, fpu_reduction=0.25, fpu_root_reduction=0.10):
    """Targets a total root visit budget; retained subtree visits count toward it."""
    steps=search_steps(roots,rules,simulations,rng,noise,alpha,cpuct,base,scale,max_depth,lazy,
                       use_fpu,fpu_reduction,fpu_root_reduction)
    try:
        items=next(steps)
        while True:
            items=steps.send(evaluator(items))
    except StopIteration as finished:
        return finished.value
    finally:
        steps.close()


def search_steps(roots, rules, simulations, rng, noise=0.25,
                 alpha=0.15, cpuct=1.5, base=4, scale=1.5, max_depth=128, lazy=True,
                 use_fpu=True, fpu_reduction=0.25, fpu_root_reduction=0.10):
    """Same PUCT traversal, yielding inference requests for cooperative batching."""
    def initialize(nodes):
        items=rules([{'position':node.item['position']} for node in nodes])
        predictions=yield items
        for node,item,(priors,_) in zip(nodes,items,predictions):
            assert item['status']==node.item['status'], 'Full and cheap terminal checks disagree'
            if item.get('mate_in_one') is not None:
                old_est = node.estimate
                node.estimate = 1.
                if node.n > 0:
                    node.w += 1. - old_est
            node.item=item
            node.priors=priors
            node.order=sorted(range(len(priors)),key=lambda i:(-priors[i],i))
            node.initialized=True
    deferred_roots=[r for r in roots if not r.initialized and terminal_value(r.item) is None]
    if deferred_roots: yield from initialize(deferred_roots)
    root_priors = [noisy_priors(r,rng,noise,alpha) for r in roots]
    root_orders = [sorted(range(len(p)),key=lambda i:(-p[i],i)) for p in root_priors]
    stats = {'new_simulations':0,'maximum_depth':0,'depth_cutoffs':0,'waves':0,
             'policy_expansions':len(deferred_roots),'value_only_leaves':0}
    stats['known_mate_selections']=0
    while True:
        pending, descriptors = [], []
        progressed = False
        for game,root in enumerate(roots):
            if root.n >= simulations or terminal_value(root.item) is not None:
                continue
            progressed = True
            node, path = root, [root]
            pending_child = False
            initialization=False
            while True:
                end = terminal_value(node.item)
                if end is not None:
                    backup(path,end)
                    break
                if len(path)-1 >= max_depth:
                    backup(path,node.estimate)
                    stats['depth_cutoffs'] += 1
                    break
                if not node.initialized:
                    pending.append({'position':node.item['position']})
                    descriptors.append(('initialize',node,None,path))
                    initialization=True
                    break
                priors = root_priors[game] if node is root else node.priors
                order = root_orders[game] if node is root else node.order
                mate=node.item.get('mate_in_one')
                if mate is not None:
                    if not 0<=mate<len(priors): raise ValueError('Invalid exact mate witness')
                    stats['known_mate_selections']+=1
                    if mate not in node.children:
                        pending.append({'position':node.item['position'],
                                        'mv':node.item['actions'][mate]['mv'],'value_only':lazy})
                        descriptors.append(('leaf',node,mate,path))
                        pending_child = True
                        break
                    node = node.children[mate]
                    path.append(node)
                    continue
                if use_fpu:
                    if not order:
                        raise RuntimeError('Playing state has no generated actions')
                    first_unvisited = next((i for i in order if i not in node.children), None)
                    sqrt_n = math.sqrt(max(1, node.n))
                    best_visited = None
                    best_score = -math.inf
                    visited_mass = 0.
                    for i in order:
                        child = node.children.get(i)
                        if child is not None:
                            visited_mass += priors[i]
                            s = -child.mean + cpuct * priors[i] * sqrt_n / (1 + child.n)
                            if s > best_score:
                                best_score = s
                                best_visited = i
                    expand = None
                    if best_visited is None and first_unvisited is not None:
                        expand = first_unvisited
                    elif best_visited is not None and first_unvisited is not None:
                        if node is root:
                            parent_mean = (node.estimate + node.w) / (node.n + 1.)
                            reduction = fpu_root_reduction
                        else:
                            parent_mean = node.mean
                            reduction = fpu_reduction
                        fpu = parent_mean - reduction * math.sqrt(max(0., visited_mass))
                        unvisited_score = fpu + cpuct * priors[first_unvisited] * sqrt_n
                        if unvisited_score > best_score:
                            expand = first_unvisited
                    if expand is not None:
                        pending.append({'position':node.item['position'],
                                        'mv':node.item['actions'][expand]['mv'],'value_only':lazy})
                        descriptors.append(('leaf',node,expand,path))
                        pending_child = True
                        break
                    node = node.children[best_visited]
                    path.append(node)
                    continue
                allowed = order[:max(1,min(len(order),int(base+scale*math.sqrt(node.n))))]
                if not allowed:
                    raise RuntimeError('Playing state has no generated actions')
                unvisited = next((i for i in allowed if i not in node.children),None)
                if unvisited is not None:
                    pending.append({'position':node.item['position'],
                                    'mv':node.item['actions'][unvisited]['mv'],'value_only':lazy})
                    descriptors.append(('leaf',node,unvisited,path))
                    pending_child = True
                    break
                active = max(sum(priors[i] for i in allowed),1e-12)
                index = max(allowed,key=lambda i:
                    -node.children[i].mean + cpuct*priors[i]/active*
                    math.sqrt(max(1,node.n))/(1+node.children[i].n))
                node = node.children[index]
                path.append(node)
            stats['maximum_depth'] = max(stats['maximum_depth'],len(path)-1+int(pending_child))
            stats['new_simulations'] += int(not initialization)
        if not progressed:
            break
        stats['waves'] += 1
        if pending:
            encoded = rules(pending)
            live_indices = [i for i,item in enumerate(encoded) if terminal_value(item) is None]
            predictions = dict(zip(live_indices,(yield [encoded[i] for i in live_indices]))) if live_indices else {}
            for i,(item,(kind,parent,index,path)) in enumerate(zip(encoded,descriptors)):
                end = terminal_value(item)
                priors,value = predictions[i] if end is None else ([],end)
                if item.get('mate_in_one') is not None:
                    value = 1.
                if kind=='initialize':
                    assert item['status']==parent.item['status'], 'Full and cheap terminal checks disagree'
                    if item.get('mate_in_one') is not None:
                        old_est = parent.estimate
                        parent.estimate = 1.
                        correct_backup(path, 1. - old_est)
                    parent.item=item
                    parent.priors=priors
                    parent.order=sorted(range(len(priors)),key=lambda j:(-priors[j],j))
                    parent.initialized=True
                    stats['policy_expansions']+=1
                    continue
                child = Node(item,priors,value)
                stats['value_only_leaves']+=int(item.get('value_only',False))
                parent.children[index] = child
                backup(path+[child],value)
    return stats


def policy_target(root):
    counts = [root.children[i].n if i in root.children else 0 for i in range(len(root.priors))]
    total = sum(counts)
    if total <= 0:
        raise RuntimeError('Search produced no policy visits')
    return [n/total for n in counts]


def select_move(policy, rng, temperature):
    if temperature <= 0:
        return max(range(len(policy)),key=lambda i:(policy[i],-i))
    weights = [p**(1/temperature) for p in policy]
    return rng.choices(range(len(weights)),weights=weights,k=1)[0]


def play(starts, rules, evaluator, simulations=64, max_plies=256, seed=42,
         noise=0.25, temperature_plies=24, progress=None, lazy=True):
    rng = random.Random(seed)
    encoded = rules([{'position':deepcopy(p)} for p in starts])
    live = [i for i,item in enumerate(encoded) if terminal_value(item) is None]
    predictions = dict(zip(live,evaluator([encoded[i] for i in live]))) if live else {}
    roots = [Node(item,predictions[i][0],1. if item.get('mate_in_one') is not None else predictions[i][1])
             if i in predictions else Node(item,[],terminal_value(item))
             for i,item in enumerate(encoded)]
    episodes, moves = [[] for _ in starts], [[] for _ in starts]
    maximum_depth = new_simulations = 0
    for ply in range(max_plies):
        active = [i for i,r in enumerate(roots) if terminal_value(r.item) is None]
        if not active:
            break
        stats = search_batch([roots[i] for i in active],rules,evaluator,simulations,rng,noise,lazy=lazy)
        maximum_depth = max(maximum_depth,stats['maximum_depth'])
        new_simulations += stats['new_simulations']
        for i in active:
            root = roots[i]
            policy = policy_target(root)
            episodes[i].append({'format':'relative-selfplay-v1','input':root.item['tensors'],
                'position':root.item['position'],'action_ids':[a['id'] for a in root.item['actions']],
                'moves':[a['mv'] for a in root.item['actions']], 'policy':policy,'value':None,
                'root_visits':root.n,'game':i,'ply':ply,'terminal':False})
            index = select_move(policy,rng,1. if ply < temperature_plies else 0.)
            moves[i].append(root.item['actions'][index]['mv'])
            roots[i] = root.children[index]
            # Release siblings/ancestors: each live tree owns only its retained subtree.
        if progress and ((ply+1)%8==0 or ply+1==max_plies):
            progress({'plies':ply+1,'active_games':sum(terminal_value(r.item) is None for r in roots),
                      'new_simulations':new_simulations})
    rows, games = [], []
    for i,root in enumerate(roots):
        status = root.item['status']
        complete = status['state'] != 'playing'
        if complete:
            for row in episodes[i]:
                row['value'] = 0. if status['winner'] is None else (
                    1. if status['winner'] == row['position']['turn'] else -1.)
            episodes[i].append({'format':'relative-selfplay-v1','input':root.item['tensors'],
                'position':root.item['position'],'action_ids':[],'moves':[],'policy':[],
                'value':terminal_value(root.item),'root_visits':root.n,'game':i,
                'ply':len(moves[i]),'terminal':True})
        rows.extend(episodes[i])
        games.append({'game':i,'start':starts[i],'moves':moves[i],
            'ending_position':root.item['position'],'status':status,
            'truncated':not complete,'plies':len(moves[i])})
    return rows,{'games':games,'samples':len(rows),'new_simulations':new_simulations,
                 'maximum_depth':maximum_depth,'completed':sum(not g['truncated'] for g in games),
                 'truncated':sum(g['truncated'] for g in games)}
