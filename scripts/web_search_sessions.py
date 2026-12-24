"""Owned, bounded web PUCT sessions. Called only under the service search lock."""
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
import json
import time
import uuid


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def owner_of(request):
    owner = request.get('owner')
    if owner is None:
        return None  # old clients retain stateless searches
    if not isinstance(owner, dict) or owner.get('role') not in ('analysis', 'white', 'black'):
        raise ValueError('Invalid search owner')
    values = tuple(owner.get(k) for k in ('client', 'game', 'role'))
    if any(not isinstance(v, str) or not v or len(v) > 160 for v in values):
        raise ValueError('Invalid search owner identity')
    return values


@dataclass
class Tree:
    owner: tuple | None
    signature: str
    pool: object
    position: dict
    base: dict | None
    moves: list
    seed: int
    device: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    generation: int = 0
    touched: float = field(default_factory=time.monotonic)
    estimated_bytes: int = 0
    analysis: dict | None = None
    reuse_reason: str | None = None


class Sessions:
    def __init__(self, max_bytes=512 << 20, entries=8, idle_seconds=600):
        self.max_bytes, self.max_entries, self.idle_seconds = max_bytes, entries, idle_seconds
        self.trees = OrderedDict()
        self.active_id = None

    def drop(self, tree):
        self.trees.pop(tree.id, None)
        if tree.id == self.active_id:
            self.active_id = None
        tree.pool.close()

    def clear(self, *, owner=None, device=None):
        found = [t for t in self.trees.values() if (owner is None or t.owner == owner)
                 and (device is None or t.device == device)]
        for tree in found:
            self.drop(tree)
        return len(found)

    def prune(self, protect=None):
        now = time.monotonic()
        for tree in list(self.trees.values()):
            if tree is not protect and now-tree.touched > self.idle_seconds:
                self.drop(tree)
        # The latest search root has its own allowance. Counting it against the
        # inactive cache would evict it just before the next fresh-visit request.
        active = protect or self.trees.get(self.active_id)
        while (len(self.trees) > self.max_entries or
               sum(t.estimated_bytes for t in self.trees.values() if t is not active) > self.max_bytes):
            old = next((t for t in self.trees.values() if t is not active), None)
            if old is None:
                break
            self.drop(old)

    def activate(self, tree):
        self.active_id = tree.id if tree.id in self.trees else None
        self.prune(protect=tree)

    def evict_inactive(self, active):
        for tree in list(self.trees.values()):
            if tree is not active:
                self.drop(tree)

    def lookup(self, tree_id, owner, generation):
        self.prune()
        tree = self.trees.get(tree_id)
        if tree is None or tree.owner != owner or tree.generation != generation:
            raise ValueError('Search tree expired or advanced; analyze the shown position again')
        tree.touched = time.monotonic()
        self.trees.move_to_end(tree.id)
        return tree

    def acquire(self, request, signature, device, factory, rules):
        owner = owner_of(request)
        position = request['position']
        self.prune()
        eligible = [t for t in self.trees.values() if t.owner == owner and t.signature == signature] if owner else []
        for tree in reversed(eligible):
            if tree.position == position:
                tree.touched = time.monotonic()
                self.trees.move_to_end(tree.id)
                tree.reuse_reason = None
                self.activate(tree)
                return tree
            if owner[-1] == 'analysis':
                continue  # separate exact-position LRU roots for navigation
            moves, base = request.get('moves', []), request.get('base')
            if base != tree.base or moves[:len(tree.moves)] != tree.moves or len(moves) <= len(tree.moves):
                continue
            # Validate the complete suffix before mutating the retained tree.
            path, current = [], tree.position
            for mv in moves[len(tree.moves):]:
                after = rules.request('play', position=current, mv=mv)['position']
                path.append(dict(before=current, mv=mv, after=after)); current = after
            if current != position:
                raise ValueError('Committed move prefix does not reach the requested position')
            reason = None
            for played in path:
                outcome = tree.pool.accept([played], reuse=True)[0]
                if not outcome['reused']:
                    reason = outcome['reset_reason']
            tree.position, tree.moves = deepcopy(position), deepcopy(moves)
            tree.reuse_reason = reason
            tree.generation += 1
            tree.analysis = None
            tree.touched = time.monotonic()
            self.trees.move_to_end(tree.id)
            self.activate(tree)
            return tree
        # An incompatible engine configuration must not leave several player
        # trees referencing the same owner indefinitely. Analysis retains positions.
        if owner:
            for old in list(self.trees.values()):
                if old.owner == owner and (old.signature != signature or owner[-1] != 'analysis'):
                    self.drop(old)
        tree = Tree(owner, signature, factory(), deepcopy(position), deepcopy(request.get('base')),
                    deepcopy(request.get('moves', [])), int(request.get('seed', 0)), device)
        tree.reuse_reason = 'new_or_expired_tree'
        if owner:
            self.trees[tree.id] = tree
        self.activate(tree)
        return tree
