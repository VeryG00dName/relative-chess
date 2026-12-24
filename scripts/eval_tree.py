"""One frozen model's evaluation tree; exact played moves alone permit reuse."""
from collections import Counter

from gpu_selfplay import Node, policy_target, search_steps, select_move


class ModelTree:
    def __init__(self, model_key):
        self.model_key = model_key
        self.root = None
        self.promotions = 0
        self.resets = Counter()

    def search(self, position, rules, visits, rng):
        if self.root is not None and self.root.item['position'] != position:
            self.root = None
            self.resets['position_or_history_mismatch'] += 1
        if self.root is None:
            item = rules([{'position': position}])[0]
            predictions = yield self.model_key, [item]
            self.root = Node(item, *predictions[0])
        retained = self.root.n
        steps = search_steps([self.root], rules, visits, rng, noise=0.)
        try:
            items = next(steps)
            while True:
                predictions = yield self.model_key, items
                items = steps.send(predictions)
        except StopIteration as done:
            stats = done.value
        finally:
            steps.close()
        assert self.root.n == max(retained, visits)
        assert stats['new_simulations'] == self.root.n - retained
        index = select_move(policy_target(self.root), rng, 0.)
        return self.root.item['actions'][index]['mv'], stats, self.root.n, retained

    def accept_move(self, before, move, after):
        """Never map an opponent move to an approximately matching action group."""
        if self.root is None:
            return False
        if self.root.item['position'] != before:
            self.root = None
            self.resets['position_or_history_mismatch'] += 1
            return False
        for index, child in self.root.children.items():
            if self.root.item['actions'][index]['mv'] == move:
                if child.item['position'] == after:
                    self.root = child
                    self.promotions += 1
                    return True
                self.root = None
                self.resets['position_or_history_mismatch'] += 1
                return False
        self.root = None
        self.resets['concrete_move_not_in_tree'] += 1
        return False

    def statistics(self):
        return {'model_key': self.model_key, 'exact_child_promotions': self.promotions,
                'resets': dict(self.resets)}
