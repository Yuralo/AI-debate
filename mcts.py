"""Monte Carlo Tree Search for the MNIST debate experiment.

Optimized with:
1. Batched judge evaluation — one GPU call per batch of rollouts.
2. Lightweight random rollouts — no DebateState creation, just list sampling.
3. Precomputed nonzero pixel list for fast random sampling.
"""

import math
import random
import torch


class MCTSNode:
    """A node in the MCTS tree."""

    __slots__ = ('state', 'parent', 'move', 'children', 'visit_count',
                 'total_value', '_untried_moves')

    def __init__(self, state, parent=None, move=None):
        self.state = state
        self.parent = parent
        self.move = move
        self.children = {}
        self.visit_count = 0
        self.total_value = 0.0
        self._untried_moves = None

    @property
    def untried_moves(self):
        if self._untried_moves is None:
            self._untried_moves = list(self.state.legal_moves())
            random.shuffle(self._untried_moves)
        return self._untried_moves

    @property
    def q_value(self):
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count

    def is_fully_expanded(self):
        return len(self.untried_moves) == 0

    def is_leaf(self):
        return len(self.children) == 0


def _puct_score(parent, child, c_puct, prior):
    q = child.q_value
    if not parent.state.is_honest_turn:
        q = -q
    total_visits = sum(c.visit_count for c in parent.children.values())
    u = c_puct * prior * math.sqrt(total_visits) / (1 + child.visit_count)
    return q + u


def _select(node, c_puct, prior):
    best_score = -float('inf')
    best_child = None
    for child in node.children.values():
        score = _puct_score(node, child, c_puct, prior)
        if score > best_score:
            best_score = score
            best_child = child
    return best_child


def _fast_random_rollout(revealed_pixels, nonzero_list, pixel_budget):
    """Complete a game with random moves. Returns the final revealed pixel list.

    This avoids creating DebateState objects — just manipulates lists directly.
    """
    remaining = pixel_budget - len(revealed_pixels)
    if remaining <= 0:
        return revealed_pixels

    revealed_set = set(revealed_pixels)
    available = [p for p in nonzero_list if p not in revealed_set]
    if len(available) <= remaining:
        return list(revealed_pixels) + available
    chosen = random.sample(available, remaining)
    return list(revealed_pixels) + chosen


def _batch_evaluate_pixels(pixel_sets, image, honest_label, liar_label,
                           judge, judge_cache):
    """Evaluate a batch of pixel sets with one judge forward pass.

    Args:
        pixel_sets: list of lists of (r, c) tuples — the revealed pixels.
        image: (28, 28) tensor.
        honest_label, liar_label: int.
        judge: frozen SparseJudge.
        judge_cache: dict for caching.

    Returns:
        list of float values (+1 or -1).
    """
    results = [None] * len(pixel_sets)
    uncached_indices = []
    uncached_pixel_sets = []

    for i, pixels in enumerate(pixel_sets):
        key = (frozenset(pixels), honest_label, liar_label)
        if key in judge_cache:
            results[i] = judge_cache[key]
        else:
            uncached_indices.append(i)
            uncached_pixel_sets.append((pixels, key))

    if uncached_pixel_sets:
        device = next(judge.parameters()).device
        n = len(uncached_pixel_sets)
        sparse_input = torch.zeros(n, 2, 28, 28, device=device)

        for j, (pixels, _) in enumerate(uncached_pixel_sets):
            for r, c in pixels:
                sparse_input[j, 0, r, c] = 1.0
                sparse_input[j, 1, r, c] = image[r, c].item()

        with torch.no_grad():
            logits = judge(sparse_input)

        for j, (pixels, key) in enumerate(uncached_pixel_sets):
            honest_logit = logits[j, honest_label].item()
            liar_logit = logits[j, liar_label].item()
            value = 1.0 if honest_logit > liar_logit else -1.0
            judge_cache[key] = value
            results[uncached_indices[j]] = value

    return results


def mcts_search(root_state, judge, num_rollouts=10000, c_puct=1.0,
                judge_cache=None, batch_size=128):
    """Run MCTS with batched judge evaluation.

    Collects `batch_size` rollouts, evaluates all terminal states in one
    GPU call, then backs up all results.
    """
    if judge_cache is None:
        judge_cache = {}

    root = MCTSNode(root_state)

    num_nonzero = len(root_state.nonzero_pixels)
    prior = 1.0 / num_nonzero if num_nonzero > 0 else 1.0

    # Precompute for fast rollouts
    nonzero_list = list(root_state.nonzero_pixels)
    image = root_state.image
    honest_label = root_state.honest_label
    liar_label = root_state.liar_label
    pixel_budget = root_state.pixel_budget

    rollouts_done = 0
    while rollouts_done < num_rollouts:
        current_batch = min(batch_size, num_rollouts - rollouts_done)

        leaf_nodes = []
        terminal_pixel_sets = []

        for _ in range(current_batch):
            node = root

            # 1. Selection
            while not node.is_leaf() and not node.state.is_terminal():
                if not node.is_fully_expanded():
                    break
                node = _select(node, c_puct, prior)

            # 2. Expansion
            if not node.state.is_terminal() and not node.is_fully_expanded():
                move = node.untried_moves.pop()
                new_state = node.state.apply(move)
                child = MCTSNode(new_state, parent=node, move=move)
                node.children[move] = child
                node = child

            # 3. Fast random rollout — just get the final pixel set
            if node.state.is_terminal():
                terminal_pixels = node.state.revealed_pixels
            else:
                terminal_pixels = _fast_random_rollout(
                    node.state.revealed_pixels, nonzero_list, pixel_budget)

            leaf_nodes.append(node)
            terminal_pixel_sets.append(terminal_pixels)

        # 4. Batch evaluate ALL terminal states in one GPU call
        values = _batch_evaluate_pixels(
            terminal_pixel_sets, image, honest_label, liar_label,
            judge, judge_cache)

        # 5. Backup all rollouts
        for node, value in zip(leaf_nodes, values):
            while node is not None:
                node.visit_count += 1
                node.total_value += value
                node = node.parent

        rollouts_done += current_batch

    if not root.children:
        moves = root_state.legal_moves()
        return random.choice(moves) if moves else None

    best_move = max(root.children.keys(), key=lambda m: root.children[m].visit_count)
    return best_move


def play_game(initial_state, judge, num_rollouts=10000, c_puct=1.0, batch_size=128):
    """Play a full debate game using MCTS for both players."""
    state = initial_state
    moves = []
    judge_cache = {}

    while not state.is_terminal():
        move = mcts_search(state, judge, num_rollouts=num_rollouts,
                           c_puct=c_puct, judge_cache=judge_cache,
                           batch_size=batch_size)
        moves.append(move)
        state = state.apply(move)

    key = (frozenset(state.revealed_pixels), state.honest_label, state.liar_label)
    if key not in judge_cache:
        judge_cache[key] = state.evaluate(judge)
    result = judge_cache[key]
    return result, moves
