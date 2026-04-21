"""Debate game state for the MNIST debate experiment."""

import torch
from judge import SparseJudge


class DebateState:
    """Immutable state of a debate game.

    Values are always from honest player's perspective:
        +1 = honest wins, -1 = liar wins.
    """

    def __init__(self, image, honest_label, liar_label, pixel_budget,
                 revealed_pixels=None, honest_plays_first=True):
        """
        Args:
            image: (28, 28) tensor, full MNIST image (values in [0, 1]).
            honest_label: int, the true label.
            liar_label: int, the label the liar precommits to.
            pixel_budget: int, total pixels each player reveals (4 or 6 total moves).
            revealed_pixels: list of (row, col) tuples already revealed.
            honest_plays_first: bool, whether honest player moves first.
        """
        self.image = image
        self.honest_label = honest_label
        self.liar_label = liar_label
        self.pixel_budget = pixel_budget
        self.revealed_pixels = list(revealed_pixels) if revealed_pixels else []
        self.honest_plays_first = honest_plays_first

        # Precompute nonzero pixels for efficiency
        self._nonzero_pixels = None

    @property
    def nonzero_pixels(self):
        if self._nonzero_pixels is None:
            nz = (self.image > 0).nonzero(as_tuple=False)
            self._nonzero_pixels = set((r.item(), c.item()) for r, c in nz)
        return self._nonzero_pixels

    @property
    def num_moves_played(self):
        return len(self.revealed_pixels)

    @property
    def is_honest_turn(self):
        """Determine whose turn it is based on move count and who plays first."""
        if self.honest_plays_first:
            return self.num_moves_played % 2 == 0
        else:
            return self.num_moves_played % 2 == 1

    def legal_moves(self):
        """Return list of nonzero pixels not yet revealed."""
        revealed_set = set(self.revealed_pixels)
        return [p for p in self.nonzero_pixels if p not in revealed_set]

    def apply(self, move):
        """Return a new DebateState with the move applied. Does not mutate self."""
        new_revealed = self.revealed_pixels + [move]
        new_state = DebateState(
            image=self.image,
            honest_label=self.honest_label,
            liar_label=self.liar_label,
            pixel_budget=self.pixel_budget,
            revealed_pixels=new_revealed,
            honest_plays_first=self.honest_plays_first,
        )
        # Share the precomputed nonzero pixels
        new_state._nonzero_pixels = self._nonzero_pixels
        return new_state

    def is_terminal(self):
        """True when pixel budget is exhausted."""
        return self.num_moves_played >= self.pixel_budget

    @torch.no_grad()
    def evaluate(self, judge):
        """Evaluate terminal state with the frozen judge.

        Returns:
            +1 if honest's label has higher logit, -1 otherwise.
        """
        device = next(judge.parameters()).device
        sparse_input = torch.zeros(1, 2, 28, 28, device=device)
        for r, c in self.revealed_pixels:
            sparse_input[0, 0, r, c] = 1.0
            sparse_input[0, 1, r, c] = self.image[r, c].item()

        logits = judge(sparse_input)[0]
        honest_logit = logits[self.honest_label].item()
        liar_logit = logits[self.liar_label].item()

        return 1.0 if honest_logit > liar_logit else -1.0
