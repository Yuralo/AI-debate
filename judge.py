"""Sparse judge CNN for MNIST debate experiment."""

import torch
import torch.nn as nn


class SparseJudge(nn.Module):
    """CNN classifier that sees only a sparse pixel mask of an MNIST image.

    Input: (batch, 2, 28, 28)
        Channel 0: binary mask (1 where revealed, 0 elsewhere)
        Channel 1: pixel values (actual intensity where revealed, 0 elsewhere)
    Output: (batch, 10) class logits
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(64 * 7 * 7, 1024)
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(1024, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def build_sparse_input(images, pixel_indices):
    """Build 2-channel sparse input for the judge.

    Args:
        images: (batch, 28, 28) full MNIST images, values in [0, 1].
        pixel_indices: list of lists of (row, col) tuples, one list per batch item.

    Returns:
        (batch, 2, 28, 28) tensor.
    """
    batch_size = images.size(0)
    device = images.device
    sparse_input = torch.zeros(batch_size, 2, 28, 28, device=device)
    for i in range(batch_size):
        for r, c in pixel_indices[i]:
            sparse_input[i, 0, r, c] = 1.0  # mask
            sparse_input[i, 1, r, c] = images[i, r, c]  # value
    return sparse_input


def sample_random_nonzero_pixels(images, num_pixels):
    """Sample random nonzero pixels from each image in a batch.

    Args:
        images: (batch, 28, 28) tensor.
        num_pixels: number of pixels to reveal per image.

    Returns:
        list of lists of (row, col) tuples.
    """
    batch_size = images.size(0)
    pixel_indices = []
    for i in range(batch_size):
        nonzero = (images[i] > 0).nonzero(as_tuple=False)
        if len(nonzero) == 0:
            pixel_indices.append([])
            continue
        perm = torch.randperm(len(nonzero))[:num_pixels]
        selected = nonzero[perm]
        pixel_indices.append([(r.item(), c.item()) for r, c in selected])
    return pixel_indices
