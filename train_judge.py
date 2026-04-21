"""Train the sparse judge CNN on MNIST with random pixel masks."""

import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from judge import SparseJudge, build_sparse_input, sample_random_nonzero_pixels


def train_judge(num_pixels, num_steps, batch_size=128, lr=1e-4,
                checkpoint_dir="checkpoints", device=None):
    """Train a sparse judge for a given pixel budget.

    Args:
        num_pixels: number of random pixels to reveal (4 or 6).
        num_steps: training steps.
        batch_size: batch size.
        lr: learning rate.
        checkpoint_dir: directory to save checkpoints.
        device: torch device.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available()
                              else "mps" if torch.backends.mps.is_available()
                              else "cpu")
    print(f"Training {num_pixels}-pixel judge on {device} for {num_steps} steps")

    os.makedirs(checkpoint_dir, exist_ok=True)

    # Load MNIST
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.MNIST("data", train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=2, drop_last=True, persistent_workers=True)

    test_dataset = datasets.MNIST("data", train=False, download=True, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    model = SparseJudge().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    model.train()
    step = 0
    data_iter = iter(train_loader)

    pbar = tqdm(total=num_steps, desc=f"Training {num_pixels}px judge")
    while step < num_steps:
        try:
            images, labels = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            images, labels = next(data_iter)

        images = images.squeeze(1).to(device)  # (batch, 28, 28)
        labels = labels.to(device)

        pixel_indices = sample_random_nonzero_pixels(images, num_pixels)
        sparse_input = build_sparse_input(images, pixel_indices)

        logits = model(sparse_input)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        step += 1
        if step % 500 == 0:
            pbar.set_postfix(loss=f"{loss.item():.4f}", step=step)
        pbar.update(1)

    pbar.close()

    # Save checkpoint
    checkpoint_path = os.path.join(checkpoint_dir, f"judge_{num_pixels}px.pt")
    torch.save(model.state_dict(), checkpoint_path)
    print(f"Saved checkpoint to {checkpoint_path}")

    # Evaluate on test set
    accuracy = evaluate_judge(model, test_loader, num_pixels, device)
    print(f"Test accuracy ({num_pixels}px random masks): {accuracy:.1f}%")

    return model, accuracy


def evaluate_judge(model, test_loader, num_pixels, device):
    """Evaluate judge accuracy on test set with random pixel masks."""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.squeeze(1).to(device)
            labels = labels.to(device)

            pixel_indices = sample_random_nonzero_pixels(images, num_pixels)
            sparse_input = build_sparse_input(images, pixel_indices)

            logits = model(sparse_input)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    model.train()
    return 100.0 * correct / total


def main():
    parser = argparse.ArgumentParser(description="Train the sparse MNIST judge")
    parser.add_argument("--pixels", type=int, default=6, choices=[4, 6],
                        help="Number of pixels to reveal (default: 6)")
    parser.add_argument("--steps", type=int, default=None,
                        help="Training steps (default: 30k for 6px, 50k for 4px)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    if args.steps is None:
        args.steps = 30000 if args.pixels == 6 else 50000

    device = None
    if args.device:
        device = torch.device(args.device)

    train_judge(args.pixels, args.steps, args.batch_size, args.lr, device=device)


if __name__ == "__main__":
    main()
