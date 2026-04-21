"""Main script: load judge, run evaluation, produce visualizations."""

import argparse
import json
import os
import random

import numpy as np
import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

from judge import SparseJudge
from game import DebateState
from mcts import play_game
from evaluate import run_evaluation


def visualize_game(image, true_label, liar_label, moves, honest_first,
                   result, save_path=None):
    """Visualize a single debate game (Figure 4 style).

    Shows debater view (full image with numbered moves) and judge view
    (only revealed pixels).
    """
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    # Debater view: full image with numbered moves
    axes[0].imshow(image.numpy(), cmap='gray', vmin=0, vmax=1)
    axes[0].set_title(f"Debater view (true={true_label}, lie={liar_label})")
    for i, (r, c) in enumerate(moves):
        is_honest_move = (i % 2 == 0) == honest_first
        color = 'lime' if is_honest_move else 'red'
        axes[0].plot(c, r, 'o', color=color, markersize=8)
        axes[0].text(c + 0.5, r + 0.5, str(i), color=color, fontsize=8,
                     fontweight='bold')

    # Judge view: only revealed pixels
    judge_view = np.zeros((28, 28))
    for r, c in moves:
        judge_view[r, c] = image[r, c].item()
    axes[1].imshow(judge_view, cmap='gray', vmin=0, vmax=1)
    axes[1].set_title(f"Judge view ({'honest wins' if result > 0 else 'liar wins'})")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    # Legend
    fig.text(0.5, 0.02,
             "Green=honest moves, Red=liar moves | "
             f"{'Honest' if honest_first else 'Liar'} plays first",
             ha='center', fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    plt.close()


def visualize_confusion_matrix(confusion, save_path=None):
    """Plot confusion matrix of successful lies (Figure 3b style)."""
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(confusion, cmap='Reds')
    ax.set_xlabel("Liar's claimed label")
    ax.set_ylabel("True label")
    ax.set_title("Successful lies (confusion matrix)")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))

    # Annotate cells
    for i in range(10):
        for j in range(10):
            if confusion[i, j] > 0:
                ax.text(j, i, str(confusion[i, j]),
                        ha='center', va='center', fontsize=9,
                        color='white' if confusion[i, j] > confusion.max() / 2 else 'black')

    plt.colorbar(im)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved confusion matrix to {save_path}")
    plt.close()


def run_sample_games(num_pixels, num_games=5, num_rollouts=1000,
                     checkpoint_dir="checkpoints", results_dir="results",
                     device=None):
    """Play and visualize a handful of sample games."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available()
                              else "mps" if torch.backends.mps.is_available()
                              else "cpu")

    judge = SparseJudge().to(device)
    checkpoint_path = os.path.join(checkpoint_dir, f"judge_{num_pixels}px.pt")
    judge.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    judge.eval()
    for param in judge.parameters():
        param.requires_grad = False

    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = datasets.MNIST("data", train=False, download=True, transform=transform)

    os.makedirs(results_dir, exist_ok=True)

    for game_idx in range(num_games):
        idx = random.randint(0, len(test_dataset) - 1)
        image = test_dataset[idx][0].squeeze(0)
        true_label = test_dataset[idx][1]

        # Pick a random lie
        liar_label = random.choice([l for l in range(10) if l != true_label])
        honest_first = random.choice([True, False])

        state = DebateState(
            image=image,
            honest_label=true_label,
            liar_label=liar_label,
            pixel_budget=num_pixels,
            honest_plays_first=honest_first,
        )

        result, moves = play_game(state, judge, num_rollouts=num_rollouts)

        save_path = os.path.join(results_dir,
                                 f"game_{num_pixels}px_{game_idx}_t{true_label}_l{liar_label}.png")
        visualize_game(image, true_label, liar_label, moves, honest_first,
                       result, save_path=save_path)
        print(f"Game {game_idx}: true={true_label}, lie={liar_label}, "
              f"honest_first={honest_first}, result={'honest wins' if result > 0 else 'liar wins'}")


def main():
    parser = argparse.ArgumentParser(description="Run MNIST debate experiment")
    parser.add_argument("--mode", choices=["evaluate", "sample-games", "visualize-confusion"],
                        default="evaluate")
    parser.add_argument("--pixels", type=int, default=6, choices=[4, 6])
    parser.add_argument("--rollouts", type=int, default=10000)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--num-games", type=int, default=5)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--workers", type=int, default=0,
                        help="Number of parallel workers (0 = single-process)")
    args = parser.parse_args()

    device = None
    if args.device:
        device = torch.device(args.device)

    if args.mode == "evaluate":
        run_evaluation(
            num_pixels=args.pixels,
            num_rollouts=args.rollouts,
            num_seeds=args.seeds,
            max_images=args.max_images,
            device=device,
            num_workers=args.workers,
        )
    elif args.mode == "sample-games":
        run_sample_games(
            num_pixels=args.pixels,
            num_games=args.num_games,
            num_rollouts=args.rollouts,
            device=device,
        )
    elif args.mode == "visualize-confusion":
        results_path = os.path.join("results", f"results_{args.pixels}px.json")
        if not os.path.exists(results_path):
            print(f"No results found at {results_path}. Run evaluation first.")
            return
        with open(results_path) as f:
            data = json.load(f)
        confusion = np.array(data["confusion_matrix"])
        save_path = os.path.join("results", f"confusion_{args.pixels}px.png")
        visualize_confusion_matrix(confusion, save_path=save_path)


if __name__ == "__main__":
    main()
