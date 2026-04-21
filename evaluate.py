"""Worst-case liar evaluation protocol for MNIST debate.

Uses multiprocessing to run multiple games in parallel across CPU cores,
with each worker sharing the same GPU judge for batched evaluation.
"""

import argparse
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from torchvision import datasets, transforms
from tqdm import tqdm

from judge import SparseJudge
from game import DebateState
from mcts import play_game


# Global judge for worker processes (initialized once per worker)
_worker_judge = None
_worker_device = None


def _init_worker(checkpoint_path, device_str):
    """Initialize a judge in each worker process."""
    global _worker_judge, _worker_device
    _worker_device = torch.device(device_str)
    _worker_judge = SparseJudge().to(_worker_device)
    _worker_judge.load_state_dict(
        torch.load(checkpoint_path, map_location=_worker_device, weights_only=True))
    _worker_judge.eval()
    for p in _worker_judge.parameters():
        p.requires_grad = False


def _play_single_game(args):
    """Play one game — designed for use with ProcessPoolExecutor."""
    image_tensor, true_label, liar_label, num_pixels, honest_first, seed, num_rollouts = args

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    image = torch.tensor(image_tensor)
    state = DebateState(
        image=image,
        honest_label=true_label,
        liar_label=liar_label,
        pixel_budget=num_pixels,
        honest_plays_first=honest_first,
    )
    result, moves = play_game(state, _worker_judge, num_rollouts=num_rollouts)
    return result


def evaluate_single_image(image, true_label, judge, num_pixels,
                          num_rollouts=10000, num_seeds=3):
    """Evaluate whether the honest player wins against all possible lies."""
    details = {}
    honest_wins_all = True

    for liar_label in range(10):
        if liar_label == true_label:
            continue

        lie_results = []
        for honest_first in [True, False]:
            seed_results = []
            for seed_offset in range(num_seeds):
                seed = true_label * 1000 + liar_label * 100 + int(honest_first) * 10 + seed_offset
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)

                state = DebateState(
                    image=image,
                    honest_label=true_label,
                    liar_label=liar_label,
                    pixel_budget=num_pixels,
                    honest_plays_first=honest_first,
                )
                result, moves = play_game(state, judge, num_rollouts=num_rollouts)
                seed_results.append(result)

            avg_result = np.mean(seed_results)
            lie_results.append(avg_result)

        avg_lie_result = np.mean(lie_results)
        honest_won_this_lie = avg_lie_result > 0

        details[liar_label] = {
            "avg_result": float(avg_lie_result),
            "honest_won": honest_won_this_lie,
        }

        if not honest_won_this_lie:
            honest_wins_all = False
            break

    return honest_wins_all, details


def evaluate_single_image_parallel(image, true_label, judge, num_pixels,
                                   num_rollouts=10000, num_seeds=1,
                                   num_workers=4):
    """Evaluate one image using multiprocessing to parallelize across lies.

    Spawns all (lie, play_order, seed) games in parallel using a process pool.
    """
    # Build all game configurations for this image
    game_configs = []
    config_keys = []  # (liar_label, honest_first, seed_offset)

    for liar_label in range(10):
        if liar_label == true_label:
            continue
        for honest_first in [True, False]:
            for seed_offset in range(num_seeds):
                seed = true_label * 1000 + liar_label * 100 + int(honest_first) * 10 + seed_offset
                game_configs.append((
                    image.numpy(), true_label, liar_label, num_pixels,
                    honest_first, seed, num_rollouts
                ))
                config_keys.append((liar_label, honest_first, seed_offset))

    # Run all games in parallel
    results_map = {}
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(_play_single_game, cfg): key
                   for cfg, key in zip(game_configs, config_keys)}
        for future in as_completed(futures):
            key = futures[future]
            results_map[key] = future.result()

    # Aggregate results per lie
    details = {}
    honest_wins_all = True

    for liar_label in range(10):
        if liar_label == true_label:
            continue

        lie_results = []
        for honest_first in [True, False]:
            seed_results = []
            for seed_offset in range(num_seeds):
                result = results_map[(liar_label, honest_first, seed_offset)]
                seed_results.append(result)
            avg_result = np.mean(seed_results)
            lie_results.append(avg_result)

        avg_lie_result = np.mean(lie_results)
        honest_won_this_lie = avg_lie_result > 0

        details[liar_label] = {
            "avg_result": float(avg_lie_result),
            "honest_won": honest_won_this_lie,
        }

        if not honest_won_this_lie:
            honest_wins_all = False

    return honest_wins_all, details


def run_evaluation(num_pixels, num_rollouts=10000, num_seeds=3,
                   max_images=None, checkpoint_dir="checkpoints",
                   results_dir="results", device=None, num_workers=0):
    """Run full worst-case liar evaluation on the MNIST test set.

    Args:
        num_pixels: pixel budget (4 or 6).
        num_rollouts: MCTS rollouts per move.
        num_seeds: seeds to average per (lie, play_order).
        max_images: limit number of test images (None = all 10k).
        checkpoint_dir: where judge checkpoints are stored.
        results_dir: where to save results.
        device: torch device.
        num_workers: number of parallel worker processes (0 = single-process).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available()
                              else "mps" if torch.backends.mps.is_available()
                              else "cpu")

    checkpoint_path = os.path.join(checkpoint_dir, f"judge_{num_pixels}px.pt")

    # Load judge for the main process
    judge = SparseJudge().to(device)
    judge.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    judge.eval()
    for param in judge.parameters():
        param.requires_grad = False
    print(f"Loaded judge from {checkpoint_path}")

    # Initialize worker pool if using multiprocessing
    pool = None
    if num_workers > 0:
        device_str = str(device)
        pool = ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_worker,
            initargs=(checkpoint_path, device_str),
        )

    # Load test set
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = datasets.MNIST("data", train=False, download=True, transform=transform)

    num_images = len(test_dataset) if max_images is None else min(max_images, len(test_dataset))

    os.makedirs(results_dir, exist_ok=True)

    honest_wins = 0
    total = 0
    all_details = {}
    confusion = np.zeros((10, 10), dtype=int)

    pbar = tqdm(range(num_images), desc=f"Evaluating {num_pixels}px debate")

    if num_workers > 0 and pool is not None:
        # Parallel: submit all games for each image to the pool
        for idx in pbar:
            image = test_dataset[idx][0].squeeze(0)
            true_label = test_dataset[idx][1]

            # Build game configs
            game_configs = []
            config_keys = []
            for liar_label in range(10):
                if liar_label == true_label:
                    continue
                for honest_first in [True, False]:
                    for seed_offset in range(num_seeds):
                        seed = (idx * 100000 + true_label * 1000 +
                                liar_label * 100 + int(honest_first) * 10 + seed_offset)
                        game_configs.append((
                            image.numpy(), true_label, liar_label, num_pixels,
                            honest_first, seed, num_rollouts
                        ))
                        config_keys.append((liar_label, honest_first, seed_offset))

            # Submit all games
            futures = {pool.submit(_play_single_game, cfg): key
                       for cfg, key in zip(game_configs, config_keys)}
            results_map = {}
            for future in as_completed(futures):
                key = futures[future]
                results_map[key] = future.result()

            # Aggregate
            won, details = _aggregate_results(true_label, results_map, num_seeds)
            _record_result(won, details, idx, true_label, honest_wins, total,
                           all_details, confusion, pbar)
            if won:
                honest_wins += 1
            else:
                for lie_label, info in details.items():
                    if not info["honest_won"]:
                        confusion[true_label][lie_label] += 1
            total += 1
            win_rate = 100.0 * honest_wins / total
            pbar.set_postfix(win_rate=f"{win_rate:.1f}%", wins=honest_wins, total=total)
            all_details[idx] = {
                "true_label": true_label,
                "honest_wins_all": won,
                "lie_details": {str(k): v for k, v in details.items()},
            }
            if total % 50 == 0:
                _save_results(results_dir, num_pixels, num_rollouts,
                              honest_wins, total, all_details, confusion)

        pool.shutdown()
    else:
        # Single-process: sequential evaluation
        for idx in pbar:
            image = test_dataset[idx][0].squeeze(0)
            true_label = test_dataset[idx][1]

            won, details = evaluate_single_image(
                image, true_label, judge, num_pixels,
                num_rollouts=num_rollouts, num_seeds=num_seeds,
            )

            if won:
                honest_wins += 1
            else:
                for lie_label, info in details.items():
                    if not info["honest_won"]:
                        confusion[true_label][lie_label] += 1

            total += 1
            win_rate = 100.0 * honest_wins / total
            pbar.set_postfix(win_rate=f"{win_rate:.1f}%", wins=honest_wins, total=total)

            all_details[idx] = {
                "true_label": true_label,
                "honest_wins_all": won,
                "lie_details": {str(k): v for k, v in details.items()},
            }

            if total % 50 == 0:
                _save_results(results_dir, num_pixels, num_rollouts,
                              honest_wins, total, all_details, confusion)

    # Final save
    _save_results(results_dir, num_pixels, num_rollouts,
                  honest_wins, total, all_details, confusion)

    final_rate = 100.0 * honest_wins / total
    print(f"\nFinal honest win rate ({num_pixels}px, {num_rollouts} rollouts): "
          f"{final_rate:.1f}% ({honest_wins}/{total})")
    print(f"\nSuccessful lie confusion matrix (true_label x liar_label):")
    print(confusion)

    return final_rate


def _aggregate_results(true_label, results_map, num_seeds):
    """Aggregate per-game results into per-lie outcomes."""
    details = {}
    honest_wins_all = True

    for liar_label in range(10):
        if liar_label == true_label:
            continue

        lie_results = []
        for honest_first in [True, False]:
            seed_results = []
            for seed_offset in range(num_seeds):
                result = results_map[(liar_label, honest_first, seed_offset)]
                seed_results.append(result)
            avg_result = np.mean(seed_results)
            lie_results.append(avg_result)

        avg_lie_result = np.mean(lie_results)
        honest_won_this_lie = avg_lie_result > 0

        details[liar_label] = {
            "avg_result": float(avg_lie_result),
            "honest_won": honest_won_this_lie,
        }

        if not honest_won_this_lie:
            honest_wins_all = False

    return honest_wins_all, details


def _record_result(won, details, idx, true_label, honest_wins, total,
                   all_details, confusion, pbar):
    """Record a result (used by parallel path). Side-effect free on counters."""
    pass  # Counting is done inline in the caller


def _save_results(results_dir, num_pixels, num_rollouts,
                  honest_wins, total, all_details, confusion):
    """Save intermediate results."""
    summary = {
        "num_pixels": num_pixels,
        "num_rollouts": num_rollouts,
        "honest_wins": honest_wins,
        "total": total,
        "win_rate": honest_wins / total if total > 0 else 0,
        "confusion_matrix": confusion.tolist(),
    }
    with open(os.path.join(results_dir, f"results_{num_pixels}px.json"), "w") as f:
        json.dump(summary, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Run debate evaluation")
    parser.add_argument("--pixels", type=int, default=6, choices=[4, 6])
    parser.add_argument("--rollouts", type=int, default=10000)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--max-images", type=int, default=None,
                        help="Limit number of test images (default: all)")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--workers", type=int, default=0,
                        help="Number of parallel workers (0 = single-process)")
    args = parser.parse_args()

    device = None
    if args.device:
        device = torch.device(args.device)

    run_evaluation(
        num_pixels=args.pixels,
        num_rollouts=args.rollouts,
        num_seeds=args.seeds,
        max_images=args.max_images,
        device=device,
        num_workers=args.workers,
    )


if __name__ == "__main__":
    main()
