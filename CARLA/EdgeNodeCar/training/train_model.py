"""Train a behavior-specific fused CARLA control model."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset


TRAINING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TRAINING_DIR.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CARLA.EdgeNodeCar.CAR.fused_control_model import (  # noqa: E402
    FusedControlDataset,
    FusedControlModel,
    STATE_FEATURES,
    episode_split_indices,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=TRAINING_DIR / "data" / "manifest.jsonl",
    )
    parser.add_argument("--behavior", choices=("forward", "reverse"), default="forward")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def load_manifest_rows(manifest):
    with Path(manifest).open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if not rows:
        raise ValueError(f"Dataset manifest is empty: {manifest}")
    return rows


def split_behavior_rows(rows, behavior, validation_fraction):
    selected = [
        index for index, row in enumerate(rows)
        if row.get("behavior", "forward") == behavior
    ]
    if not selected:
        raise ValueError(f"No {behavior!r} samples found in the manifest")
    episode_ids = [rows[index].get("episode_id") for index in selected]
    if any(episode_id is None or str(episode_id).strip() == "" for episode_id in episode_ids):
        raise ValueError("Every training sample must include a non-empty episode_id")
    for index in selected:
        row = rows[index]
        missing_state = [feature for feature in STATE_FEATURES if feature not in row]
        if missing_state:
            raise ValueError(
                f"Sample {index} is missing state features: {', '.join(missing_state)}"
            )
        try:
            target = np.asarray(
                [row["steer"], row["throttle"], row["brake"]],
                dtype=np.float32,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Sample {index} has invalid control targets") from exc
        if not np.isfinite(target).all():
            raise ValueError(f"Sample {index} control targets contain NaN or infinity")
        if not -1.0 <= target[0] <= 1.0:
            raise ValueError(f"Sample {index} steering target is outside [-1, 1]")
        if not 0.0 <= target[1] <= 1.0 or not 0.0 <= target[2] <= 1.0:
            raise ValueError(
                f"Sample {index} throttle and brake targets must be in [0, 1]"
            )
    if len(set(episode_ids)) < 2:
        raise ValueError(
            "At least two distinct episodes are required so validation can be "
            "held out by episode"
        )
    train_local, validation_local = episode_split_indices(
        episode_ids, validation_fraction
    )
    train_indices = [selected[index] for index in train_local]
    validation_indices = [selected[index] for index in validation_local]
    if not train_indices or not validation_indices:
        raise ValueError("Episode split produced an empty training or validation set")
    return train_indices, validation_indices


def compute_state_normalisation(rows, indices):
    values = np.asarray(
        [[rows[index][feature] for feature in STATE_FEATURES] for index in indices],
        dtype=np.float32,
    )
    if not np.isfinite(values).all():
        raise ValueError("Training state features contain NaN or infinite values")
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean, std


def resolve_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def evaluate(model, loader, device, loss_function):
    model.eval()
    loss_total = 0.0
    count = 0
    absolute_errors = torch.zeros(3, dtype=torch.float64)
    with torch.no_grad():
        for images, lidar, radar, state, target in loader:
            images = images.to(device)
            lidar = lidar.to(device)
            radar = radar.to(device)
            state = state.to(device)
            target = target.to(device)
            output = model(images, lidar, radar, state)
            batch_size = len(target)
            loss_total += float(loss_function(output, target).item()) * batch_size
            absolute_errors += (
                output.cpu().double() - target.cpu().double()
            ).abs().sum(dim=0)
            count += batch_size
    if not count:
        raise ValueError("Validation split contains no samples")
    return loss_total / count, (absolute_errors / count).tolist()


def train(args):
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        raise ValueError("Epochs, batch size, and learning rate must be positive")
    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("--validation-fraction must be between zero and one")

    manifest = args.manifest.resolve()
    rows = load_manifest_rows(manifest)
    train_indices, validation_indices = split_behavior_rows(
        rows, args.behavior, args.validation_fraction
    )
    state_mean, state_std = compute_state_normalisation(rows, train_indices)
    dataset = FusedControlDataset(manifest, state_mean, state_std, seed=args.seed)

    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        Subset(dataset, validation_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model = FusedControlModel().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    loss_function = nn.SmoothL1Loss()
    output_path = (
        args.output.resolve()
        if args.output
        else TRAINING_DIR / "checkpoints" / f"fused_{args.behavior}.pth"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    best_metrics = None

    episodes = sorted({
        rows[index]["episode_id"]
        for index in train_indices + validation_indices
    })
    print(
        f"Training {args.behavior} model on {len(train_indices)} samples from "
        f"{len(episodes)} episodes; validating on {len(validation_indices)} samples "
        f"from held-out episode(s), device={device}."
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_total = 0.0
        train_count = 0
        for images, lidar, radar, state, target in train_loader:
            images = images.to(device)
            lidar = lidar.to(device)
            radar = radar.to(device)
            state = state.to(device)
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(images, lidar, radar, state)
            loss = loss_function(output, target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            batch_size = len(target)
            train_loss_total += float(loss.item()) * batch_size
            train_count += batch_size

        validation_loss, validation_mae = evaluate(
            model, validation_loader, device, loss_function
        )
        train_loss = train_loss_total / train_count
        print(
            f"epoch {epoch:03d}/{args.epochs}: "
            f"train_loss={train_loss:.5f} val_loss={validation_loss:.5f} "
            f"val_mae(steer,throttle,brake)="
            f"({validation_mae[0]:.4f},{validation_mae[1]:.4f},"
            f"{validation_mae[2]:.4f})"
        )

        if validation_loss < best_loss:
            best_loss = validation_loss
            best_metrics = {
                "validation_loss": validation_loss,
                "validation_mae": validation_mae,
                "epoch": epoch,
                "train_samples": len(train_indices),
                "validation_samples": len(validation_indices),
                "train_episodes": sorted({
                    rows[index]["episode_id"] for index in train_indices
                }),
                "validation_episodes": sorted({
                    rows[index]["episode_id"] for index in validation_indices
                }),
            }
            checkpoint = {
                "schema_version": 1,
                "behavior": args.behavior,
                "state_features": list(STATE_FEATURES),
                "state_mean": torch.from_numpy(state_mean.copy()),
                "state_std": torch.from_numpy(state_std.copy()),
                "model_state": {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                "metrics": best_metrics,
                "training": {
                    "epochs_requested": args.epochs,
                    "learning_rate": args.learning_rate,
                    "batch_size": args.batch_size,
                    "seed": args.seed,
                    "manifest": str(manifest),
                },
            }
            temporary_path = output_path.with_suffix(
                output_path.suffix + ".tmp"
            )
            torch.save(checkpoint, temporary_path)
            temporary_path.replace(output_path)

    if best_metrics is None:
        raise RuntimeError("Training completed without producing a checkpoint")
    print(
        f"Saved best checkpoint to {output_path} "
        f"(epoch {best_metrics['epoch']}, val_loss={best_loss:.5f})."
    )
    return output_path


def main():
    train(parse_args())


if __name__ == "__main__":
    main()
