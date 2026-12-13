"""Train an RGB steering regression model on dataset/CarlaSteeringForAV."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = REPO_ROOT / "dataset" / "CarlaSteeringForAV" / "Data"
DEFAULT_OUTPUT = (
    REPO_ROOT / "dataset" / "CarlaSteeringForAV" / "model" / "carla_steering_best.pth"
)
FRAME_INDEX_RE = re.compile(r"(\d+)$")


class SteeringImageNet(nn.Module):
    """Compact PilotNet-inspired CNN for 220x220 RGB steering regression."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 36, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(36, 48, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.regressor = nn.Sequential(
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(128, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.regressor(self.features(images)).squeeze(-1)


class CarlaSteeringDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, float]], image_size: int = 220):
        self.samples = samples
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, steer = self.samples[index]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if image.shape[0] != self.image_size or image.shape[1] != self.image_size:
            image = cv2.resize(
                image,
                (self.image_size, self.image_size),
                interpolation=cv2.INTER_AREA,
            )
        tensor = torch.from_numpy(
            image.astype(np.float32).transpose(2, 0, 1) / 255.0
        )
        return tensor, torch.tensor(steer, dtype=torch.float32)


def load_samples(data_dir: Path) -> list[tuple[int, Path, float]]:
    steers = np.loadtxt(data_dir / "SteerValues" / "steer_values.txt", dtype=np.float32)
    images_dir = data_dir / "Images"
    samples: list[tuple[int, Path, float]] = []
    for image_path in sorted(images_dir.glob("*.png")):
        match = FRAME_INDEX_RE.search(image_path.stem)
        if match is None:
            continue
        frame_idx = int(match.group(1))
        if 0 <= frame_idx < len(steers):
            samples.append((frame_idx, image_path, float(steers[frame_idx])))
    if len(samples) < 10:
        raise ValueError(f"Too few matched samples found in {data_dir}: {len(samples)}")
    samples.sort(key=lambda item: item[0])
    return samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--image-size", type=int, default=220)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device_name = (
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    device = torch.device(device_name)
    all_samples = load_samples(args.data_dir)
    split = int(len(all_samples) * (1.0 - args.val_fraction))
    train_samples = [(p, s) for _, p, s in all_samples[:split]]
    val_samples = [(p, s) for _, p, s in all_samples[split:]]

    train_loader = DataLoader(
        CarlaSteeringDataset(train_samples, args.image_size),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        CarlaSteeringDataset(val_samples, args.image_size),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = SteeringImageNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.SmoothL1Loss(beta=0.05)

    best_val_mae = float("inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"[train] Device={device_name}, train={len(train_samples)}, "
        f"val={len(val_samples)}, epochs={args.epochs}",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            preds = model(images)
            loss = criterion(preds, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(targets)
        train_loss /= len(train_samples)

        model.eval()
        abs_err = 0.0
        sq_err = 0.0
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                targets = targets.to(device)
                preds = model(images)
                diff = preds - targets
                abs_err += diff.abs().sum().item()
                sq_err += (diff * diff).sum().item()
        val_mae = abs_err / len(val_samples)
        val_rmse = (sq_err / len(val_samples)) ** 0.5
        print(
            f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.5f} | "
            f"val_mae={val_mae:.5f} | val_rmse={val_rmse:.5f}",
            flush=True,
        )
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "image_size": args.image_size,
                    "val_mae": val_mae,
                    "val_rmse": val_rmse,
                    "train_samples": len(train_samples),
                    "val_samples": len(val_samples),
                },
                args.output,
            )

    print(f"[train] Best val_mae={best_val_mae:.5f} saved to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
