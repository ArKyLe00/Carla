"""Master CLI for collecting CARLA demonstrations and training control models."""

import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys


TRAINING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TRAINING_DIR.parents[2]
COLLECTOR = TRAINING_DIR / "collect_data.py"
TRAINER = TRAINING_DIR / "train_model.py"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "train", "all"))
    parser.add_argument("--behavior", choices=("forward", "reverse"), default="forward")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--dataset-dir", type=Path, default=TRAINING_DIR / "data")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--town", default="Town04")
    parser.add_argument("--spawn-index", type=int, default=0)
    parser.add_argument(
        "--control-mode",
        choices=("autopilot", "manual"),
        default="autopilot",
    )
    parser.add_argument("--tm-port", type=int, default=8000)
    parser.add_argument("--fixed-delta", type=float, default=0.05)
    parser.add_argument("--sample-every", type=int, default=5)
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument("--max-speed-kmh", type=float, default=15.0)
    parser.add_argument("--min-rear-clearance-m", type=float, default=4.0)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def run_collection(args):
    if args.episodes < 1:
        raise ValueError("--episodes must be at least one")
    dataset_dir = args.dataset_dir.resolve()
    dataset_dir.mkdir(parents=True, exist_ok=True)
    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for index in range(args.episodes):
        episode_id = f"episode_{batch_id}_{index + 1:02d}"
        command = [
            sys.executable,
            str(COLLECTOR),
            "--host", args.host,
            "--port", str(args.port),
            "--town", args.town,
            "--spawn-index", str(args.spawn_index + index),
            "--behavior", args.behavior,
            "--control-mode", args.control_mode,
            "--tm-port", str(args.tm_port),
            "--output-dir", str(dataset_dir),
            "--episode-id", episode_id,
            "--fixed-delta", str(args.fixed_delta),
            "--sample-every", str(args.sample_every),
            "--max-seconds", str(args.max_seconds),
            "--max-speed-kmh", str(args.max_speed_kmh),
            "--min-rear-clearance-m", str(args.min_rear_clearance_m),
        ]
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def run_training(args):
    dataset_dir = args.dataset_dir.resolve()
    output = args.checkpoint or (
        TRAINING_DIR / "checkpoints" / f"fused_{args.behavior}.pth"
    )
    command = [
        sys.executable,
        str(TRAINER),
        "--manifest", str(dataset_dir / "manifest.jsonl"),
        "--behavior", args.behavior,
        "--output", str(output.resolve()),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--learning-rate", str(args.learning_rate),
        "--validation-fraction", str(args.validation_fraction),
        "--device", args.device,
        "--seed", str(args.seed),
    ]
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main():
    args = parse_args()
    if args.action in ("collect", "all"):
        run_collection(args)
    if args.action in ("train", "all"):
        run_training(args)


if __name__ == "__main__":
    main()
