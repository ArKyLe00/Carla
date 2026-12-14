"""Interactively select a CARLA map, collect demonstrations, and train a model."""

import argparse
from datetime import datetime
from pathlib import Path
import math
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
TRAINING_DIR = PROJECT_ROOT / "CARLA" / "EdgeNodeCar" / "training"
MASTER_SCRIPT = TRAINING_DIR / "master.py"
TRAIN_YOLO_SCRIPT = TRAINING_DIR / "train_yolo.py"
TRAIN_CARLA_STEERING_SCRIPT = TRAINING_DIR / "train_carla_steering.py"
TRAIN_MODEL_SCRIPT = TRAINING_DIR / "train_model.py"


def map_basename(name):
    parts = str(name).replace("\\", "/").rstrip("/").split("/")
    if not parts or not parts[-1]:
        raise ValueError(f"Invalid CARLA map name: {name!r}")
    return parts[-1]


def available_maps(client):
    maps = {}
    for name in client.get_available_maps():
        town = map_basename(name)
        if town.casefold() != "annotationcolorlandscape":
            maps[town.casefold()] = town
    return sorted(maps.values(), key=str.casefold)


def choose_option(prompt, options, default=0):
    print(prompt)
    for index, (_, label) in enumerate(options, start=1):
        print(f"  {index}. {label}")
    while True:
        response = input(f"Select [{default + 1}]: ").strip()
        if not response:
            return options[default][0]
        try:
            selected = int(response) - 1
        except ValueError:
            selected = -1
        if 0 <= selected < len(options):
            return options[selected][0]
        print(f"Enter a number from 1 to {len(options)}.")


def choose_map(client):
    maps = available_maps(client)
    if not maps:
        raise RuntimeError("CARLA did not report any selectable maps.")
    print("Available CARLA maps:")
    for index, name in enumerate(maps, start=1):
        print(f"  {index}. {name}")
    while True:
        response = input("Select map number: ").strip()
        try:
            selected = int(response) - 1
        except ValueError:
            selected = -1
        if 0 <= selected < len(maps):
            break
        print(f"Enter a number from 1 to {len(maps)}.")

    requested_map = maps[selected]
    print(f"Loading {requested_map} in CARLA...")
    world = client.load_world(requested_map)
    loaded_map = map_basename(world.get_map().name)
    if loaded_map.casefold() != requested_map.casefold():
        raise RuntimeError(
            f"CARLA loaded {loaded_map!r}, not the selected map {requested_map!r}."
        )
    print(f"Loaded {loaded_map}.")
    return loaded_map


def prompt_int(prompt, default, minimum=1):
    while True:
        response = input(f"{prompt} [{default}]: ").strip()
        if not response:
            return default
        try:
            value = int(response)
        except ValueError:
            value = minimum - 1
        if value >= minimum:
            return value
        print(f"Enter a whole number greater than or equal to {minimum}.")


def prompt_positive_float(prompt, default):
    while True:
        response = input(f"{prompt} [{default}]: ").strip()
        if not response:
            return default
        try:
            value = float(response)
        except ValueError:
            value = 0.0
        if math.isfinite(value) and value > 0:
            return value
        print("Enter a positive number.")


def prompt_path(prompt, default):
    response = input(f"{prompt} [{default}]: ").strip()
    path = Path(response).expanduser() if response else default
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def build_master_command(
    action,
    behavior,
    map_name,
    dataset_dir,
    checkpoint,
    host,
    port,
    episodes,
    spawn_index,
    control_mode,
    max_seconds,
    epochs,
    batch_size,
    device,
):
    command = [
        sys.executable,
        str(MASTER_SCRIPT),
        action,
        "--behavior",
        behavior,
        "--town",
        map_name,
        "--dataset-dir",
        str(dataset_dir),
        "--host",
        host,
        "--port",
        str(port),
    ]
    if action in ("collect", "all"):
        if behavior == "reverse" and control_mode != "manual":
            raise ValueError("Reverse collection requires manual controls.")
        command.extend(
            [
                "--episodes",
                str(episodes),
                "--spawn-index",
                str(spawn_index),
                "--control-mode",
                control_mode,
                "--fixed-delta",
                "0.1",
                "--sample-every",
                "2",
                "--max-seconds",
                str(max_seconds),
            ]
        )
    if action in ("train", "all"):
        if checkpoint is None:
            raise ValueError("A checkpoint output path is required for training.")
        command.extend(
            [
                "--checkpoint",
                str(checkpoint),
                "--epochs",
                str(epochs),
                "--batch-size",
                str(batch_size),
                "--device",
                device,
            ]
        )
    return command


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    return parser.parse_args()


def _run_yolo_training():
    epochs = prompt_int("YOLO training epochs", 3)
    batch = prompt_int("YOLO batch size", 32)
    imgsz = prompt_int("YOLO image size", 480)
    device = choose_option(
        "Choose the YOLO training device:",
        [("0", "CUDA GPU 0"), ("cpu", "CPU")],
    )
    workers = prompt_int("Dataloader workers (0 recommended on Windows)", 0, minimum=0)
    cache = choose_option(
        "Choose dataset caching mode:",
        [("disk", "Disk cache"), ("ram", "RAM cache"), ("false", "No cache")],
    )
    command = [
        sys.executable,
        str(TRAIN_YOLO_SCRIPT),
        "--epochs",
        str(epochs),
        "--batch",
        str(batch),
        "--imgsz",
        str(imgsz),
        "--device",
        device,
        "--workers",
        str(workers),
        "--cache",
        cache,
    ]
    print("Running YOLO training:")
    print(subprocess.list2cmdline(command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    return 0


def _run_carla_steering_training():
    epochs = prompt_int("Training epochs", 10)
    batch_size = prompt_int("Training batch size", 64)
    device = choose_option(
        "Choose the training device:",
        [
            ("auto", "Automatic (CUDA when available)"),
            ("cpu", "CPU"),
            ("cuda", "CUDA"),
        ],
    )
    command = [
        sys.executable,
        str(TRAIN_CARLA_STEERING_SCRIPT),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--device",
        device,
    ]
    print("Running CarlaSteeringForAV training:")
    print(subprocess.list2cmdline(command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    return 0


def _run_offline_fused_training():
    data_root = TRAINING_DIR / "data"
    datasets = sorted(
        p.parent for p in data_root.glob("*/manifest.jsonl") if p.is_file()
    )
    if not datasets:
        raise FileNotFoundError(f"No manifest.jsonl datasets found under {data_root}")
    dataset_dir = choose_option(
        "Select an existing dataset to train FusedControlModel:",
        [(d, d.name) for d in datasets],
    )
    behavior = (
        "reverse"
        if "reverse" in dataset_dir.name.lower()
        else choose_option(
            "Choose the driving behavior:",
            [("forward", "Forward lane-following"), ("reverse", "Reverse driving")],
        )
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint = prompt_path(
        "Checkpoint output path",
        TRAINING_DIR / "checkpoints" / f"fused_{behavior}_{dataset_dir.name}_{timestamp}.pth",
    )
    epochs = prompt_int("Training epochs", 15)
    batch_size = prompt_int("Training batch size", 32)
    device = choose_option(
        "Choose the training device:",
        [
            ("auto", "Automatic (CUDA when available)"),
            ("cpu", "CPU"),
            ("cuda", "CUDA"),
        ],
    )
    command = [
        sys.executable,
        str(TRAIN_MODEL_SCRIPT),
        "--manifest",
        str(dataset_dir / "manifest.jsonl"),
        "--behavior",
        behavior,
        "--output",
        str(checkpoint),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--device",
        device,
    ]
    print("Running FusedControlModel training:")
    print(subprocess.list2cmdline(command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    return 0


def main():
    args = parse_args()
    target = choose_option(
        "Choose what to train or collect:",
        [
            ("fused_carla", "FusedControlModel (collect & train on live CARLA map)"),
            ("fused_offline", "FusedControlModel (train from existing dataset, no CARLA needed)"),
            ("yolo", "YOLO Obstacle Detector (dataset/YoloTrainer)"),
            ("carla_steering", "CarlaSteeringForAV RGB Steering Model (dataset/CarlaSteeringForAV)"),
        ],
    )
    if target == "yolo":
        return _run_yolo_training()
    if target == "carla_steering":
        return _run_carla_steering_training()
    if target == "fused_offline":
        return _run_offline_fused_training()

    import carla

    client = carla.Client(args.host, args.port)
    client.set_timeout(120.0)
    print(f"Connected to CARLA at {args.host}:{args.port}.")
    map_name = choose_map(client)

    action = choose_option(
        "Choose a pipeline action:",
        [
            ("all", "Collect data, then train"),
            ("collect", "Collect data only"),
            ("train", "Train from an existing dataset"),
        ],
    )
    behavior = choose_option(
        "Choose the driving behavior:",
        [
            ("forward", "Forward lane-following"),
            ("reverse", "Reverse driving"),
        ],
    )
    if behavior == "reverse":
        control_mode = "manual"
        print("Reverse collection requires confirmed manual control.")
    else:
        control_mode = choose_option(
            "Choose the forward data control source:",
            [
                ("autopilot", "CARLA Traffic Manager autopilot"),
                ("manual", "Manual keyboard control (confirmation required)"),
            ],
        )

    dataset_kind = "lane_following" if behavior == "forward" else "reverse"
    map_slug = "".join(
        char.lower() if char.isalnum() else "_"
        for char in map_name
    ).strip("_")
    default_dataset = TRAINING_DIR / "data" / f"{dataset_kind}_{map_slug}"
    dataset_dir = prompt_path("Dataset folder", default_dataset)
    if action in ("collect", "all"):
        episodes = prompt_int("Number of episodes", 3)
        spawn_index = prompt_int("Starting spawn point index", 0, minimum=0)
        max_seconds = prompt_positive_float("Maximum seconds per episode", 45.0)
        if (dataset_dir / "manifest.jsonl").is_file():
            print("Existing dataset found; new episodes will be appended.")
    else:
        episodes = 3
        spawn_index = 0
        max_seconds = 45.0
        if not (dataset_dir / "manifest.jsonl").is_file():
            raise FileNotFoundError(
                f"No manifest found at {dataset_dir / 'manifest.jsonl'}"
            )

    checkpoint = None
    if action in ("train", "all"):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint_name = f"fused_{behavior}_{map_slug}_{timestamp}.pth"
        checkpoint = prompt_path(
            "Checkpoint output path",
            TRAINING_DIR / "checkpoints" / checkpoint_name,
        )
        if checkpoint.exists():
            overwrite = choose_option(
                f"Checkpoint already exists: {checkpoint}",
                [("yes", "Overwrite it"), ("no", "Cancel")],
                default=1,
            )
            if overwrite == "no":
                print("Cancelled without running collection or training.")
                return 0

    epochs = prompt_int("Training epochs", 25) if checkpoint else 25
    batch_size = prompt_int("Training batch size", 16) if checkpoint else 16
    device = "auto"
    if checkpoint:
        device = choose_option(
            "Choose the training device:",
            [
                ("auto", "Automatic (CUDA when available)"),
                ("cpu", "CPU"),
                ("cuda", "CUDA"),
            ],
        )

    command = build_master_command(
        action=action,
        behavior=behavior,
        map_name=map_name,
        dataset_dir=dataset_dir,
        checkpoint=checkpoint,
        host=args.host,
        port=args.port,
        episodes=episodes,
        spawn_index=spawn_index,
        control_mode=control_mode,
        max_seconds=max_seconds,
        epochs=epochs,
        batch_size=batch_size,
        device=device,
    )
    print("Running pipeline:")
    print(subprocess.list2cmdline(command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
