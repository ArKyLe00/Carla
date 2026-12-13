import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from CARLA.EdgeNodeCar.CAR.fused_control_model import (
    FusedSteeringController,
    STATE_FEATURES,
)
from CARLA.EdgeNodeCar.training.collect_data import (
    confirm_manual_controls,
    parse_args as parse_collection_args,
    write_sample,
)
from CARLA.EdgeNodeCar.training.train_model import (
    compute_state_normalisation,
    split_behavior_rows,
)


class TestTrainingPipeline(unittest.TestCase):
    def test_collection_defaults_to_carla_autopilot(self):
        with patch("sys.argv", ["collect_data.py"]):
            args = parse_collection_args()

        self.assertEqual(args.control_mode, "autopilot")

    def test_manual_collection_requires_explicit_confirmation(self):
        with patch("builtins.input", return_value="no"):
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                confirm_manual_controls()

        with patch("builtins.input", return_value="yes"):
            confirm_manual_controls()

    def test_collector_writes_a_manifest_compatible_sample(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            state = {feature: 0.0 for feature in STATE_FEATURES}
            labels = {
                "behavior": "forward",
                "steer": 0.1,
                "throttle": 0.2,
                "brake": 0.0,
                "reverse": False,
                "on_road": True,
                "lane_offset_m": 0.0,
                "lane_width_m": 3.5,
                "road_id": 1,
                "lane_id": -1,
                "rear_clearance_m": None,
            }
            readings = {
                "depth": np.full((90, 160), 10.0, dtype=np.float32),
                "semantic": np.full((90, 160), 7, dtype=np.uint8),
                "lidar": np.array([[10.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                "radar": np.array([[10.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            }
            row = write_sample(
                root,
                "episode_a",
                17,
                np.zeros((90, 160, 3), dtype=np.uint8),
                readings,
                state,
                labels,
            )

            self.assertEqual(row["episode_id"], "episode_a")
            self.assertEqual(row["frame"], 17)
            for modality in ("rgb", "depth", "semantic", "lidar", "radar"):
                self.assertTrue((root / row[modality]).is_file())
            self.assertEqual(len((root / "manifest.jsonl").read_text().splitlines()), 1)

    def test_training_split_holds_out_complete_episodes(self):
        sample = {
            **{feature: 0.0 for feature in STATE_FEATURES},
            "steer": 0.0,
            "throttle": 0.0,
            "brake": 0.0,
        }
        rows = [
            {**sample, "behavior": "forward", "episode_id": "episode_a"},
            {**sample, "behavior": "forward", "episode_id": "episode_a"},
            {**sample, "behavior": "forward", "episode_id": "episode_b"},
            {**sample, "behavior": "reverse", "episode_id": "episode_c"},
        ]
        train_indices, validation_indices = split_behavior_rows(
            rows, "forward", validation_fraction=0.2
        )
        train_episodes = {rows[index]["episode_id"] for index in train_indices}
        validation_episodes = {
            rows[index]["episode_id"] for index in validation_indices
        }

        self.assertEqual(train_episodes, {"episode_a"})
        self.assertEqual(validation_episodes, {"episode_b"})
        with self.assertRaisesRegex(ValueError, "two distinct episodes"):
            split_behavior_rows(rows[:2], "forward", validation_fraction=0.2)

    def test_state_normalisation_uses_training_rows_only_and_handles_constants(self):
        rows = [
            {**{feature: 0.0 for feature in STATE_FEATURES}, "speed_kmh": 4.0},
            {**{feature: 0.0 for feature in STATE_FEATURES}, "speed_kmh": 8.0},
            {**{feature: 0.0 for feature in STATE_FEATURES}, "speed_kmh": 100.0},
        ]
        mean, std = compute_state_normalisation(rows, [0, 1])

        self.assertEqual(mean[0], 6.0)
        self.assertEqual(std[0], 2.0)
        self.assertTrue(np.all(std[1:] == 1.0))

    def test_forward_controller_rejects_reverse_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "reverse.pth"
            torch.save({"behavior": "reverse"}, checkpoint)

            with self.assertRaisesRegex(ValueError, "forward and reverse"):
                FusedSteeringController(checkpoint)


if __name__ == "__main__":
    unittest.main()
