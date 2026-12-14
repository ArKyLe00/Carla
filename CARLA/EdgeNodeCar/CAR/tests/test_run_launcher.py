import unittest
from unittest.mock import patch

import run as run_launcher


class TestRunLauncher(unittest.TestCase):
    def test_map_menu_has_requested_towns_and_optimized_variants(self):
        self.assertEqual(
            run_launcher.RUN_MAPS,
            ("Town01", "Town01_Opt", "Town02", "Town02_Opt"),
        )

    def test_selected_map_is_loaded_and_shared_with_dashboard_url(self):
        self.assertEqual(
            run_launcher._dashboard_url("http://127.0.0.1:8123", "Town02_Opt"),
            "http://127.0.0.1:8123/dashboard?map=Town02_Opt",
        )

        with patch("builtins.input", return_value="3"):
            self.assertEqual(run_launcher._choose_map(), "Town02")

    def test_map_preparation_script_is_valid_python(self):
        compile(
            run_launcher._MAP_PREPARATION_SCRIPT,
            "<run.py map preparation>",
            "exec",
        )


if __name__ == "__main__":
    unittest.main()
