import importlib.util
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "hymotion_mcp" / "server.py"
SPEC = importlib.util.spec_from_file_location("hymotion_mcp_server_test", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ValidationTests(unittest.TestCase):
    def test_prompt_whitespace_and_hash_are_normalized(self):
        self.assertEqual(MODULE._validate_prompt("  A person walks # slowly  "), "A person walks slowly")

    def test_empty_prompt_rejected(self):
        with self.assertRaises(ValueError):
            MODULE._validate_prompt("   ")

    def test_prompt_over_60_words_rejected(self):
        with self.assertRaises(ValueError):
            MODULE._validate_prompt(" ".join(["walk"] * 61))

    def test_output_subdir_rejects_path_traversal(self):
        with self.assertRaises(ValueError):
            MODULE._safe_output_dir("../outside")

    def test_output_subdir_rejects_separators(self):
        with self.assertRaises(ValueError):
            MODULE._safe_output_dir("nested/folder")


if __name__ == "__main__":
    unittest.main()
