"""CLI parser, help, exit-code, and end-to-end command tests for scripts/inference.py."""
from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from scripts.inference import build_parser, main


class InferenceCLITests(unittest.TestCase):
    def test_all_required_subcommands_present(self):
        parser = build_parser()
        # Verify help exits cleanly with code 0
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                parser.parse_args(["--help"])
            self.assertEqual(ctx.exception.code, 0)

        for cmd in (
            "models",
            "experiments",
            "predict",
            "batch",
            "benchmark",
            "history",
            "health",
            "explain",
            "compare-explanations",
            "explanation-history",
        ):
            with redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    parser.parse_args([cmd, "--help"])
                self.assertEqual(ctx.exception.code, 0)

    def test_models_and_experiments_json_output(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["models", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out.getvalue())
        self.assertEqual(len(data["supported_models"]), 4)

        out2 = io.StringIO()
        with redirect_stdout(out2):
            code2 = main(["experiments", "--ready-only", "--json"])
        self.assertEqual(code2, 0)
        exps = json.loads(out2.getvalue())
        self.assertTrue(all(e["inference_ready"] for e in exps["experiments"]))

    def test_invalid_inputs_return_exit_code_2(self):
        with redirect_stderr(io.StringIO()):
            self.assertEqual(
                main(["predict", "--model", "convnext_tiny", "--experiment-id", "convnext_tiny_missing", "--image", "does_not_exist.png"]),
                2,
            )
        with redirect_stderr(io.StringIO()):
            self.assertEqual(
                main(["predict", "--model", "invalid_arch", "--experiment-id", "x", "--image", "y"]),
                2,
            )
        with redirect_stderr(io.StringIO()):
            self.assertEqual(
                main(["batch", "--model", "convnext_tiny", "--experiment-id", "convnext_tiny_20261218T200724_6d91e57b"]),
                2,
            )


if __name__ == "__main__":
    unittest.main()
