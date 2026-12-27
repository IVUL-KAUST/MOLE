"""Regression coverage for offline plots of validation-set results."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from constants import eval_datasets, eval_datasets_ids, schemata
from utils import get_schema_from_path


class SchemaLookupTests(unittest.TestCase):
    def test_known_papers_in_supported_splits(self):
        for schema, splits in eval_datasets_ids.items():
            if schema not in schemata:
                continue
            for split, paper_ids in splits.items():
                for paper_id in paper_ids:
                    with self.subTest(schema=schema, split=split, paper_id=paper_id):
                        path = f"static/results_latex/{paper_id}/zero_shot/result.json"
                        self.assertEqual(get_schema_from_path(path), schema)

    def test_unknown_paper_still_raises(self):
        with self.assertRaisesRegex(Exception, "Schema not found"):
            get_schema_from_path("static/results_latex/9999.99999/zero_shot/result.json")


class ValidationPlotTests(unittest.TestCase):
    def test_validation_plots_ignore_unrelated_results(self):
        with tempfile.TemporaryDirectory(prefix="test_results_", dir="static") as tmp:
            base = Path(os.path.relpath(tmp))

            def write_cached_result(paper_id, metadata):
                path = base / paper_id / "zero_shot" / "openai_gpt-4o-results.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({
                    "config": {"model_name": "openai_gpt-4o"},
                    "metadata": metadata,
                }), encoding="utf-8")

            # Perfect synthetic predictions from the checked-in gold metadata.
            # No model inference, API keys or remote data needed.
            for paper_id in eval_datasets_ids["ar"]["valid"]:
                gold = next(
                    x for x in eval_datasets["ar"]["valid"]
                    if paper_id in x["Paper Link"]
                )
                write_cached_result(paper_id, gold)
            write_cached_result("9999.99999", {})

            for mode, model, score in [
                ("--length", "openai_gpt-4o", "1.00"),
                ("--non_browsing", "GPT 4o", "100.00"),
            ]:
                with self.subTest(mode=mode):
                    result = subprocess.run(
                        [sys.executable, "plots.py", "--schema", "ar",
                         "--eval", "valid", "--results_path", str(base), mode],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(model, result.stdout)
                    self.assertIn(score, result.stdout)


if __name__ == "__main__":
    unittest.main()
