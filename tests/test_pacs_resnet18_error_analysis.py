import unittest

from src.experiments.pacs_resnet18_error_analysis import confusion_matrix_from_predictions


class TestConfusionMatrix(unittest.TestCase):
    def test_matrix_uses_actual_rows_and_predicted_columns(self):
        result = confusion_matrix_from_predictions([0, 0, 1, 2], [0, 1, 1, 0], 3)
        self.assertEqual(result, [[1, 1, 0], [0, 1, 0], [1, 0, 0]])

    def test_rejects_empty_input(self):
        with self.assertRaises(ValueError):
            confusion_matrix_from_predictions([], [], 3)

    def test_rejects_mismatched_lengths(self):
        with self.assertRaises(ValueError):
            confusion_matrix_from_predictions([0], [], 3)

    def test_rejects_out_of_range_label(self):
        with self.assertRaises(ValueError):
            confusion_matrix_from_predictions([3], [0], 3)


class TestSeparateMetricCurves(unittest.TestCase):
    def test_loss_and_accuracy_are_written_to_separate_svgs(self):
        import json
        import tempfile
        from pathlib import Path
        from src.experiments.pacs_resnet18_error_analysis import _write_curves_svg

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metrics = root / "metrics.jsonl"
            metrics.write_text(
                "\n".join([
                    json.dumps({"step": 0, "metrics": {
                        "train_loss": 1.2, "validation_loss": 1.4,
                        "train_accuracy": 0.45, "validation_accuracy": 0.40
                    }}),
                    json.dumps({"step": 1, "metrics": {
                        "train_loss": 0.8, "validation_loss": 1.0,
                        "train_accuracy": 0.65, "validation_accuracy": 0.60
                    }}),
                ]) + "\n",
                encoding="utf-8",
            )
            result = _write_curves_svg(root / "plots", metrics)

            self.assertEqual(result, {"loss": True, "accuracy": True})
            loss_svg = (root / "plots" / "loss_curves.svg").read_text(encoding="utf-8")
            accuracy_svg = (root / "plots" / "accuracy_curves.svg").read_text(encoding="utf-8")
            self.assertIn("Cross-entropy loss", loss_svg)
            self.assertNotIn("Accuracy", loss_svg)
            self.assertIn(">Accuracy</text>", accuracy_svg)
            self.assertNotIn("Cross-entropy loss", accuracy_svg)

    def test_missing_metrics_returns_false_for_both_curves(self):
        import tempfile
        from pathlib import Path
        from src.experiments.pacs_resnet18_error_analysis import _write_curves_svg

        with tempfile.TemporaryDirectory() as directory:
            result = _write_curves_svg(Path(directory) / "plots", Path(directory) / "missing.jsonl")
            self.assertEqual(result, {"loss": False, "accuracy": False})


if __name__ == "__main__":
    unittest.main()
