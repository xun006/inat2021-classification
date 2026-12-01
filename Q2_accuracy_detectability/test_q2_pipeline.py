import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from Q2_accuracy_detectability.metrics import (
    detection_metrics,
    margin_confidence,
    select_low_confidence_threshold,
    threshold_metrics,
)
from Q2_accuracy_detectability.q2_pipeline import (
    GROUPS,
    RunData,
    analyze,
    assert_paired,
    bootstrap_comparison,
    load_export,
)


class MetricTests(unittest.TestCase):
    def test_locked_margin_is_sigmoid_of_logit_gap(self):
        top1 = np.array([2.0, 0.5])
        top2 = np.array([1.0, -0.5])
        actual = margin_confidence(top1, top2)
        expected = 1.0 / (1.0 + np.exp(-np.array([1.0, 1.0])))
        np.testing.assert_allclose(actual, expected)
        forbidden = 1.0 / (1.0 + np.exp(-top1)) - 1.0 / (1.0 + np.exp(-top2))
        self.assertFalse(np.allclose(actual, forbidden))

    def test_perfect_reverse_and_ties(self):
        error = np.array([0, 0, 1, 1])
        perfect = detection_metrics(error, np.array([0.9, 0.8, 0.2, 0.1]))
        reverse = detection_metrics(error, np.array([0.2, 0.1, 0.9, 0.8]))
        self.assertEqual(perfect["auroc_error"], 1.0)
        self.assertEqual(reverse["auroc_error"], 0.0)
        tied_a = detection_metrics([0, 1], [0.5, 0.5])
        tied_b = detection_metrics([1, 0], [0.5, 0.5])
        self.assertEqual(tied_a["auroc_error"], 0.5)
        self.assertEqual(tied_a["aurc"], tied_b["aurc"])

    def test_threshold_keeps_ties_together(self):
        error = np.array([1, 1, 0, 0], dtype=bool)
        confidence = np.array([0.1, 0.2, 0.2, 0.9])
        threshold, boundary = select_low_confidence_threshold(error, confidence, 0.75)
        self.assertEqual(boundary, 0.2)
        result = threshold_metrics(error, confidence, threshold)
        self.assertEqual((result["tp"], result["fp"]), (2, 1))


class ExportTests(unittest.TestCase):
    @staticmethod
    def make_export(root, sigmoid_header="max_sigmoid"):
        export = root / "official_val_export"
        export.mkdir()
        fields = [
            "sample_id", "ground_truth", "prediction", "correct", "top1_logit",
            "top2_logit", "max_softmax", sigmoid_header, "class_frequency_group",
        ]
        rows = [
            ["1/b.jpg", 1, 1, 1, 2.0, 0.0, 0.8, 0.7, "tail"],
            ["0/a.jpg", 0, 1, 0, 1.0, 0.5, 0.6, 0.55, "head"],
        ]
        with (export / "samples.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(fields)
            writer.writerows(rows)
        (export / "complete.json").write_text(json.dumps({"rows": 2}), encoding="utf-8")
        (export / "provenance.json").write_text(json.dumps({
            "group": "A", "split_dir": "/data/official_val",
            "checkpoint_sha256": "abc", "class_to_idx": {"a": 0, "b": 1},
        }), encoding="utf-8")
        return export

    def test_field_alias_and_canonical_sort(self):
        for header in ("max_sigmoid", "max_sigmoid_probability"):
            with self.subTest(header=header), tempfile.TemporaryDirectory() as temporary:
                run = load_export(self.make_export(Path(temporary), header), "A")
                self.assertEqual(run.sample_id.tolist(), ["0/a.jpg", "1/b.jpg"])
                self.assertIn("max_sigmoid", run.confidence)
                self.assertEqual(run.error.tolist(), [True, False])

    def test_pairing_rejects_changed_samples(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = load_export(self.make_export(Path(temporary)), "A")
        runs = {group: base for group in GROUPS}
        assert_paired(runs, expected_samples=2, expected_species=2)
        changed = RunData(**{**base.__dict__, "sample_id": np.array(["x", "y"])})
        runs = dict(runs)
        runs["B"] = changed
        with self.assertRaisesRegex(ValueError, "sample_id"):
            assert_paired(runs, expected_samples=2, expected_species=2)


class BootstrapTests(unittest.TestCase):
    @staticmethod
    def run_data(group, correct, confidence):
        correct = np.asarray(correct, dtype=bool)
        truth = np.array([0, 0, 1, 1])
        prediction = np.where(correct, truth, 1 - truth)
        return RunData(
            group=group, seed=42, sample_id=np.array(["a", "b", "c", "d"]),
            ground_truth=truth, prediction=prediction, correct=correct,
            frequency_group=np.array(["head"] * 4),
            confidence={"sigmoid_logit_gap": np.asarray(confidence, dtype=float)},
            provenance={}, num_classes=2,
        )

    def test_cluster_bootstrap_is_paired(self):
        reference = self.run_data("A", [1, 0, 1, 0], [0.9, 0.3, 0.8, 0.2])
        candidate = self.run_data("B", [1, 1, 1, 0], [0.9, 0.8, 0.7, 0.2])
        values = bootstrap_comparison(reference, candidate, 20, np.random.default_rng(7))
        self.assertEqual(values.shape, (20, 3))
        self.assertGreaterEqual(values[:, 0].min(), 0.0)


class PipelineIntegrationTests(unittest.TestCase):
    def test_complete_synthetic_seed42_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            classifier_root = root / "outputs"
            sample_rows = [
                ["0/a.jpg", 0, 0, 1, 3.0, 0.0, 0.9, 0.8, "head"],
                ["0/b.jpg", 0, 1, 0, 1.0, 0.8, 0.6, 0.55, "head"],
                ["1/c.jpg", 1, 1, 1, 2.5, 0.0, 0.85, 0.75, "tail"],
                ["1/d.jpg", 1, 0, 0, 1.2, 1.0, 0.58, 0.53, "tail"],
            ]
            fields = [
                "sample_id", "ground_truth", "prediction", "correct", "top1_logit",
                "top2_logit", "max_softmax", "max_sigmoid", "class_frequency_group",
            ]
            for group in GROUPS:
                run = classifier_root / group / "seed_42"
                export = run / "official_val_export"
                export.mkdir(parents=True)
                (run / "best.pt").write_bytes((group + " checkpoint").encode())
                checkpoint_hash = __import__("hashlib").sha256((run / "best.pt").read_bytes()).hexdigest()
                (run / "config.json").write_text(
                    json.dumps({"group": group, "seed": 42}), encoding="utf-8"
                )
                (run / "class_to_idx.json").write_text(
                    json.dumps({"a": 0, "b": 1}), encoding="utf-8"
                )
                (run / "data_audit.json").write_text(
                    json.dumps({"split_fingerprint": "same"}), encoding="utf-8"
                )
                with (export / "samples.csv").open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(fields)
                    writer.writerows(sample_rows)
                (export / "complete.json").write_text(json.dumps({"rows": 4}), encoding="utf-8")
                (export / "provenance.json").write_text(json.dumps({
                    "group": group, "split_dir": "/data/official_val",
                    "checkpoint_sha256": checkpoint_hash,
                    "class_to_idx": {"a": 0, "b": 1},
                }), encoding="utf-8")
            plan = json.loads((Path("Q2_accuracy_detectability") / "analysis_plan.json").read_text(encoding="utf-8"))
            plan["scope"]["expected_samples"] = 4
            plan["scope"]["expected_species"] = 2
            plan["bootstrap"]["replicates"] = 4
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            result = root / "result"
            analyze(
                classifier_root, "official_val_export", "detector_calibration_export",
                result, plan_path, bootstrap_replicates=4, random_seed=3,
            )
            for name in (
                "analysis_plan.json", "run_audit.json", "per_run_metrics.csv",
                "paired_contrasts.csv", "bootstrap_intervals.csv", "threshold_results.csv",
                "frequency_stratified_metrics.csv", "transition_analysis.csv",
                "factorial_effects_ad.csv",
                "analysis_report.md", "environment.json", "complete.json",
            ):
                self.assertTrue((result / name).is_file(), name)
            self.assertTrue((result / "figures" / "accuracy_auroc.png").is_file())


if __name__ == "__main__":
    unittest.main()

