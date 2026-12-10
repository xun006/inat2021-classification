import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from Q2_accuracy_detectability.q2_pipeline import GROUPS
from Q2_accuracy_detectability.supplemental import analyze_supplemental


NAMES = {
    "00001_Plantae_Phy_Class_Order_Family_GenusA_alpha": 0,
    "00002_Plantae_Phy_Class_Order_Family_GenusA_beta": 1,
    "00003_Plantae_Phy_Class_Order_Family_GenusB_gamma": 2,
    "00004_Plantae_Phy_Class_Order_Family_GenusB_delta": 3,
}


class SupplementalIntegrationTests(unittest.TestCase):
    @staticmethod
    def _make_export(path: Path, group: str, split: str, offset: int = 0):
        path.mkdir(parents=True)
        truth = np.asarray([0, 0, 1, 1, 2, 2, 3, 3])
        prediction = np.asarray([0, 1, 1, 0, 2, 3, 3, 2])
        if group in ("B", "D", "H"):
            prediction[1] = 0
        logits = np.full((8, 4), -1.5, dtype=np.float32)
        fields = [
            "row", "sample_id", "ground_truth", "prediction", "correct",
            "top1_logit", "top2_logit", "max_softmax", "max_sigmoid",
            "class_frequency_group",
        ]
        with (path / "samples.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for index, (label, pred) in enumerate(zip(truth, prediction)):
                top1 = 2.2 + 0.05 * offset
                top2 = 0.8 + 0.02 * index
                logits[index, pred] = top1
                if pred != label:
                    logits[index, label] = top2
                else:
                    logits[index, (label + 1) % 4] = top2
                writer.writerow({
                    "row": index, "sample_id": f"{label}/{index}.jpg",
                    "ground_truth": label, "prediction": pred,
                    "correct": int(label == pred), "top1_logit": top1,
                    "top2_logit": top2, "max_softmax": 0.8,
                    "max_sigmoid": 0.8, "class_frequency_group": "tail",
                })
        np.save(path / "logits.npy", logits)
        (path / "complete.json").write_text(
            json.dumps({"rows": 8, "columns": 4}), encoding="utf-8"
        )
        (path / "provenance.json").write_text(json.dumps({
            "group": group, "split_dir": f"/data/{split}",
            "checkpoint_sha256": f"hash-{group}", "class_to_idx": NAMES,
        }), encoding="utf-8")

    def test_complete_experiments_one_to_three(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            classifier_root = root / "outputs"
            for group in GROUPS:
                run = classifier_root / group / "seed_42"
                run.mkdir(parents=True)
                (run / "class_to_idx.json").write_text(json.dumps(NAMES), encoding="utf-8")
                self._make_export(run / "official_val_export", group, "official_val")
                self._make_export(
                    run / "detector_calibration_export", group,
                    "detector_calibration", offset=1,
                )
            plan = json.loads(
                (Path("Q2_accuracy_detectability") / "analysis_plan.json").read_text(encoding="utf-8")
            )
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            output = root / "supplemental"
            analyze_supplemental(
                classifier_root, [42], "official_val_export",
                "detector_calibration_export", output, plan_path,
                3, 11, "cpu", 4, 15,
            )
            required = (
                "transition_samples.csv", "transition_summary.csv",
                "transition_bootstrap.csv", "temperature_parameters.csv",
                "review_thresholds.csv", "review_workload.csv",
                "review_workload_contrasts.csv", "calibration_metrics.csv",
                "calibration_bins.csv", "calibration_contrasts.csv", "complete.json",
            )
            for name in required:
                self.assertTrue((output / name).is_file(), name)
            complete = json.loads((output / "complete.json").read_text(encoding="utf-8"))
            self.assertEqual(len(complete["experiments"]), 3)
            self.assertEqual(complete["target_error_recalls"], [0.8, 0.9, 0.95])
            with (output / "review_thresholds.csv").open(newline="", encoding="utf-8") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), len(GROUPS) * 3)
            with (output / "calibration_contrasts.csv").open(newline="", encoding="utf-8") as handle:
                contrasts = list(csv.DictReader(handle))
            self.assertTrue(any(row["contrast"] == "A_after-before" for row in contrasts))
            self.assertTrue((output / "figures" / "reliability_diagrams.png").is_file())


if __name__ == "__main__":
    unittest.main()
