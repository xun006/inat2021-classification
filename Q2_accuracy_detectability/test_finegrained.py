import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from Q2_accuracy_detectability.finegrained import (
    analyze_finegrained,
    select_pairs_from_prototypes,
)
from Q2_accuracy_detectability.q2_pipeline import GROUPS
from Q2_accuracy_detectability.taxonomy import (
    build_taxonomy,
    taxonomy_relation,
)


NAMES = {
    "00001_Plantae_Phy_Class_Order_Family_GenusA_alpha": 0,
    "00002_Plantae_Phy_Class_Order_Family_GenusA_beta": 1,
    "00003_Plantae_Phy_Class_Order_Family_GenusB_gamma": 2,
    "00004_Plantae_Phy_Class_Order_Family_GenusB_delta": 3,
}


class TaxonomyTests(unittest.TestCase):
    def test_parse_and_relation(self):
        taxonomy = build_taxonomy(NAMES)
        self.assertEqual(taxonomy[0].genus, "GenusA")
        self.assertEqual(taxonomy_relation(taxonomy[0], taxonomy[1]), "same_genus")
        self.assertEqual(
            taxonomy_relation(taxonomy[0], taxonomy[2]), "same_family_different_genus"
        )

    def test_prototype_pair_selection_is_within_genus(self):
        taxonomy = build_taxonomy(NAMES)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "prototypes.npz"
            np.savez(path, class_indices=np.arange(4), prototypes=np.asarray([
                [1.0, 0.0], [0.99, 0.01], [0.0, 1.0], [0.1, 0.9],
            ]))
            path.with_suffix(".json").write_text(json.dumps({
                "source_split": "classifier_train", "fine_tuned_checkpoint_used": False,
                "class_to_idx": NAMES,
            }), encoding="utf-8")
            pairs, method, _ = select_pairs_from_prototypes(path, taxonomy, 2, True)
        self.assertEqual(method, "classifier_train_prototype_cosine")
        self.assertEqual({(a, b) for _, a, b in pairs}, {(0, 1), (2, 3)})


class FinegrainedIntegrationTests(unittest.TestCase):
    @staticmethod
    def _make_run(root: Path, group: str):
        run = root / group / "seed_42"
        export = run / "official_val_export"
        export.mkdir(parents=True)
        (run / "class_to_idx.json").write_text(json.dumps(NAMES), encoding="utf-8")
        truth = np.asarray([0, 0, 1, 1, 2, 2, 3, 3])
        prediction = np.asarray([0, 1, 1, 0, 2, 3, 3, 2])
        logits = np.full((8, 4), -2.0, dtype=np.float32)
        fields = [
            "row", "sample_id", "ground_truth", "prediction", "correct",
            "top1_logit", "top2_logit", "max_softmax", "max_sigmoid",
            "class_frequency_group",
        ]
        with (export / "samples.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for index, (label, pred) in enumerate(zip(truth, prediction)):
                logits[index, pred] = 2.0
                logits[index, label] = max(logits[index, label], 1.0)
                writer.writerow({
                    "row": index, "sample_id": f"{label}/{index}.jpg",
                    "ground_truth": label, "prediction": pred,
                    "correct": int(label == pred), "top1_logit": 2.0,
                    "top2_logit": 1.0 if label != pred else 0.0,
                    "max_softmax": 0.8, "max_sigmoid": 0.8,
                    "class_frequency_group": "tail",
                })
        np.save(export / "logits.npy", logits)
        (export / "complete.json").write_text(
            json.dumps({"rows": 8, "columns": 4}), encoding="utf-8"
        )
        (export / "provenance.json").write_text(json.dumps({
            "group": group, "split_dir": "/data/official_val",
            "checkpoint_sha256": f"hash-{group}", "class_to_idx": NAMES,
        }), encoding="utf-8")

    def test_complete_four_part_analysis(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            classifier_root = root / "outputs"
            for group in GROUPS:
                self._make_run(classifier_root, group)
            pairs = root / "pairs.csv"
            with pairs.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "class_a_index", "class_b_index", "selection_score",
                ])
                writer.writeheader()
                writer.writerow({
                    "class_a_index": 0, "class_b_index": 1, "selection_score": 0.99,
                })
            plan = json.loads(
                (Path("Q2_accuracy_detectability") / "analysis_plan.json").read_text(encoding="utf-8")
            )
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            output = root / "finegrained"
            analyze_finegrained(
                classifier_root, "official_val_export", output, plan_path, [42],
                None, pairs, None, 1, True, 3, 7,
            )
            required = (
                "taxonomy_mapping_audit.csv", "taxonomic_error_samples.csv",
                "taxonomic_error_summary.csv", "within_genus_metrics.csv",
                "within_genus_by_genus.csv", "finegrained_error_metrics.csv",
                "fixed_hard_pairs.csv", "hard_pair_metrics.csv",
                "finegrained_contrasts.csv", "finegrained_bootstrap.csv",
                "finegrained_report.md", "complete.json",
            )
            for name in required:
                self.assertTrue((output / name).is_file(), name)
            complete = json.loads((output / "complete.json").read_text(encoding="utf-8"))
            self.assertEqual(len(complete["experiments"]), 4)
            self.assertFalse(complete["official_val_used_for_pair_selection"])
            self.assertTrue((output / "figures" / "taxonomic_error_composition.png").is_file())


if __name__ == "__main__":
    unittest.main()
