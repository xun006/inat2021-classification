"""Export leakage-free PlantCLEF-MAE species prototypes from classifier_train."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent


def sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def export_prototypes(config_path: Path, output: Path, device_name: str = "cuda",
                      batch_size: int | None = None, workers: int | None = None,
                      max_batches: int | None = None) -> Path:
    """Average frozen pretraining features by species without reading official_val."""
    import torch
    from torch.utils.data import DataLoader

    if output.suffix.lower() != ".npz":
        raise ValueError("prototype output must use the .npz suffix")
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from Classifier.data import Images, load_mapping
    from Classifier.engine import resolve_config
    from Classifier.model import build_model

    cfg = resolve_config(config_path, "A", 42)
    if batch_size is not None:
        cfg["batch_size"] = int(batch_size)
    if workers is not None:
        cfg["workers"] = int(workers)
    mapping = load_mapping(cfg)
    dataset = Images(cfg["train_dir"], mapping, cfg["image_size"], train=False)
    model, report = build_model(cfg)
    model.head = torch.nn.Identity()
    model.requires_grad_(False)
    model.eval()
    device = torch.device(device_name)
    model.to(device)
    loader = DataLoader(
        dataset, batch_size=cfg["batch_size"], shuffle=False,
        num_workers=cfg["workers"], pin_memory=device.type == "cuda",
    )
    sums = None
    counts = np.zeros(len(mapping), dtype=np.int64)
    processed = 0
    with torch.inference_mode():
        for step, (images, labels, _) in enumerate(loader):
            features = model(images.to(device)).float().cpu().numpy()
            if features.ndim != 2 or not np.isfinite(features).all():
                raise ValueError("feature extractor returned invalid features")
            if sums is None:
                sums = np.zeros((len(mapping), features.shape[1]), dtype=np.float64)
            labels_np = labels.numpy()
            np.add.at(sums, labels_np, features)
            np.add.at(counts, labels_np, 1)
            processed += len(labels_np)
            if step % 100 == 0:
                print(f"prototype batch {step}/{len(loader)} samples={processed}", flush=True)
            if max_batches is not None and step + 1 >= max_batches:
                break
    if sums is None or np.any(counts == 0):
        missing = np.flatnonzero(counts == 0).tolist()
        raise ValueError(f"prototype export has classes without samples: {missing[:20]}")
    prototypes = sums / counts[:, None]
    norm = np.linalg.norm(prototypes, axis=1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError("zero-norm species prototype")
    prototypes = (prototypes / norm).astype(np.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, class_indices=np.arange(len(mapping), dtype=np.int64),
        prototypes=prototypes, counts=counts,
    )
    metadata = {
        "status": "complete", "source_split": "classifier_train",
        "samples": int(processed), "classes": len(mapping),
        "feature_dimension": int(prototypes.shape[1]),
        "pretrained": str(Path(cfg["pretrained"]).resolve()),
        "pretrained_sha256": sha256(Path(cfg["pretrained"])),
        "initialization": "plantclef", "fine_tuned_checkpoint_used": False,
        "model": report, "class_to_idx": mapping,
    }
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "Classifier" / "config.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--max-batches", type=int, help="Smoke test only; formal output requires all classes")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print(export_prototypes(
        args.config, args.output, args.device, args.batch_size, args.workers, args.max_batches
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
