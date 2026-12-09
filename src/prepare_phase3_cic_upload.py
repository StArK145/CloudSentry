import json
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS = PROJECT_DIR / "artifacts"
OUTPUT_DIR = ARTIFACTS / "phase3_cic_compact"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

mask = np.load(ARTIFACTS / "phase2" / "cic_error_rate_mask.npy").astype(bool)

with open(ARTIFACTS / "cic_preprocessing_metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)

class_names = metadata["classes"]
label_to_id = {name: i for i, name in enumerate(class_names)}

np.save(OUTPUT_DIR / "cic_error_rate_mask.npy", mask)
with open(OUTPUT_DIR / "cic_classes.json", "w", encoding="utf-8") as f:
    json.dump({"class_names": class_names, "label_to_id": label_to_id}, f, indent=2)

for split in ("train", "validation", "test"):
    print(f"Preparing {split}...")
    X = np.load(ARTIFACTS / f"cic_X_{split}.npy", mmap_mode="r")
    y = np.load(ARTIFACTS / f"cic_y_{split}.npy", mmap_mode="r")

    assert X.shape[1] == len(mask), f"{split}: feature count does not match mask"
    X_selected = np.asarray(X[:, mask], dtype=np.float32)

    y_ids = np.full(y.shape[0], 255, dtype=np.uint8)
    for label, class_id in label_to_id.items():
        y_ids[y == label] = class_id

    if np.any(y_ids == 255):
        raise ValueError(f"{split}: found labels missing from metadata classes")

    np.save(OUTPUT_DIR / f"cic_X_{split}.npy", X_selected)
    np.save(OUTPUT_DIR / f"cic_y_{split}.npy", y_ids)

    print(
        f"{split}: X={X_selected.shape}, y={y_ids.shape}, "
        f"class_counts={np.bincount(y_ids, minlength=len(class_names)).tolist()}"
    )

print("Selected feature count:", int(mask.sum()))
print("Compact files saved to:", OUTPUT_DIR)