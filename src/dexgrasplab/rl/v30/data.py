"""Object roster and reset pool for the retained grasp policy."""

import json
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[4]
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TRAIN_POOL_PATH = DATA_DIR / "dgn_a10_train_pool.json"
A10_USD_PATH = _REPO_ROOT / "assets/usd/rigid_objects/A10V1/usd/A10_base_link.usda"

MASS_LEVELS_KG = (0.01, 0.05, 0.15, 0.20)
DGN_TRAIN_OBJECTS = tuple(json.loads((DATA_DIR / "dgn_train_manifest.json").read_text(encoding="utf-8"))["train_objects"])
DGN_TRAIN_OBJECTS = tuple(
    {**item, "usd_path": str((_REPO_ROOT / item["usd_path"]).resolve())}
    for item in DGN_TRAIN_OBJECTS
)
A10_SLOT_IDS = tuple(f"A10V1_train_{index:02d}" for index in range(10))
A10_TRAIN_OBJECTS = tuple(
    {
        "id": object_id,
        "name": "A10V1_macaron_box",
        "usd_path": str(A10_USD_PATH),
        "scale": [1.6, 1.6, 1.6],
        "category": "Box",
        "subset_group": "a10v1_train",
        "geometry_class": "box",
    }
    for object_id in A10_SLOT_IDS
)
TRAIN_OBJECTS = tuple(DGN_TRAIN_OBJECTS) + A10_TRAIN_OBJECTS
OBJECT_ORDER = tuple(str(item["id"]) for item in TRAIN_OBJECTS)
if len(OBJECT_ORDER) != len(set(OBJECT_ORDER)) or not OBJECT_ORDER:
    raise ValueError("Training object IDs must be unique and non-empty")
