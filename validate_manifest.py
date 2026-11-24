from pathlib import Path

from resnet50_repro.core import EXPECTED_CLASSES, EXPECTED_SPLITS, load_manifest, sha256_file

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "data" / "study_one_split.csv"
DATASET = ROOT.parent / "AMdataset" / "dataset"

samples = load_manifest(MANIFEST, DATASET)
print(f"manifest={MANIFEST}")
print(f"sha256={sha256_file(MANIFEST)}")
print(f"dataset_root={DATASET}")
print(f"records={len(samples)}")
print(f"splits={EXPECTED_SPLITS}")
print(f"classes={EXPECTED_CLASSES} (0=Defect, 1=Normal)")
print("status=OK")

