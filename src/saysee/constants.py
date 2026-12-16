"""Pinned paths, identities and protocol constants for the SaySee reproduction."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DDA = Path(os.environ.get("PE_DDA_ROOT", ROOT))
DATA_ROOT = Path(os.environ.get("SSV2_DATA_ROOT", ROOT / "datasets"))
PE_MODEL_NAME = "PE-Core-L14-336"
PE_WEIGHTS_PATH = DDA / "models" / f"{PE_MODEL_NAME}.pt"
PE_WEIGHTS_SHA256 = "0cdab5b338cbaa1e7a5dcd1b2fb4c9f4d5df1abd289564658edbab64a650e7e8"
PE_WEIGHTS_SIZE = 2684747432
PE_CODE_REPO = DDA / "vendor" / "perception_models"
PE_CODE_REVISION = "3e352cca660658d4b5c90f42a7808b11469e4c66"

FEATURE_DIM = 1024
CROP = 336
NUM_CROPS = 5
TEXT_CONTEXT_LENGTH = 72

IMAGE_CONTRACT = (
    "RGB-decode;5-native-crops(336;TL,TR,BL,BR,center;zero-pad-if-short-side<336);"
    "ToTensor;PE-mean-std-0.5;per-crop-L2;mean-of-crops;no-final-L2;FP32-v1"
)
TEXT_CONTRACT = "per-prompt-L2;group-mean;group-L2;FP32-v1"
SCORE_CONTRACT = "s=z.w-b_fmt-b_type-b_content;w=fake_minus_real;v1"

WORK = ROOT / "work"
MANIFESTS = WORK / "manifests"
REFS = WORK / "refs"
ARTIFACTS = ROOT / "artifacts"
RUNS = ROOT / "runs"
LOGS = ROOT / "logs"

DATASETS = {
    "synthbuster": DATA_ROOT / "Synthbuster",
    "wildrf": DATA_ROOT / "WildRF/WildRF/test",
    "bfree": DATA_ROOT / "BFree-Online",
}
COCO_DIR = DATA_ROOT / "DDA-COCO/MSCOCO/source/val2017"
COCO_ANN = DATA_ROOT / "DDA-COCO/MSCOCO/annotations/instances_val2017.json"
