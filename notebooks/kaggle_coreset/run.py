"""Kaggle job: how small can the PatchCore memory bank be? All 15 MVTec AD categories (GPU).

Push from the repo root:  kaggle kernels push -p notebooks/kaggle_coreset
Outputs in /kaggle/working: coreset.json (per-category image AUROC for each coreset ratio).

The greedy coreset adds bank entries one at a time, each the patch farthest from those already
chosen, so the first k entries of the 10% bank are exactly the bank greedy would build for k.
One fit at 10% therefore gives every smaller ratio for free: score with a prefix of the bank.
"""

import glob
import json
import os
import subprocess
import sys

# Installs the latest main from GitHub, so push code before starting a run.
subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "-q",
        "industrial-defect-detection @ git+https://github.com/AssadKhurshid/industrial-defect-detection.git",
    ],
    check=True,
)

import numpy as np  # installed with the package above
import torch

from idd.data import load_split
from idd.metrics import auroc
from idd.patchcore import PatchCore, load_image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 32
MAX_RATIO = 0.1
RATIOS = [0.1, 0.05, 0.02, 0.01]


def batches(samples):
    for i in range(0, len(samples), BATCH):
        yield torch.stack([load_image(s.image) for s in samples[i : i + BATCH]])


category_dirs = sorted(os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/train/good", recursive=True))
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "", flush=True)

results = []
model = PatchCore(coreset_ratio=MAX_RATIO, device=DEVICE)
for category_dir in category_dirs:
    train, test = load_split(category_dir, "train"), load_split(category_dir, "test")
    model.fit(batches(train))
    full_bank = model.memory
    patches = round(len(full_bank) / MAX_RATIO)  # all good training patches before the coreset
    labels = [s.label for s in test]
    row = {"category": os.path.basename(category_dir)}
    for ratio in RATIOS:
        model.memory = full_bank[: max(1, int(patches * ratio))]
        scores = torch.cat([model.score(b) for b in batches(test)]).cpu().tolist()
        row[str(ratio)] = {"memory_bank": len(model.memory), "auroc": round(auroc(labels, scores), 3)}
    results.append(row)
    print(row, flush=True)

summary = {
    "model": "PatchCore-lite: Wide ResNet-50 layer2+3, 224 px, greedy coreset prefixes",
    "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
    "mean_auroc": {str(r): round(float(np.mean([row[str(r)]["auroc"] for row in results])), 3) for r in RATIOS},
    "min_auroc": {str(r): min((row[str(r)]["auroc"], row["category"]) for row in results) for r in RATIOS},
    "results": results,
}
with open("coreset.json", "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
