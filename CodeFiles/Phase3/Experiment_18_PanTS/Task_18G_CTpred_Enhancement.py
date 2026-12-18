"""Experiment 18G - does the 18C brightness rule call our real pNETs "pNET-like"?

18C called a PanTS lesion pNET-like when it is at least 10 HU brighter than the pancreas
around it. Every CTpred patient has a confirmed pNET, so the same rule is applied here to
check how often it says "hyper" for a real pNET:

    lesion HU       median HU inside the largest tumor component
    pancreas HU     median HU of the pancreas label (tumor excluded)
    difference      lesion - pancreas
    enhancement     hyper (>= +10 HU), iso (-10 .. +10), hypo (<= -10)

There are no expert masks for CTpred yet, so the tumor comes from the model masks after
the 13-B clean-up (18E): the current start masks (original_5fold) and the fine-tuned
model. Once the radiologist's masks are back this should be repeated on them.

Usage:
    python Task_18G_CTpred_Enhancement.py
"""
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(0, str(Path(__file__).resolve().parent))

from Task_18C_PanTS_Enhancement import ENHANCEMENT_HU, STRUCTURE  # noqa: E402

CT_ROOT = ROOT / "Results" / "_Phase2_Experiment10D_Baseline_NIfTI"

MASK_ROOT = ROOT / "Results" / "_Phase3_Experiment18E_Compare" / "ctpred_cleaned"

CASE_TABLE = ROOT / "Results" / "_Phase2_Experiment12_CaseTable" / "Phase2_Experiment12A_CaseTable_All38.csv"

OUTPUT_ROOT = ROOT / "Results" / "_Phase3_Experiment18G_CTpred_Enhancement"

MODELS = ["original_5fold", "finetuned"]

PATIENTS = [f"PAN_{i:02d}" for i in range(1, 39)]

PANCREAS, TUMOR = 1, 2

# same minimum as Exp 13/16: smaller tumor candidates count as "no tumor found"
MIN_TUMOR_ML = 0.05


def measure(ct, mask, voxel_ml):

    tumor = mask == TUMOR

    pancreas = mask == PANCREAS

    if tumor.sum() * voxel_ml < MIN_TUMOR_ML:

        return {"enhancement": "no tumor in mask"}

    components, count = ndimage.label(tumor, structure=STRUCTURE)

    sizes = ndimage.sum(tumor, components, index=range(1, count + 1))

    largest = components == int(np.argmax(sizes)) + 1

    lesion_hu = float(np.median(ct[largest]))

    pancreas_hu = float(np.median(ct[pancreas]))

    difference = lesion_hu - pancreas_hu

    return {
        "tumor mL": round(largest.sum() * voxel_ml, 2),
        "lesion HU": round(lesion_hu, 1),
        "pancreas HU": round(pancreas_hu, 1),
        "difference HU": round(difference, 1),
        "enhancement": "hyper" if difference >= ENHANCEMENT_HU else "hypo" if difference <= -ENHANCEMENT_HU else "iso",
    }


def main():

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("EXPERIMENT 18G")
    print("18C BRIGHTNESS RULE ON THE 38 CTpred pNETs")
    print("=" * 80)

    phase = pd.read_csv(CASE_TABLE).set_index("patient")["contrast_phase_image"]

    rows = []

    for number, patient in enumerate(PATIENTS, start=1):

        img = nib.load(str(CT_ROOT / patient / "baseline_ct.nii.gz"))

        ct = np.asanyarray(img.dataobj).astype(np.float32)

        voxel_ml = float(np.prod(img.header.get_zooms()[:3])) / 1000.0

        row = {"patient": patient, "phase": phase.get(patient, "")}

        for model in MODELS:

            mask = np.rint(np.asanyarray(nib.load(str(MASK_ROOT / model / f"{patient}.nii.gz")).dataobj)).astype(np.uint8)

            row.update({f"{model} {key}": value for key, value in measure(ct, mask, voxel_ml).items()})

        rows.append(row)

        print(f"[{number:02d}/{len(PATIENTS)}] {patient} ({row['phase']}): "
              + " | ".join(f"{model} {row[f'{model} enhancement']}" for model in MODELS), flush=True)

    table = pd.DataFrame(rows)

    table.to_csv(OUTPUT_ROOT / "Phase3_Experiment18G_CTpred_Enhancement.csv", index=False, encoding="utf-8-sig")

    lines = [
        "EXPERIMENT 18G - 18C BRIGHTNESS RULE ON THE 38 CTpred pNETs",
        "=" * 80,
        f"Rule: hyper >= +{ENHANCEMENT_HU:g} HU, hypo <= -{ENHANCEMENT_HU:g} HU, iso in between (lesion - pancreas median HU)",
        "Tumor from the model masks after the 13-B clean-up (no expert masks yet).",
        "",
    ]

    for model in MODELS:

        lines += [
            f"{model}: enhancement of the tumor (all 38 patients are confirmed pNETs)",
            table[f"{model} enhancement"].value_counts().to_string(),
            "",
            f"{model}: by contrast phase",
            pd.crosstab(table["phase"], table[f"{model} enhancement"], margins=True, margins_name="total").to_string(),
            "",
            f"{model}: median difference HU (tumor found): {table[f'{model} difference HU'].median():.1f}",
            "",
        ]

    summary = "\n".join(lines)

    (OUTPUT_ROOT / "Phase3_Experiment18G_Summary.txt").write_text(summary, encoding="utf-8")

    print()
    print(summary)


if __name__ == "__main__":
    main()
