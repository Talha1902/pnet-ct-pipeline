"""Experiment 18D (step 1) - the PanTS candidates as an nnU-Net v1 task for fine-tuning.

Writes Task600_PanTS in nnU-Net v1 raw format with the labels of MSD Task07, the task
our pretrained nnU-Net was trained on:

    0 background, 1 pancreas, 2 tumor (pancreatic_lesion)

Every 18C case with a lesion and a pancreas in its masks is used (307 of 330). The CT
is linked, not copied; the label is written on the CT grid. Two PanTS headers have
direction cosines skewed by ~1e-4, which ITK rejects: those CTs are copied with the
directions made orthonormal (same voxels and spacing), and their labels get the same
header.

Usage (run by run_18D.sbatch):
    python Task_18D_Prepare_nnUNet.py
"""
from pathlib import Path
import json
import os

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

PANTS = ROOT / "External_Data" / "PanTS"

ENHANCEMENT = ROOT / "Results" / "_Phase3_Experiment18C_PanTS_Enhancement" / "Phase3_Experiment18C_Cases.csv"

TASK = Path(os.environ.get("nnUNet_raw_data_base", ROOT / "Results" / "_Phase3_Experiment18D_FineTune" / "nnunet_raw")) / "nnUNet_raw_data" / "Task600_PanTS"

UNUSABLE = ("no lesion in mask", "no pancreas in mask")


def orthonormal(affine):

    zooms = np.linalg.norm(affine[:3, :3], axis=0)

    u, _, vt = np.linalg.svd(affine[:3, :3] / zooms)

    fixed = affine.copy()

    fixed[:3, :3] = (u @ vt) * zooms

    return fixed


def needs_fix(affine):

    # ITK (used by nnU-Net) refuses direction cosines that are not orthonormal
    rotation = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0)

    return np.abs(rotation.T @ rotation - np.eye(3)).max() > 1e-6


def save(data, affine, header, path):

    image = nib.Nifti1Image(data, affine, header)

    image.set_sform(affine, code=1)

    image.set_qform(affine, code=1)

    nib.save(image, str(path))


def write_image(case, ct):

    image = TASK / "imagesTr" / f"{case}_0000.nii.gz"

    if not needs_fix(ct.affine):

        if not image.exists():

            image.symlink_to(PANTS / "Images" / case / "ct.nii.gz")

        return

    # a few PanTS headers are skewed by ~1e-4: a corrected copy instead of a link
    if image.is_symlink():

        image.unlink()

    if not image.exists():

        save(np.asanyarray(ct.dataobj), orthonormal(ct.affine), ct.header.copy(), image)

        print(f"  {case}: direction cosines made orthonormal", flush=True)


def write_label(case, ct):

    path = TASK / "labelsTr" / f"{case}.nii.gz"

    affine = orthonormal(ct.affine) if needs_fix(ct.affine) else ct.affine

    if path.exists() and np.allclose(nib.load(str(path)).affine, affine, atol=1e-8):

        return

    pancreas = np.asanyarray(nib.load(str(PANTS / "Labels" / case / "pancreas.nii.gz")).dataobj) > 0

    lesion = np.asanyarray(nib.load(str(PANTS / "Labels" / case / "pancreatic_lesion.nii.gz")).dataobj) > 0

    if pancreas.shape != ct.shape[:3] or lesion.shape != ct.shape[:3]:

        raise ValueError(f"{case}: mask grid {pancreas.shape} does not match CT {ct.shape}")

    label = np.zeros(ct.shape[:3], dtype=np.uint8)

    label[pancreas | lesion] = 1

    label[lesion] = 2

    header = ct.header.copy()

    header.set_data_dtype(np.uint8)

    header.set_slope_inter(1, 0)

    save(label, affine, header, path)


def main():

    table = pd.read_csv(ENHANCEMENT)

    cases = sorted(table.loc[~table["enhancement"].isin(UNUSABLE), "PanTS ID"])

    print("=" * 80)
    print("EXPERIMENT 18D - STEP 1")
    print(f"PanTS AS nnU-Net TASK600 - {len(cases)} cases")
    print("=" * 80)

    (TASK / "imagesTr").mkdir(parents=True, exist_ok=True)

    (TASK / "labelsTr").mkdir(parents=True, exist_ok=True)

    for number, case in enumerate(cases, start=1):

        ct = nib.load(str(PANTS / "Images" / case / "ct.nii.gz"))

        write_image(case, ct)

        write_label(case, ct)

        if number % 25 == 0 or number == len(cases):

            print(f"[{number:03d}/{len(cases)}] written", flush=True)

    dataset = {
        "name": "PanTS",
        "description": "PanTS pancreatic tumor CTs selected in Exp 18A-C (no MSD overlap, arterial/venous, <= 3 mm)",
        "reference": "Li et al., PanTS, NeurIPS 2025",
        "licence": "CC BY-NC-ND 4.0",
        "tensorImageSize": "3D",
        "modality": {"0": "CT"},
        "labels": {"0": "background", "1": "pancreas", "2": "cancer"},
        "numTraining": len(cases),
        "numTest": 0,
        "training": [{"image": f"./imagesTr/{case}.nii.gz", "label": f"./labelsTr/{case}.nii.gz"} for case in cases],
        "test": [],
    }

    (TASK / "dataset.json").write_text(json.dumps(dataset, indent=2), encoding="utf-8")

    print(f"Task folder: {TASK}")


if __name__ == "__main__":
    main()
