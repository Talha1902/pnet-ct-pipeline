"""Experiment 18F - pictures of the masks before and after fine-tuning (18E).

One PNG per case: the same axial CT slice with each mask beside it (pancreas yellow,
tumor red), cropped around the pancreas, patient's right on the image left as in Slicer.
The slice is the one with the most tumor in any of the masks shown (most pancreas when
none has a tumor).

    CTpred   current start mask (original 5-fold) | fine-tuned
             - the 7 patients whose tumor changed with fine-tuning
             - 3 patients with the same lesion: highest, median and lowest tumor Dice
               between the two masks (to show the usual range, not only good cases)
    PanTS    expert mask | original fold 0 | fine-tuned, held-out cases only
             - all pNET-like (hyper) cases
             - the 2 largest tumor gains and the 2 lowest fine-tuned tumor Dice

Usage (after 18E):
    python Task_18F_Figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]

COMPARE = ROOT / "Results" / "_Phase3_Experiment18E_Compare"

CT_ROOT = ROOT / "Results" / "_Phase2_Experiment10D_Baseline_NIfTI"

PANTS_RAW = ROOT / "Results" / "_Phase3_Experiment18D_FineTune" / "nnunet_raw" / "nnUNet_raw_data" / "Task600_PanTS"

FINETUNE_FOLD = (
    ROOT / "Models" / "nnUNet_v1_finetune" / "nnUNet" / "3d_fullres" / "Task600_PanTS"
    / "nnUNetTrainerV2_FineTune__nnUNetPlans_pretrained_Task007" / "fold_0"
)

OUTPUT_ROOT = ROOT / "Results" / "_Phase3_Experiment18F_Figures"

PANCREAS, TUMOR = 1, 2

# soft-tissue window
WINDOW = (-150, 250)

# in-plane margin around the masks, in mm
MARGIN_MM = 40

COLOURS = {PANCREAS: (1.0, 0.85, 0.1), TUMOR: (0.9, 0.1, 0.1)}


def canonical(path, integer=False):

    img = nib.as_closest_canonical(nib.load(str(path)))

    data = np.asanyarray(img.dataobj)

    return (np.rint(data).astype(np.uint8) if integer else data.astype(np.float32)), img


def pick_slice(masks):

    tumor = sum((mask == TUMOR).sum(axis=(0, 1)) for mask in masks)

    if tumor.max() > 0:

        return int(np.argmax(tumor))

    return int(np.argmax(sum((mask > 0).sum(axis=(0, 1)) for mask in masks)))


def crop_box(masks, z, spacing):

    union = np.zeros(masks[0].shape[:2], dtype=bool)

    for mask in masks:

        union |= mask[:, :, z] > 0

    if not union.any():

        for mask in masks:

            union |= (mask > 0).any(axis=2)

    if not union.any():

        return slice(None), slice(None)

    xs, ys = np.nonzero(union)

    mx, my = int(MARGIN_MM / spacing[0]), int(MARGIN_MM / spacing[1])

    return slice(max(xs.min() - mx, 0), xs.max() + mx + 1), slice(max(ys.min() - my, 0), ys.max() + my + 1)


def show(ax, ct_slice, mask_slice, title):

    # rows = anterior-posterior (anterior up), columns = patient's right on the left
    view = lambda a: np.swapaxes(a, 0, 1)[::-1, ::-1]

    ax.imshow(view(ct_slice), cmap="gray", vmin=WINDOW[0], vmax=WINDOW[1], interpolation="nearest")

    overlay = np.zeros(mask_slice.shape + (4,))

    for label, colour in COLOURS.items():

        overlay[mask_slice == label] = colour + (0.45,)

    ax.imshow(view(overlay), interpolation="nearest")

    for label, colour in COLOURS.items():

        if (mask_slice == label).any():

            ax.contour(view((mask_slice == label).astype(float)), levels=[0.5], colors=[colour], linewidths=1)

    ax.set_title(title, fontsize=10)

    ax.axis("off")


def figure(case, ct_path, panels, subtitle, out):

    ct, img = canonical(ct_path)

    masks = [canonical(path, integer=True)[0] for _, path in panels]

    for mask in masks:

        if mask.shape != ct.shape:

            raise ValueError(f"{case}: mask {mask.shape} vs CT {ct.shape}")

    spacing = img.header.get_zooms()[:3]

    voxel_ml = float(np.prod(spacing)) / 1000.0

    z = pick_slice(masks)

    box = crop_box(masks, z, spacing)

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.8))

    for ax, (title, _), mask in zip(axes, panels, masks):

        tumor_ml = (mask == TUMOR).sum() * voxel_ml

        show(ax, ct[box[0], box[1], z], mask[box[0], box[1], z], f"{title}\ntumor {tumor_ml:.1f} mL (whole scan)")

    fig.suptitle(f"{case} - axial slice {z}  |  {subtitle}", x=0.01, ha="left", fontsize=11)

    fig.text(0.01, 0.01, "yellow = pancreas, red = tumor; patient's right on the image left", fontsize=8, color="grey")

    fig.tight_layout(rect=(0, 0.03, 1, 0.97))

    fig.savefig(out, dpi=150)

    plt.close(fig)

    print("saved", out, flush=True)


def ctpred_cases(table):

    changed = table[table.tumor_change.isin(["lost by fine-tuning", "new after fine-tuning", "different lesion"])]

    same = table[table.tumor_change == "same lesion"].sort_values("finetuned_vs_original_5fold_tumor")

    picks = [(row.patient, row.tumor_change) for row in changed.itertuples()]

    for label, row in [("same lesion, highest agreement", same.iloc[-1]), ("same lesion, median agreement", same.iloc[len(same) // 2]), ("same lesion, lowest agreement", same.iloc[0])]:

        picks.append((row.patient, f"{label} (tumor Dice {row.finetuned_vs_original_5fold_tumor:.2f})"))

    return picks


def pants_cases(table):

    table = table.assign(gain=table.finetuned_dice_tumor.fillna(0) - table.original_f0_dice_tumor.fillna(0))

    picks = [(row._1, "pNET-like (hyper)") for row in table[table.enhancement == "hyper"].itertuples()]

    rest = table[table.enhancement != "hyper"]

    picks += [(row._1, f"largest tumor gain ({row.enhancement})") for row in rest.nlargest(2, "gain").itertuples()]

    picks += [(row._1, f"lowest fine-tuned tumor Dice ({row.enhancement})") for row in rest.nsmallest(2, "finetuned_dice_tumor").itertuples()]

    return picks


def main():

    (OUTPUT_ROOT / "CTpred").mkdir(parents=True, exist_ok=True)

    (OUTPUT_ROOT / "PanTS").mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("EXPERIMENT 18F - MASK PICTURES")
    print("=" * 80)

    ctpred = pd.read_csv(COMPARE / "Phase3_Experiment18E_CTpred.csv")

    for patient, reason in ctpred_cases(ctpred):

        figure(
            patient,
            CT_ROOT / patient / "baseline_ct.nii.gz",
            [
                ("Current start mask (original, 5-fold)", COMPARE / "ctpred_cleaned" / "original_5fold" / f"{patient}.nii.gz"),
                ("Fine-tuned on PanTS", COMPARE / "ctpred_cleaned" / "finetuned" / f"{patient}.nii.gz"),
            ],
            reason,
            OUTPUT_ROOT / "CTpred" / f"{patient}.png",
        )

    pants = pd.read_csv(COMPARE / "Phase3_Experiment18E_PanTS.csv")

    for case, reason in pants_cases(pants):

        row = pants.set_index("PanTS ID").loc[case]

        figure(
            case,
            PANTS_RAW / "imagesTr" / f"{case}_0000.nii.gz",
            [
                ("Expert mask (PanTS)", PANTS_RAW / "labelsTr" / f"{case}.nii.gz"),
                (f"Original fold 0 (tumor Dice {row.original_f0_dice_tumor:.2f})", COMPARE / "pred_pants_original_f0" / f"{case}.nii.gz"),
                (f"Fine-tuned (tumor Dice {row.finetuned_dice_tumor:.2f})", FINETUNE_FOLD / "validation_raw" / f"{case}.nii.gz"),
            ],
            reason,
            OUTPUT_ROOT / "PanTS" / f"{case}.png",
        )


if __name__ == "__main__":
    main()
