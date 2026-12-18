"""Experiment 18E - the fine-tuned nnU-Net (18D) against the original nnU-Net (Exp 16).

Two test sets:

    PanTS    the 62 held-out cases of fold 0, never used for fine-tuning: Dice against the
             PanTS expert masks, for the original and the fine-tuned model
    CTpred   our 38 patients, no expert masks yet: every model after the 13-B clean-up,
             compared with DiNTS and TotalSegmentator exactly as in Exp 16

The original nnU-Net of Exp 16 (and of the radiologist package) is a 5-fold ensemble; the
fine-tuned model is fold 0 only. The original fold 0 is therefore also run alone, so the
effect of fine-tuning is not mixed up with the effect of ensembling:

    original_5fold   Exp 16 predictions (the current start masks)
    original_f0      original Task007 fold 0 alone
    finetuned        Task007 fold 0 fine-tuned on PanTS (18D)

Predictions come from run_18E.sbatch. The cleaned CTpred masks are saved for the
radiologist package and the figures.

Usage (run by run_18E.sbatch):
    python Task_18E_Compare_Models.py
"""
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(0, str(ROOT / "CodeFiles" / "Phase2" / "Experiment_16_SecondModel"))

from Task_16_Compare_Models import DINTS_ROOT, MIN_TUMOR_ML, PATIENTS, TOTALSEG_ROOT, compare_masks, tumor_match  # noqa: E402

OUTPUT_ROOT = ROOT / "Results" / "_Phase3_Experiment18E_Compare"

FINETUNE_FOLD = (
    ROOT / "Models" / "nnUNet_v1_finetune" / "nnUNet" / "3d_fullres" / "Task600_PanTS"
    / "nnUNetTrainerV2_FineTune__nnUNetPlans_pretrained_Task007" / "fold_0"
)

PANTS_LABELS = ROOT / "Results" / "_Phase3_Experiment18D_FineTune" / "nnunet_raw" / "nnUNet_raw_data" / "Task600_PanTS" / "labelsTr"

ENHANCEMENT = ROOT / "Results" / "_Phase3_Experiment18C_PanTS_Enhancement" / "Phase3_Experiment18C_Cases.csv"

# the fine-tuned PanTS predictions are nnU-Net's own validation of fold 0 (same mirroring as nnUNet_predict)
PANTS_MODELS = {
    "original_f0": OUTPUT_ROOT / "pred_pants_original_f0",
    "finetuned": FINETUNE_FOLD / "validation_raw",
}

CTPRED_MODELS = {
    "original_5fold": ROOT / "Results" / "_Phase2_Experiment16_SecondModel" / "nnunet_predictions",
    "original_f0": OUTPUT_ROOT / "pred_ctpred_original_f0",
    "finetuned": OUTPUT_ROOT / "pred_ctpred_finetuned",
}

PANCREAS, TUMOR = 1, 2

README = [
    ("Sheet", "PanTS", "One row per held-out PanTS case: Dice of each model against the PanTS expert masks."),
    ("Sheet", "PanTS summary", "Mean and median Dice per model, overall and by lesion enhancement (18C)."),
    ("Sheet", "CTpred", "One row per CTpred patient: each model after the 13-B clean-up, compared with DiNTS and TotalSegmentator."),
    ("Sheet", "CTpred summary", "Medians, tumor found, tumor agreement with DiNTS and confidence level per model."),
    ("Model", "original_5fold", "Original nnU-Net Task007, 5-fold ensemble (Exp 16; the current radiologist start masks)."),
    ("Model", "original_f0", "Original nnU-Net Task007, fold 0 alone: the starting point of the fine-tuning."),
    ("Model", "finetuned", "Fold 0 fine-tuned on 245 PanTS cases (Exp 18D)."),
    ("Column", "dice_pancreas / dice_tumor / dice_complex", "PanTS: Dice against the expert mask (complex = pancreas + tumor)."),
    ("Column", "tumor_detected", "PanTS: the predicted tumor (>= 0.05 mL) overlaps the expert tumor."),
    ("Column", "<model>_vs_totalseg", "CTpred: Dice of the cleaned pancreas+tumor with the TotalSegmentator pancreas (agreement, not accuracy)."),
    ("Column", "<model>_vs_dints / tumor_agreement", "CTpred: agreement with the cleaned DiNTS mask, as in Exp 16."),
    ("Column", "finetuned_vs_original_5fold", "CTpred: how much the fine-tuned mask differs from the current start mask."),
    ("Note", "CTpred", "No CTpred value is accuracy: accuracy needs the radiologist's corrected masks (Exp 17B)."),
]


def load(path):

    img = nib.load(str(path))

    return np.rint(np.asanyarray(img.dataobj)).astype(np.uint8), img


def dice(a, b):

    total = a.sum() + b.sum()

    return float(2 * (a & b).sum() / total) if total else np.nan


def score_pants(case, prediction_dir):

    reference, img = load(PANTS_LABELS / f"{case}.nii.gz")

    prediction = load(prediction_dir / f"{case}.nii.gz")[0]

    if prediction.shape != reference.shape:

        raise ValueError(f"{case}: prediction {prediction.shape} vs label {reference.shape}")

    voxel_ml = float(np.prod(img.header.get_zooms()[:3])) / 1000.0

    predicted_tumor = prediction == TUMOR

    return {
        "dice_pancreas": dice(prediction == PANCREAS, reference == PANCREAS),
        "dice_tumor": dice(predicted_tumor, reference == TUMOR),
        "dice_complex": dice(prediction > 0, reference > 0),
        "tumor_ml": round(predicted_tumor.sum() * voxel_ml, 2),
        "tumor_detected": bool(predicted_tumor.sum() * voxel_ml >= MIN_TUMOR_ML and (predicted_tumor & (reference == TUMOR)).any()),
        "reference_tumor_ml": round((reference == TUMOR).sum() * voxel_ml, 2),
    }


def pants_table():

    cases = sorted(path.name[:-7] for path in PANTS_MODELS["finetuned"].glob("*.nii.gz"))

    rows = []

    for number, case in enumerate(cases, start=1):

        row = {"PanTS ID": case}

        for model, folder in PANTS_MODELS.items():

            scores = score_pants(case, folder)

            row["reference_tumor_ml"] = scores.pop("reference_tumor_ml")

            row.update({f"{model}_{key}": value for key, value in scores.items()})

        rows.append(row)

        print(f"[{number:02d}/{len(cases)}] {case}: tumor Dice original {row['original_f0_dice_tumor']:.3f} -> fine-tuned {row['finetuned_dice_tumor']:.3f}", flush=True)

    table = pd.DataFrame(rows)

    enhancement = pd.read_csv(ENHANCEMENT)[["PanTS ID", "enhancement", "difference HU"]]

    return table.merge(enhancement, on="PanTS ID", how="left")


def pants_summary(table):

    rows = []

    for group, part in [("all", table)] + list(table.groupby("enhancement")):

        for model in PANTS_MODELS:

            rows.append({
                "group": group,
                "cases": len(part),
                "model": model,
                **{f"{metric} mean": part[f"{model}_dice_{metric}"].fillna(0).mean() for metric in ("pancreas", "tumor", "complex")},
                **{f"{metric} median": part[f"{model}_dice_{metric}"].fillna(0).median() for metric in ("pancreas", "tumor", "complex")},
                "tumors detected": int(part[f"{model}_tumor_detected"].sum()),
            })

    return pd.DataFrame(rows).round(3)


def ctpred_row(patient):

    dints, img = load(DINTS_ROOT / patient / "dints_clean.nii.gz")

    spacing = np.array(img.header.get_zooms()[:3], dtype=float)

    voxel_ml = float(np.prod(spacing) / 1000)

    ts_roi = np.asanyarray(nib.load(str(TOTALSEG_ROOT / patient / "totalseg_roi.nii.gz")).dataobj).astype(np.int16)

    row = {"patient": patient}

    cleaned = {}

    for model, folder in CTPRED_MODELS.items():

        raw, raw_img = load(folder / f"{patient}.nii.gz")

        if raw.shape != dints.shape or not np.allclose(raw_img.affine, img.affine, atol=1e-3):

            raise ValueError(f"{model} grid {raw.shape} does not match DiNTS grid {dints.shape}")

        compared, cleaned[model] = compare_masks(dints, raw, ts_roi, spacing)

        row.update({
            f"{model}_pancreas_ml": compared["nnunet_pancreas_ml"],
            f"{model}_tumor_ml": compared["nnunet_tumor_candidate_ml"],
            f"{model}_vs_totalseg": compared["dice_complex_nnunet_vs_totalseg"],
            f"{model}_vs_dints": compared["dice_complex_dints_vs_nnunet"],
            f"{model}_tumor_vs_dints": compared["dice_tumor_dints_vs_nnunet"],
            f"{model}_tumor_agreement": compared["tumor_agreement"],
            f"{model}_confidence": compared["confidence"],
        })

        folder_out = OUTPUT_ROOT / "ctpred_cleaned" / model

        folder_out.mkdir(parents=True, exist_ok=True)

        header = raw_img.header.copy()

        header.set_data_dtype(np.uint8)

        nib.save(nib.Nifti1Image(cleaned[model], raw_img.affine, header), str(folder_out / f"{patient}.nii.gz"))

    old, new = cleaned["original_5fold"], cleaned["finetuned"]

    row["finetuned_vs_original_5fold_complex"] = round(dice(old > 0, new > 0), 3)

    row["finetuned_vs_original_5fold_tumor"] = round(dice(old == TUMOR, new == TUMOR), 3)

    old_found = (old == TUMOR).sum() * voxel_ml >= MIN_TUMOR_ML

    new_found = (new == TUMOR).sum() * voxel_ml >= MIN_TUMOR_ML

    if old_found and new_found:

        row["tumor_change"] = "same lesion" if tumor_match(old == TUMOR, new == TUMOR, spacing) else "different lesion"

    else:

        row["tumor_change"] = {(True, False): "lost by fine-tuning", (False, True): "new after fine-tuning"}.get((old_found, new_found), "none in either")

    return row


def ctpred_summary(table):

    rows = []

    for model in CTPRED_MODELS:

        rows.append({
            "model": model,
            "median Dice vs TotalSeg": table[f"{model}_vs_totalseg"].median(),
            "median Dice vs DiNTS": table[f"{model}_vs_dints"].median(),
            "median pancreas mL": table[f"{model}_pancreas_ml"].median(),
            "tumor found (>= 0.05 mL)": int((table[f"{model}_tumor_ml"] >= MIN_TUMOR_ML).sum()),
            "median tumor mL (when found)": table.loc[table[f"{model}_tumor_ml"] >= MIN_TUMOR_ML, f"{model}_tumor_ml"].median(),
            **{f"confidence {level}": int((table[f"{model}_confidence"] == level).sum()) for level in ("HIGH", "MEDIUM", "LOW_TUMOR_DISAGREE", "LOW_ORGAN_DISAGREE")},
        })

    return pd.DataFrame(rows).round(3)


def style(writer):

    header_fill = PatternFill("solid", fgColor="DDDDDD")

    for sheet in writer.book.worksheets:

        for cell in sheet[1]:

            cell.font = Font(bold=True)

            cell.fill = header_fill

            cell.alignment = Alignment(wrap_text=True, vertical="top")

        for column in sheet.columns:

            width = max(len(str(cell.value)) if cell.value is not None else 0 for cell in column)

            sheet.column_dimensions[column[0].column_letter].width = min(max(10, width + 2), 40)

        sheet.freeze_panes = "B2" if sheet.title != "Read me" else "A2"


def main():

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("EXPERIMENT 18E")
    print("FINE-TUNED vs ORIGINAL nnU-Net")
    print("=" * 80)

    print("\nPanTS held-out cases")

    pants = pants_table()

    pants_sum = pants_summary(pants)

    print("\nCTpred patients")

    rows = []

    for number, patient in enumerate(PATIENTS, start=1):

        try:

            row = ctpred_row(patient)

        except Exception as error:

            row = {"patient": patient, "error": str(error)}

        rows.append(row)

        print(
            f"[{number:02d}/{len(PATIENTS)}] {patient}: vs TotalSeg "
            f"{row.get('original_5fold_vs_totalseg')} -> {row.get('finetuned_vs_totalseg')} | "
            f"tumor {row.get('original_5fold_tumor_ml')} -> {row.get('finetuned_tumor_ml')} mL ({row.get('tumor_change')})",
            flush=True,
        )

    ctpred = pd.DataFrame(rows)

    valid = ctpred[ctpred.get("error", pd.Series(index=ctpred.index, dtype=object)).isna()]

    ctpred_sum = ctpred_summary(valid)

    workbook = OUTPUT_ROOT / "Phase3_Experiment18E_Compare.xlsx"

    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:

        pants.round(3).to_excel(writer, sheet_name="PanTS", index=False)

        pants_sum.to_excel(writer, sheet_name="PanTS summary", index=False)

        ctpred.to_excel(writer, sheet_name="CTpred", index=False)

        ctpred_sum.to_excel(writer, sheet_name="CTpred summary", index=False)

        pd.DataFrame(README, columns=["Type", "Name", "Meaning"]).to_excel(writer, sheet_name="Read me", index=False)

        style(writer)

    pants.to_csv(OUTPUT_ROOT / "Phase3_Experiment18E_PanTS.csv", index=False, encoding="utf-8-sig")

    ctpred.to_csv(OUTPUT_ROOT / "Phase3_Experiment18E_CTpred.csv", index=False, encoding="utf-8-sig")

    changed = valid.loc[valid.tumor_change.isin(["lost by fine-tuning", "new after fine-tuning", "different lesion"]),
                        ["patient", "original_5fold_tumor_ml", "finetuned_tumor_ml", "tumor_change"]]

    text = "\n".join([
        "EXPERIMENT 18E - FINE-TUNED vs ORIGINAL nnU-Net",
        "=" * 80,
        f"Workbook: {workbook}",
        "",
        f"PanTS held-out cases ({len(pants)}), Dice against the expert masks (missing = 0):",
        pants_sum.to_string(index=False),
        "",
        f"CTpred patients ({len(valid)} of {len(ctpred)}), after the 13-B clean-up (agreement, not accuracy):",
        ctpred_sum.to_string(index=False),
        "",
        "Tumor: fine-tuned vs current start mask (original_5fold):",
        valid.tumor_change.value_counts().to_string(),
        "",
        "Patients whose tumor changed:",
        changed.to_string(index=False) if len(changed) else "none",
        "",
        "Median Dice fine-tuned vs current start mask: complex "
        f"{valid.finetuned_vs_original_5fold_complex.median():.3f}, tumor {valid.finetuned_vs_original_5fold_tumor.median():.3f}",
    ])

    (OUTPUT_ROOT / "Phase3_Experiment18E_Summary.txt").write_text(text, encoding="utf-8")

    print()
    print(text)


if __name__ == "__main__":
    main()
