"""Experiment 17D - what the pipeline found, per patient, as an Excel workbook.

For every patient and every mask source:
    Pipeline   = the start mask the radiologist receives (Exp 17A)
    DiNTS      = DiNTS after the 13-B clean-up
    nnU-Net    = nnU-Net after the 13-B clean-up
    Radiologist (only with --with-returned) = Package/Returned/<patient>_final.nii.gz
it reports whether the pancreas and the tumor were found, their volume, the number of
tumor lesions, the longest axial diameter of the largest lesion, and the slices from
the top to the bottom of each structure (as the K index of Slicer's Data Probe and as
the S position in mm shown on Slicer's axial slice slider).

Input is the review package only (Cases/PAN_xx), so it runs locally on CPU in a few
minutes. The workbook contains tumor grade and Ki-67: it is for the supervisor, not for
the radiologist.

Usage:
    python Task_17D_Mask_Summary.py                   # model masks
    python Task_17D_Mask_Summary.py --with-returned   # add the radiologist's masks
"""
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from scipy import ndimage
from scipy.spatial.distance import pdist

ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(0, str(ROOT / "CodeFiles" / "Phase2" / "Experiment_13_MaskCleanup"))

from Task_13_Mask_Cleanup import STRUCTURE, fill_holes, keep_anchored, remove_small_tumor  # noqa: E402


PACKAGE_ROOT = ROOT / "Results" / "_Phase2_Experiment17_RadiologistPackage"

PACKAGE = PACKAGE_ROOT / "Package"

PACKAGE_TABLE = PACKAGE_ROOT / "Phase2_Experiment17A_Package.csv"

CASE_TABLE = ROOT / "Results" / "_Phase2_Experiment12_CaseTable" / "Phase2_Experiment12A_CaseTable_All38.csv"

OUTPUT_ROOT = ROOT / "Results" / "_Phase2_Experiment17D_MaskSummary"

PANCREAS, TUMOR = 1, 2

# tumors up to 2 cm are the clinically interesting small pNETs
SMALL_TUMOR_MM = 20.0

README = [
    ("Sheet", "Overview", "One row per patient: the pipeline result plus the tumor volume found by each model."),
    ("Sheet", "Pipeline / DiNTS / nnU-Net", "Full details per mask source (Radiologist appears when the corrected masks are back)."),
    ("Sheet", "Lesions", "One row per tumor lesion (connected component) per source."),
    ("Sheet", "Summary", "Counts and medians per source, and the pipeline tumor size by grade group."),
    ("Source", "Pipeline", "The start mask sent to the radiologist: nnU-Net after clean-up, or the TotalSegmentator pancreas without tumor for the 4 LOW_ORGAN cases."),
    ("Source", "DiNTS / nnU-Net", "Each model after the same 13-B clean-up (pieces within 10 mm of the TotalSegmentator pancreas, tumor specks < 0.05 mL removed, holes filled)."),
    ("Column", "found", "Yes if the mask contains at least one voxel of that structure."),
    ("Column", "volume_ml", "Number of voxels x voxel volume."),
    ("Column", "lesions", "Separate tumor pieces (26-connected components)."),
    ("Column", "largest_diameter_mm", "Longest in-plane diameter of the largest lesion, on its axial slice with the largest area (as a radiologist measures it)."),
    ("Column", "slices K top -> bottom", "Axial slice index (K in Slicer's Data Probe, 0-based) of the first and last slice containing the structure."),
    ("Column", "S top -> bottom (mm)", "The same slices as positions in mm, the number shown on Slicer's axial slice slider. Type it into the slider box to jump there."),
    ("Column", "n_slices / extent_mm", "Number of axial slices containing the structure and its top-to-bottom length."),
    ("Column", "confidence", "Exp 16 level from DiNTS vs nnU-Net agreement: HIGH, MEDIUM, LOW_TUMOR_DISAGREE, LOW_ORGAN_DISAGREE."),
    ("Note", "Grade / Ki-67", "From the TCIA clinical sheet. Do not share this workbook with the radiologist (the review is blinded)."),
    ("Note", "Model output", "These are model results, not ground truth, until the radiologist's corrections are compared (Exp 17B)."),
]


def load(path):

    img = nib.load(str(path))

    return np.rint(np.asanyarray(img.dataobj)).astype(np.uint8), img


def clean(raw, spacing, ts_pancreas, voxel_ml):
    """The 13-B clean-up, exactly as in Exp 17A."""

    label, _ = keep_anchored(raw, spacing, ts_pancreas)

    return fill_holes(remove_small_tumor(label, voxel_ml)[0])[0]


def axial_axis(img):

    return next(axis for axis, code in enumerate(nib.aff2axcodes(img.affine)) if code in "SI")


def s_position(img, axis, k, center):
    """S coordinate (mm, RAS) of axial slice k, taken at the structure's centre."""

    index = list(center) + [1.0]

    index[axis] = k

    return float((img.affine @ np.array(index))[2])


def slice_range(mask, img, axis):
    """K and S of the top and bottom slice, number of slices and extent in mm."""

    others = tuple(a for a in range(3) if a != axis)

    ks = np.flatnonzero(mask.any(axis=others))

    center = np.argwhere(mask).mean(axis=0)

    ends = sorted(((s_position(img, axis, k, center), int(k)) for k in (ks[0], ks[-1])), reverse=True)

    (s_top, k_top), (s_bottom, k_bottom) = ends

    return {
        "K top -> bottom": f"{k_top} -> {k_bottom}",
        "S top -> bottom (mm)": f"{s_top:.1f} -> {s_bottom:.1f}",
        "n_slices": int(len(ks)),
        "extent_mm": round(s_top - s_bottom, 1),
    }


def longest_axial_diameter(mask, axis, spacing):

    others = tuple(a for a in range(3) if a != axis)

    plane = np.take(mask, int(mask.sum(axis=others).argmax()), axis=axis)

    inplane = np.array([spacing[a] for a in others])

    border = plane & ~ndimage.binary_erosion(plane)

    points = np.argwhere(border) * inplane

    # centre-to-centre distance plus one pixel, so a 1-pixel lesion measures one pixel
    return float(pdist(points).max() if len(points) > 1 else 0.0) + float(inplane.mean())


def describe(label, img, spacing, voxel_ml, patient, source):
    """One detail row for the source, plus one row per tumor lesion."""

    axis = axial_axis(img)

    row = {"patient": patient, "source": source}

    lesion_rows = []

    for name, value in (("pancreas", PANCREAS), ("tumor", TUMOR)):

        mask = label == value

        row[f"{name}_found"] = "Yes" if mask.any() else "No"

        row[f"{name}_volume_ml"] = round(float(mask.sum() * voxel_ml), 2)

        if name == "pancreas":

            row["pancreas_pieces"] = int(ndimage.label(mask, structure=STRUCTURE)[1])

        if not mask.any():

            continue

        for key, value_ in slice_range(mask, img, axis).items():

            row[f"{name} {key}"] = value_

    tumor = label == TUMOR

    components, number = ndimage.label(tumor, structure=STRUCTURE)

    row["tumor_lesions"] = int(number)

    if number:

        sizes = np.bincount(components.ravel())[1:]

        for lesion_id in np.argsort(sizes)[::-1] + 1:

            lesion = components == lesion_id

            lesion_rows.append({
                "patient": patient,
                "source": source,
                "lesion": len(lesion_rows) + 1,
                "volume_ml": round(float(lesion.sum() * voxel_ml), 2),
                "largest_diameter_mm": round(longest_axial_diameter(lesion, axis, spacing), 1),
                **slice_range(lesion, img, axis),
            })

        largest = lesion_rows[0]

        row["largest_lesion_ml"] = largest["volume_ml"]

        row["largest_diameter_mm"] = largest["largest_diameter_mm"]

        row["small_tumor_2cm"] = "Yes" if largest["largest_diameter_mm"] <= SMALL_TUMOR_MM else "No"

    return row, lesion_rows


def patient_masks(patient, with_returned):

    folder = PACKAGE / "Cases" / patient

    start, img = load(folder / "start_mask.nii.gz")

    spacing = np.array(img.header.get_zooms()[:3], dtype=float)

    voxel_ml = float(np.prod(spacing) / 1000)

    ts_pancreas = load(folder / "ref_totalseg_pancreas.nii.gz")[0] > 0

    masks = {
        "Pipeline": start,
        "DiNTS": load(folder / "ref_dints.nii.gz")[0],
        "nnU-Net": clean(load(folder / "ref_nnunet.nii.gz")[0], spacing, ts_pancreas, voxel_ml),
    }

    returned = PACKAGE / "Returned" / f"{patient}_final.nii.gz"

    if with_returned and returned.exists():

        masks["Radiologist"] = load(returned)[0]

    return masks, img, spacing, voxel_ml


def summarise(details, overview):

    rows = []

    for source, table in details.groupby("source", sort=False):

        tumors = table[table.tumor_found == "Yes"]

        rows.append({
            "source": source,
            "patients": len(table),
            "pancreas found": int((table.pancreas_found == "Yes").sum()),
            "median pancreas mL": round(table.loc[table.pancreas_found == "Yes", "pancreas_volume_ml"].median(), 1),
            "tumor found": len(tumors),
            "more than one lesion": int((table.tumor_lesions > 1).sum()),
            "median tumor mL (found)": round(tumors.tumor_volume_ml.median(), 2) if len(tumors) else None,
            "median largest diameter mm": round(tumors.largest_diameter_mm.median(), 1) if len(tumors) else None,
            "largest lesion <= 2 cm": int((tumors.small_tumor_2cm == "Yes").sum()),
        })

    by_grade = (
        overview[overview["tumor found"] == "Yes"]
        .groupby("grade group")
        .agg(patients=("patient", "size"), median_tumor_ml=("tumor mL", "median"), median_diameter_mm=("largest diameter mm", "median"))
        .round(1)
        .reset_index()
    )

    return pd.DataFrame(rows), by_grade


def style(writer):

    header_fill = PatternFill("solid", fgColor="DDDDDD")

    for sheet in writer.book.worksheets:

        for cell in sheet[1]:

            cell.font = Font(bold=True)

            cell.fill = header_fill

            cell.alignment = Alignment(wrap_text=True, vertical="top")

        for column in sheet.columns:

            width = max(len(str(cell.value)) if cell.value is not None else 0 for cell in column)

            sheet.column_dimensions[column[0].column_letter].width = min(max(10, width + 2), 60)

        sheet.freeze_panes = "B2" if sheet.title != "Read me" else "A2"


def main():

    with_returned = "--with-returned" in sys.argv

    patients = sorted(path.name for path in (PACKAGE / "Cases").iterdir() if path.is_dir())

    confidence = pd.read_csv(PACKAGE_TABLE).set_index("patient")["confidence"]

    clinical = pd.read_csv(CASE_TABLE).set_index("patient")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("EXPERIMENT 17D")
    print("MASK SUMMARY PER PATIENT")
    print("=" * 80)

    details, lesions, overview = [], [], []

    for number, patient in enumerate(patients, start=1):

        masks, img, spacing, voxel_ml = patient_masks(patient, with_returned)

        rows = {}

        for source, label in masks.items():

            row, lesion_rows = describe(label, img, spacing, voxel_ml, patient, source)

            rows[source] = row

            details.append(row)

            lesions.extend(lesion_rows)

        pipeline = rows["Pipeline"]

        overview.append({
            "patient": patient,
            "confidence": confidence[patient],
            "grade": int(clinical.loc[patient, "tumor_grade"]),
            "grade group": "G1" if clinical.loc[patient, "tumor_grade"] == 1 else "G2/G3",
            "Ki-67 %": clinical.loc[patient, "ki67_index"],
            "slice thickness mm": round(float(spacing[axial_axis(img)]), 2),
            "contrast phase": clinical.loc[patient, "totalseg_phase"],
            "pancreas found": pipeline["pancreas_found"],
            "pancreas mL": pipeline["pancreas_volume_ml"],
            "pancreas slices K": pipeline.get("pancreas K top -> bottom", ""),
            "pancreas S mm": pipeline.get("pancreas S top -> bottom (mm)", ""),
            "tumor found": pipeline["tumor_found"],
            "lesions": pipeline["tumor_lesions"],
            "tumor mL": pipeline["tumor_volume_ml"],
            "largest diameter mm": pipeline.get("largest_diameter_mm"),
            "tumor slices K": pipeline.get("tumor K top -> bottom", ""),
            "tumor S mm": pipeline.get("tumor S top -> bottom (mm)", ""),
            **{f"{source} tumor mL": row["tumor_volume_ml"] for source, row in rows.items() if source != "Pipeline"},
        })

        print(
            f"[{number:02d}/{len(patients)}] {patient}: pancreas {pipeline['pancreas_volume_ml']} mL, "
            f"tumor {pipeline['tumor_volume_ml']} mL in {pipeline['tumor_lesions']} lesion(s)"
            + (f", {pipeline['largest_diameter_mm']} mm" if pipeline["tumor_lesions"] else ""),
            flush=True,
        )

    overview = pd.DataFrame(overview)

    details = pd.DataFrame(details)

    lesions = pd.DataFrame(lesions)

    summary, by_grade = summarise(details, overview)

    workbook = OUTPUT_ROOT / "Phase2_Experiment17D_MaskSummary.xlsx"

    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:

        overview.to_excel(writer, sheet_name="Overview", index=False)

        for source, table in details.groupby("source", sort=False):

            table.drop(columns="source").to_excel(writer, sheet_name=source, index=False)

        lesions.to_excel(writer, sheet_name="Lesions", index=False)

        summary.to_excel(writer, sheet_name="Summary", index=False)

        by_grade.to_excel(writer, sheet_name="Summary", index=False, startrow=len(summary) + 3)

        writer.book["Summary"].cell(row=len(summary) + 3, column=1, value="Pipeline tumor size by grade group (patients with a tumor found)").font = Font(bold=True)

        pd.DataFrame(README, columns=["Type", "Name", "Meaning"]).to_excel(writer, sheet_name="Read me", index=False)

        style(writer)

    overview.to_csv(OUTPUT_ROOT / "Phase2_Experiment17D_Overview.csv", index=False, encoding="utf-8-sig")

    lesions.to_csv(OUTPUT_ROOT / "Phase2_Experiment17D_Lesions.csv", index=False, encoding="utf-8-sig")

    text = "\n".join([
        "EXPERIMENT 17D - MASK SUMMARY",
        "=" * 80,
        f"Workbook: {workbook}",
        f"Radiologist masks included: {'yes' if with_returned else 'no'}",
        "",
        summary.to_string(index=False),
        "",
        "Pipeline tumor size by grade group:",
        by_grade.to_string(index=False),
    ])

    (OUTPUT_ROOT / "Phase2_Experiment17D_Summary.txt").write_text(text, encoding="utf-8")

    print()
    print(text)


if __name__ == "__main__":

    main()
