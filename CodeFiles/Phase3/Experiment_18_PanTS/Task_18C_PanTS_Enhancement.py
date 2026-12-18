"""Experiment 18C - how pNET-like is each downloaded PanTS lesion?

pNETs are usually hypervascular: brighter than the pancreas on contrast CT, while PDAC
is usually darker. PanTS gives no tumor type and its report describes the lesion for
only 66 of the 330 candidates, so the brightness is measured here from the masks:

    lesion HU       median HU inside the largest pancreatic lesion
    pancreas HU     median HU of the pancreas without the lesion
    difference      lesion - pancreas
    enhancement     hyper (>= +10 HU), iso (-10 .. +10), hypo (<= -10)

The fine-tuning set is every complete candidate; the pNET-like subset (hyper) is
reported separately so the fine-tuned model can be judged on it.

Usage (after 18B has finished):
    python Task_18C_PanTS_Enhancement.py
"""
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[3]

PANTS = ROOT / "External_Data" / "PanTS"

CANDIDATES = ROOT / "Results" / "_Phase3_Experiment18A_PanTS_Selection" / "Phase3_Experiment18A_Candidates.csv"

OUTPUT_ROOT = ROOT / "Results" / "_Phase3_Experiment18C_PanTS_Enhancement"

# +-10 HU separates hyper-, iso- and hypoattenuating lesions
ENHANCEMENT_HU = 10.0

STRUCTURE = np.ones((3, 3, 3), dtype=bool)

README = [
    ("Sheet", "Cases", "One row per downloaded candidate with the measured lesion and pancreas HU."),
    ("Sheet", "Summary", "Measured enhancement against the 18A report rank, and the pNET-like subset."),
    ("Column", "lesion HU / pancreas HU", "Median HU inside the largest lesion / inside the pancreas without any lesion."),
    ("Column", "difference HU", "Lesion minus pancreas. pNETs are usually positive (brighter), PDAC negative."),
    ("Column", "enhancement", f"hyper >= +{ENHANCEMENT_HU:g} HU, hypo <= -{ENHANCEMENT_HU:g} HU, iso in between."),
    ("Column", "report rank", "18A rank from the PanTS report: A pNET-like, B not described, C PDAC-like."),
    ("Column", "lesions / lesion mL / largest mL", "Separate lesion pieces (26-connected), their total volume and the largest one."),
    ("Note", "Tumor type", "Brightness is a likelihood, not a diagnosis: some pNETs are iso- or hypoattenuating."),
]


def load(path):

    img = nib.load(str(path))

    return np.asanyarray(img.dataobj), img


def measure(case):

    ct, img = load(PANTS / "Images" / case / "ct.nii.gz")

    pancreas = load(PANTS / "Labels" / case / "pancreas.nii.gz")[0] > 0

    lesion = load(PANTS / "Labels" / case / "pancreatic_lesion.nii.gz")[0] > 0

    voxel_ml = float(np.prod(img.header.get_zooms()[:3])) / 1000.0

    row = {"PanTS ID": case, "pancreas mL": round(pancreas.sum() * voxel_ml, 1)}

    components, count = ndimage.label(lesion, structure=STRUCTURE)

    row["lesions"] = count

    row["lesion mL"] = round(lesion.sum() * voxel_ml, 2)

    parenchyma = pancreas & ~lesion

    if count == 0 or not parenchyma.any():

        row["enhancement"] = "no lesion in mask" if count == 0 else "no pancreas in mask"

        return row

    sizes = ndimage.sum(lesion, components, index=range(1, count + 1))

    largest = components == int(np.argmax(sizes)) + 1

    row["largest mL"] = round(largest.sum() * voxel_ml, 2)

    row["lesion HU"] = round(float(np.median(ct[largest])), 1)

    row["pancreas HU"] = round(float(np.median(ct[parenchyma])), 1)

    difference = row["lesion HU"] - row["pancreas HU"]

    row["difference HU"] = round(difference, 1)

    row["enhancement"] = "hyper" if difference >= ENHANCEMENT_HU else "hypo" if difference <= -ENHANCEMENT_HU else "iso"

    return row


def complete(case):

    return all(path.exists() for path in (
        PANTS / "Images" / case / "ct.nii.gz",
        PANTS / "Labels" / case / "pancreas.nii.gz",
        PANTS / "Labels" / case / "pancreatic_lesion.nii.gz",
    ))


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

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    candidates = pd.read_csv(CANDIDATES)

    cases = [case for case in candidates["PanTS ID"] if complete(case)]

    print("=" * 80)
    print("EXPERIMENT 18C")
    print(f"PanTS LESION ENHANCEMENT - {len(cases)} of {len(candidates)} candidates downloaded")
    print("=" * 80)

    rows = []

    for number, case in enumerate(cases, start=1):

        row = measure(case)

        rows.append(row)

        print(f"[{number:03d}/{len(cases)}] {case}: {row['enhancement']}"
              + (f" ({row['difference HU']:+.0f} HU)" if "difference HU" in row else ""), flush=True)

    measured = pd.DataFrame(rows)

    report = candidates.set_index("PanTS ID")[["rank", "enhancement", "ct phase", "slice mm", "split"]]

    report.columns = ["report rank", "report enhancement", "ct phase", "slice mm", "split"]

    table = measured.join(report, on="PanTS ID")

    table["pNET-like"] = np.where(table["enhancement"] == "hyper", "Yes", "No")

    by_rank = pd.crosstab(table["report rank"], table["enhancement"], margins=True, margins_name="total")

    by_phase = pd.crosstab(table["ct phase"], table["enhancement"], margins=True, margins_name="total")

    workbook = OUTPUT_ROOT / "Phase3_Experiment18C_PanTS_Enhancement.xlsx"

    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:

        table.to_excel(writer, sheet_name="Cases", index=False)

        by_rank.to_excel(writer, sheet_name="Summary")

        by_phase.to_excel(writer, sheet_name="Summary", startrow=len(by_rank) + 4)

        writer.book["Summary"].cell(row=len(by_rank) + 4, column=1, value="Measured enhancement by contrast phase").font = Font(bold=True)

        pd.DataFrame(README, columns=["Type", "Name", "Meaning"]).to_excel(writer, sheet_name="Read me", index=False)

        style(writer)

    table.to_csv(OUTPUT_ROOT / "Phase3_Experiment18C_Cases.csv", index=False, encoding="utf-8-sig")

    text = "\n".join([
        "EXPERIMENT 18C - PanTS LESION ENHANCEMENT",
        "=" * 80,
        f"Workbook: {workbook}",
        f"Cases measured: {len(table)} of {len(candidates)} candidates",
        f"pNET-like (hyper, >= +{ENHANCEMENT_HU:g} HU): {(table['pNET-like'] == 'Yes').sum()}",
        "",
        "Measured enhancement (columns) by 18A report rank (rows):",
        by_rank.to_string(),
        "",
        "Measured enhancement by contrast phase:",
        by_phase.to_string(),
    ])

    (OUTPUT_ROOT / "Phase3_Experiment18C_Summary.txt").write_text(text, encoding="utf-8")

    print()
    print(text)


if __name__ == "__main__":
    main()
