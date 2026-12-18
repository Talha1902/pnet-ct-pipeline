"""Experiment 18A - which public PanTS cases are useful for fine-tuning on pNET.

PanTS (JHU, NeurIPS 2025, CC BY-NC-ND) has 9,901 public CTs with pancreas and tumor
masks. Its metadata has no tumor type (pNET, PDAC, ...), so this script reads the
metadata only and selects candidates:

    tumor case         tumor? = 1
    no MSD overlap     not from Memorial Sloan Kettering, the source of MSD Task07 that
                       our DiNTS and nnU-Net models were trained on
    contrast CT        arterial or venous phase (pNETs show their enhancement only there)
    thin slices        <= 3 mm (Exp 15: tumor Dice falls from 0.89 to 0.54 above 3 mm)

and ranks them by how pNET-like the lesion is in the automatic report:

    A  pNET-like       at least one lesion brighter than the pancreas (hyperattenuating)
    B  unknown         the report describes no lesion; to be measured from the masks (18B)
    C  PDAC-like       lesions only darker than or equal to the pancreas

The images come in 10 archives of 28-37 GB (1,000 cases each), so the download plan
lists the archives holding the candidates. Nothing but the metadata (1.3 MB) is
downloaded here.

Usage:
    python Task_18A_PanTS_Selection.py
"""
from pathlib import Path
import re
import urllib.request

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

ROOT = Path(__file__).resolve().parents[3]

PANTS = ROOT / "External_Data" / "PanTS"

METADATA = PANTS / "metadata.xlsx"

METADATA_URL = "https://huggingface.co/datasets/BodyMaps/PanTSMini/resolve/main/metadata.xlsx?download=true"

ARCHIVE_URL = "https://huggingface.co/datasets/BodyMaps/PanTSMini/resolve/main/{}?download=true"

OUTPUT_ROOT = ROOT / "Results" / "_Phase3_Experiment18A_PanTS_Selection"

MAX_SLICE_MM = 3.0

CONTRAST_PHASES = ("Arterial", "Venous")

# MSD Task07 Pancreas comes from Memorial Sloan Kettering
MSD_SOURCE = "Memorial Sloan Kettering"

LESION = re.compile(
    r"Pancreas lesion \d+:\s*Location:\s*(?P<location>[^.]*)\.\s*"
    r"Size:\s*(?P<size>[\d.]+ x [\d.]+) cm[^.]*\.\s*Volume:\s*(?P<volume>[\d.]+) cc\.\s*"
    r"Enhancement relative to pancreas:\s*(?P<enhancement>\w+)"
)

RANKS = {
    "A": "pNET-like: at least one hyperattenuating lesion",
    "B": "unknown: no lesion described in the report",
    "C": "PDAC-like: only hypo- or isoattenuating lesions",
}

README = [
    ("Sheet", "Candidates", "Tumor cases that pass all filters, rank A first. These are the cases to download."),
    ("Sheet", "All tumor cases", "Every PanTS case with tumor? = 1 and the reason it was kept or excluded."),
    ("Sheet", "Download plan", "Image archives holding the candidates, with size and number of candidates per archive."),
    ("Sheet", "Summary", "How many tumor cases each filter removes, and the candidates per rank."),
    ("Column", "archive", "Image archive (tar.gz on Hugging Face BodyMaps/PanTSMini) that contains the case."),
    ("Column", "slice mm", "Slice spacing (z) from the metadata."),
    ("Column", "lesions in report", "Pancreatic lesions described in the PanTS automatic structured report."),
    ("Column", "enhancement", "Lesion brightness relative to the pancreas from the report; pNETs are usually hyperattenuating."),
    ("Column", "largest lesion cm / cc", "Largest reported lesion: in-plane size and volume."),
    ("Column", "excluded because", "First filter the case failed: MSD overlap, phase, slice thickness."),
    ("Rank", "A / B / C", "; ".join(f"{key} = {value}" for key, value in RANKS.items())),
    ("Note", "Tumor type", "PanTS gives no histology. Rank A is a likelihood from the report, not a diagnosis."),
    ("Note", "Phase", "The phase column is PanTS's own estimate; some tumor scans labelled non-contrast may be mislabelled."),
    ("Note", "License", "CC BY-NC-ND 4.0: research use only, cite Li et al., NeurIPS 2025."),
]


def fetch_metadata():

    if not METADATA.exists():

        PANTS.mkdir(parents=True, exist_ok=True)

        print(f"Downloading PanTS metadata to {METADATA}")

        urllib.request.urlretrieve(METADATA_URL, METADATA)

    return pd.read_excel(METADATA)


def archive_of(case_id):

    number = int(case_id.split("_")[1])

    if number > 9000:

        return "PanTSMini_ImageTe_00009001_00009901.tar.gz"

    first = (number - 1) // 1000 * 1000 + 1

    return f"PanTSMini_ImageTr_{first:08d}_{first + 999:08d}.tar.gz"


def slice_mm(spacing):

    return float(str(spacing).strip("()").split(",")[-1])


def lesions_of(report):

    return [match.groupdict() for match in LESION.finditer(str(report).replace("_x000D_", ""))]


def rank_of(lesions):

    if not lesions:

        return "B"

    return "A" if any(lesion["enhancement"] == "Hyperattenuating" for lesion in lesions) else "C"


def exclusion(row):

    if MSD_SOURCE in str(row["site detail"]):

        return "MSD overlap (Memorial Sloan Kettering)"

    if row["ct phase"] not in CONTRAST_PHASES:

        return f"phase: {row['ct phase']}"

    if row["slice mm"] > MAX_SLICE_MM:

        return f"slices > {MAX_SLICE_MM:g} mm"

    return ""


def describe(row):

    lesions = lesions_of(row["structured report"])

    largest = max(lesions, key=lambda lesion: float(lesion["volume"]), default=None)

    return {
        "PanTS ID": row["PanTS ID"],
        "archive": archive_of(row["PanTS ID"]),
        "split": "test" if int(row["PanTS ID"].split("_")[1]) > 9000 else "train",
        "ct phase": row["ct phase"],
        "slice mm": row["slice mm"],
        "sex": row["sex"],
        "age": row["age"],
        "site nationality": row["site nationality"],
        "site detail": row["site detail"],
        "lesions in report": len(lesions),
        "enhancement": "; ".join(sorted({lesion["enhancement"] for lesion in lesions})),
        "locations": "; ".join(sorted({lesion["location"] for lesion in lesions})),
        "largest lesion cm": largest["size"] if largest else "",
        "largest lesion cc": float(largest["volume"]) if largest else None,
        "rank": rank_of(lesions),
        "excluded because": exclusion(row),
    }


def summarise(tumors, candidates):

    steps = [("PanTS public cases", None), ("tumor? = 1", len(tumors))]

    remaining = tumors

    for label, keep in [
        ("not from Memorial Sloan Kettering (MSD)", lambda t: ~t["site detail"].astype(str).str.contains(MSD_SOURCE, regex=False)),
        (f"arterial or venous phase", lambda t: t["ct phase"].isin(CONTRAST_PHASES)),
        (f"slices <= {MAX_SLICE_MM:g} mm", lambda t: t["slice mm"] <= MAX_SLICE_MM),
    ]:

        remaining = remaining[keep(remaining)]

        steps.append((label, len(remaining)))

    funnel = pd.DataFrame(steps, columns=["filter", "cases left"])

    by_rank = (
        candidates.groupby("rank")
        .agg(cases=("PanTS ID", "size"), median_lesion_cc=("largest lesion cc", "median"))
        .round(1)
        .reset_index()
    )

    by_rank.insert(1, "meaning", by_rank["rank"].map(RANKS))

    return funnel, by_rank


def download_plan(candidates):

    sizes = {}

    try:

        with urllib.request.urlopen("https://huggingface.co/api/datasets/BodyMaps/PanTSMini/tree/main", timeout=30) as response:

            sizes = {item["path"]: round(item.get("size", 0) / 1e9, 1) for item in pd.read_json(response).to_dict("records")}

    except OSError as error:

        print(f"Archive sizes not available ({error}); the plan is written without them.")

    plan = (
        candidates.groupby("archive")
        .agg(candidates=("PanTS ID", "size"), rank_A=("rank", lambda r: int((r == "A").sum())), rank_B=("rank", lambda r: int((r == "B").sum())))
        .reset_index()
    )

    plan.insert(1, "size GB", plan["archive"].map(sizes))

    plan["url"] = plan["archive"].map(ARCHIVE_URL.format)

    return plan.sort_values(["rank_A", "candidates"], ascending=False)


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

    print("=" * 80)
    print("EXPERIMENT 18A")
    print("PanTS CANDIDATES FOR pNET FINE-TUNING")
    print("=" * 80)

    metadata = fetch_metadata()

    metadata["slice mm"] = metadata["spacing"].map(slice_mm)

    tumors = metadata[metadata["tumor?"] == 1].copy()

    table = pd.DataFrame([describe(row) for _, row in tumors.iterrows()])

    candidates = table[table["excluded because"] == ""].sort_values(["rank", "largest lesion cc"], ascending=[True, False])

    funnel, by_rank = summarise(tumors, candidates)

    funnel.loc[0, "cases left"] = len(metadata)

    plan = download_plan(candidates)

    workbook = OUTPUT_ROOT / "Phase3_Experiment18A_PanTS_Selection.xlsx"

    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:

        candidates.to_excel(writer, sheet_name="Candidates", index=False)

        table.to_excel(writer, sheet_name="All tumor cases", index=False)

        plan.to_excel(writer, sheet_name="Download plan", index=False)

        funnel.to_excel(writer, sheet_name="Summary", index=False)

        by_rank.to_excel(writer, sheet_name="Summary", index=False, startrow=len(funnel) + 3)

        writer.book["Summary"].cell(row=len(funnel) + 3, column=1, value="Candidates by rank").font = Font(bold=True)

        pd.DataFrame(README, columns=["Type", "Name", "Meaning"]).to_excel(writer, sheet_name="Read me", index=False)

        style(writer)

    candidates.to_csv(OUTPUT_ROOT / "Phase3_Experiment18A_Candidates.csv", index=False, encoding="utf-8-sig")

    text = "\n".join([
        "EXPERIMENT 18A - PanTS CANDIDATES FOR pNET FINE-TUNING",
        "=" * 80,
        f"Workbook: {workbook}",
        "",
        funnel.to_string(index=False),
        "",
        "Candidates by rank:",
        by_rank.to_string(index=False),
        "",
        "Download plan (archives holding candidates):",
        plan.drop(columns="url").to_string(index=False),
    ])

    (OUTPUT_ROOT / "Phase3_Experiment18A_Summary.txt").write_text(text, encoding="utf-8")

    print()
    print(text)


if __name__ == "__main__":
    main()
