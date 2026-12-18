"""Experiment 18B - download the PanTS candidates selected in 18A, and nothing else.

The PanTS images come in 10 archives of 28-37 GB (1,000 cases each) and the labels in
one 15.6 GB archive. Each archive is streamed and decompressed on the fly; only the
files of the 18A candidates are written to disk:

    External_Data/PanTS/Images/PanTS_xxxxxxxx/ct.nii.gz
    External_Data/PanTS/Labels/PanTS_xxxxxxxx/pancreas.nii.gz
    External_Data/PanTS/Labels/PanTS_xxxxxxxx/pancreatic_lesion.nii.gz

Files that already exist are skipped, so a job can be restarted. Runs on a compute node
(the login node cannot reach huggingface.co or cs.jhu.edu).

Usage:
    python Task_18B_PanTS_Download.py 0      # labels archive
    python Task_18B_PanTS_Download.py 1..10  # image archive number n of the 18A download plan
    python Task_18B_PanTS_Download.py check  # count what is on disk, write the summary
"""
from pathlib import Path
import re
import sys
import tarfile
import time
import urllib.request

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

PANTS = ROOT / "External_Data" / "PanTS"

SELECTION = ROOT / "Results" / "_Phase3_Experiment18A_PanTS_Selection"

CANDIDATES = SELECTION / "Phase3_Experiment18A_Candidates.csv"

OUTPUT_ROOT = ROOT / "Results" / "_Phase3_Experiment18B_PanTS_Download"

LABELS_URL = "https://www.cs.jhu.edu/~zongwei/dataset/PanTSMini_Label.tar.gz"

ARCHIVE_URL = "https://huggingface.co/datasets/BodyMaps/PanTSMini/resolve/main/{}?download=true"

# only the structures we fine-tune on
LABELS_KEPT = ("pancreas.nii.gz", "pancreatic_lesion.nii.gz")

MEMBER = re.compile(r"(PanTS_\d{8})/(?:segmentations/)?([^/]+\.nii\.gz)$")


def candidates():

    return pd.read_csv(CANDIDATES)


def archives(table):

    return sorted(table["archive"].unique())


def target(case, filename):

    folder = "Images" if filename == "ct.nii.gz" else "Labels"

    return PANTS / folder / case / filename


def wanted(case, filename, cases, labels):

    if case not in cases:

        return False

    return filename in LABELS_KEPT if labels else filename == "ct.nii.gz"


def stream(url, cases, labels):

    print(f"Streaming {url}", flush=True)

    start, written, skipped, seen = time.time(), 0, 0, 0

    request = urllib.request.Request(url, headers={"User-Agent": "thesis-download"})

    with urllib.request.urlopen(request, timeout=120) as response, tarfile.open(fileobj=response, mode="r|gz") as archive:

        for member in archive:

            match = MEMBER.search(member.name)

            if not member.isfile() or not match:

                continue

            seen += 1

            case, filename = match.groups()

            if not wanted(case, filename, cases, labels):

                continue

            path = target(case, filename)

            if path.exists() and path.stat().st_size == member.size:

                skipped += 1

                continue

            path.parent.mkdir(parents=True, exist_ok=True)

            partial = path.with_name(path.name + ".part")

            with archive.extractfile(member) as source, open(partial, "wb") as handle:

                while chunk := source.read(1 << 20):

                    handle.write(chunk)

            partial.replace(path)

            written += 1

            print(f"  {case}/{filename} ({member.size / 1e6:.1f} MB)", flush=True)

    minutes = (time.time() - start) / 60

    print(f"Done in {minutes:.0f} min: {written} written, {skipped} already present, {seen} files in the archive.", flush=True)


def check(table):

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    rows = []

    for case, rank, archive in table[["PanTS ID", "rank", "archive"]].itertuples(index=False):

        row = {"PanTS ID": case, "rank": rank, "archive": archive}

        for filename in ("ct.nii.gz", *LABELS_KEPT):

            path = target(case, filename)

            row[filename] = round(path.stat().st_size / 1e6, 1) if path.exists() else None

        row["complete"] = "Yes" if all(row[name] is not None for name in ("ct.nii.gz", *LABELS_KEPT)) else "No"

        rows.append(row)

    status = pd.DataFrame(rows)

    status.to_csv(OUTPUT_ROOT / "Phase3_Experiment18B_Download_Status.csv", index=False, encoding="utf-8-sig")

    by_rank = status.groupby("rank").agg(candidates=("PanTS ID", "size"), complete=("complete", lambda c: int((c == "Yes").sum())))

    sizes = status[["ct.nii.gz", *LABELS_KEPT]].sum().sum() / 1e3

    text = "\n".join([
        "EXPERIMENT 18B - PanTS DOWNLOAD STATUS",
        "=" * 80,
        f"Data folder: {PANTS}",
        f"Candidates complete (CT + pancreas + lesion): {(status.complete == 'Yes').sum()} / {len(status)}",
        f"Size on disk: {sizes:.1f} GB",
        "",
        by_rank.to_string(),
        "",
        "Missing:",
        status.loc[status.complete == "No", "PanTS ID"].to_string(index=False) if (status.complete == "No").any() else "none",
    ])

    (OUTPUT_ROOT / "Phase3_Experiment18B_Summary.txt").write_text(text, encoding="utf-8")

    print(text)


def main():

    table = candidates()

    cases = set(table["PanTS ID"])

    print("=" * 80)
    print("EXPERIMENT 18B")
    print(f"PanTS DOWNLOAD - {len(cases)} candidates from 18A")
    print("=" * 80)

    task = sys.argv[1] if len(sys.argv) > 1 else "check"

    if task == "check":

        check(table)

    elif task == "0":

        stream(LABELS_URL, cases, labels=True)

    else:

        archive = archives(table)[int(task) - 1]

        stream(ARCHIVE_URL.format(archive), set(table.loc[table.archive == archive, "PanTS ID"]), labels=False)


if __name__ == "__main__":
    main()
