"""Thesis Fig. (Chapter 2) - arterial vs portal-venous contrast phase, one CTpred patient each.

Read-only: uses the Exp 10D baseline CTs, the Exp 12B TotalSegmentator ROI masks and the
Exp 12B phase table. Writes only to ThesisWriting/figures/.

Case choice (automatic, printed):
  - phase where the HU rule (contrast_phase_image) and TotalSegmentator (totalseg_phase) agree
  - failure cases PAN_02, 08, 13, 14 excluded
  - candidates are listed with their largest single-slice pancreas area; the shown patients
    are fixed in CHOSEN after visual review: PAN_32 (arterial; aorta ~300 HU, clear
    corticomedullary kidneys) and PAN_20 (portal-venous; homogeneous liver/kidney enhancement).
    The largest-area arterial case (PAN_34) was not used: its aorta (~180 HU) is no brighter
    than PAN_20's, so the pair would not show the phase difference; PAN_22 has extensive liver
    metastases and PAN_38 a small pancreas at the edge of the field of view.
Slice: the slice with the largest pancreas area in the TotalSegmentator mask.
Display: W 400 / L 40 (-160..240 HU), radiological view (patient's right on image left),
anterior up, the same physical field of view for both panels; thin yellow pancreas contour.
HU reported: mean inside the TotalSegmentator aorta / pancreas mask on the shown slice,
after a 1-voxel in-plane erosion to avoid partial-volume edges.

Usage:  python CodeFiles/Thesis_Figures/Fig_contrast_phases.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CT_ROOT = ROOT / "Results" / "_Phase2_Experiment10D_Baseline_NIfTI"
PHASE_DIR = ROOT / "Results" / "_Phase2_Experiment12B_ContrastPhase"
PHASE_CSV = PHASE_DIR / "Phase2_Experiment12B_ContrastPhase.csv"
OUT_DIR = ROOT / "ThesisWriting" / "figures"

EXCLUDE = {"PAN_02", "PAN_08", "PAN_13", "PAN_14"}

CHOSEN = {"arterial": "PAN_32", "portal": "PAN_20"}

# TotalSegmentator v2 "total" label values (checked against the files)
SPLEEN, KIDNEY_R, KIDNEY_L, LIVER, PANCREAS, AORTA = 1, 2, 3, 5, 7, 52

WINDOW = (-160, 240)          # W 400 / L 40
FOV_MM = (300.0, 210.0)       # width (L-R) x height (A-P) of each panel
CONTOUR = "#FFD400"


def load(path, integer=False):
    img = nib.as_closest_canonical(nib.load(str(path)))
    data = np.asanyarray(img.dataobj)
    return (np.rint(data).astype(np.int16) if integer else data.astype(np.float32)), img


def pancreas_area_per_slice(seg, spacing):
    return (seg == PANCREAS).sum(axis=(0, 1)) * spacing[0] * spacing[1]


def candidates(table, rule_phase, ts_prefix):
    agree = table[(table.contrast_phase_image == rule_phase) & table.totalseg_phase.str.startswith(ts_prefix)]
    return [p for p in agree.patient if p not in EXCLUDE]


def best_case(patients):
    best = None
    for patient in patients:
        seg, img = load(PHASE_DIR / patient / "totalseg_roi.nii.gz", integer=True)
        area = pancreas_area_per_slice(seg, img.header.get_zooms()[:3])
        z = int(np.argmax(area))
        print(f"    {patient}: max pancreas area {area[z]:.0f} mm2 at slice {z}")
        if best is None or area[z] > best[2]:
            best = (patient, z, float(area[z]))
    return best


def mean_hu(ct2d, seg2d, label):
    mask = seg2d == label
    eroded = ndimage.binary_erosion(mask, iterations=1)
    use = eroded if eroded.sum() >= 20 else mask
    return float(ct2d[use].mean()), int(use.sum())


def panel(ax, patient, z, title):
    ct, img = load(CT_ROOT / patient / "baseline_ct.nii.gz")
    seg, _ = load(PHASE_DIR / patient / "totalseg_roi.nii.gz", integer=True)
    if seg.shape != ct.shape:
        raise ValueError(f"{patient}: seg {seg.shape} vs CT {ct.shape}")
    sx, sy = (float(v) for v in img.header.get_zooms()[:2])
    ct2d, seg2d = ct[:, :, z], seg[:, :, z]

    hu = {name: mean_hu(ct2d, seg2d, label)[0] for name, label in [("aorta", AORTA), ("pancreas", PANCREAS)]}

    # centre the field of view on the upper-abdominal organs of this slice
    organs = np.isin(seg2d, [SPLEEN, KIDNEY_R, KIDNEY_L, LIVER, PANCREAS, AORTA])
    xs, ys = np.nonzero(organs)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    hx, hy = int(round(FOV_MM[0] / sx / 2)), int(round(FOV_MM[1] / sy / 2))
    x0, y0 = int(round(cx)) - hx, int(round(cy)) - hy

    # pad with air so every panel has exactly the same physical size
    pad = max(hx, hy) * 2
    ct_p = np.pad(ct2d, pad, constant_values=-1000)
    seg_p = np.pad(seg2d, pad, constant_values=0)
    sl = (slice(x0 + pad, x0 + pad + 2 * hx), slice(y0 + pad, y0 + pad + 2 * hy))
    ct_c, seg_c = ct_p[sl], seg_p[sl]
    clipped = x0 < 0 or y0 < 0 or x0 + 2 * hx > ct2d.shape[0] or y0 + 2 * hy > ct2d.shape[1]

    # canonical RAS: rows -> A-P with anterior up, columns -> patient's right on image left
    view = lambda a: np.swapaxes(a, 0, 1)[::-1, ::-1]
    width, height = 2 * hx * sx, 2 * hy * sy
    ax.imshow(view(ct_c), cmap="gray", vmin=WINDOW[0], vmax=WINDOW[1],
              extent=(0, width, height, 0), interpolation="bilinear")
    pan = view((seg_c == PANCREAS).astype(float))
    gx = (np.arange(pan.shape[1]) + 0.5) * sx
    gy = (np.arange(pan.shape[0]) + 0.5) * sy
    ax.contour(gx, gy, pan, levels=[0.5], colors=[CONTOUR], linewidths=0.8)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_title(title, fontsize=10)
    ax.text(0.02, 0.97, patient, transform=ax.transAxes, color="white", fontsize=7, va="top", ha="left")
    ax.axis("off")

    return {"patient": patient, "slice": z, "slice_count": ct.shape[2], "spacing_mm": (sx, sy),
            "aorta_mean_hu": hu["aorta"], "pancreas_mean_hu": hu["pancreas"], "fov_clipped": clipped}


def main():
    table = pd.read_csv(PHASE_CSV)
    picks = {}
    for key, rule, ts in [("arterial", "ARTERIAL", "arterial"), ("portal", "PORTAL_VENOUS", "portal_venous")]:
        cands = candidates(table, rule, ts)
        print(f"{key}: {len(cands)} agreeing candidates")
        best_case(cands)
        patient = CHOSEN[key]
        if patient not in cands:
            raise ValueError(f"{patient} is not an agreeing {key} candidate")
        seg, img = load(PHASE_DIR / patient / "totalseg_roi.nii.gz", integer=True)
        z = int(np.argmax(pancreas_area_per_slice(seg, img.header.get_zooms()[:3])))
        picks[key] = (patient, z)
        print(f"  -> shown: {patient} slice {z}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    width_in = 16 / 2.54
    fig, axes = plt.subplots(1, 2, figsize=(width_in, width_in / 2 * FOV_MM[1] / FOV_MM[0] + 0.35))
    info = [
        panel(axes[0], picks["arterial"][0], picks["arterial"][1], "(a) Arterial phase"),
        panel(axes[1], picks["portal"][0], picks["portal"][1], "(b) Portal-venous phase"),
    ]
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.005, top=0.92, wspace=0.03)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig_contrast_phases.{ext}", dpi=300)
    plt.close(fig)

    for row in info:
        r = table.set_index("patient").loc[row["patient"]]
        print(f"{row['patient']}: slice {row['slice']} of {row['slice_count']}, "
              f"pixel {row['spacing_mm'][0]:.2f}x{row['spacing_mm'][1]:.2f} mm | "
              f"aorta mean {row['aorta_mean_hu']:.0f} HU, pancreas mean {row['pancreas_mean_hu']:.0f} HU "
              f"(slice) | 12B whole-volume medians: aorta {r.aorta_median_hu:.0f}, pancreas {r.pancreas_median_hu:.0f}, "
              f"PV/Ao {r.portal_to_aorta_ratio} | TS phase {r.totalseg_phase} | FOV clipped: {row['fov_clipped']}")
    print("saved", OUT_DIR / "Fig_contrast_phases.png", "and .pdf")


if __name__ == "__main__":
    main()
