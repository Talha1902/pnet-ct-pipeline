"""3D Slicer helper for the pNET review package (Experiment 17).

In 3D Slicer open View > Python Console and paste once per session:

    exec(open(r"<package folder>/Slicer_Review.py").read())

A small "pNET review" window opens: choose a patient, click "Open", correct the
Pancreas and Tumor segments, click "Save" (or "Save and open next"). "Show my changes"
colours what was added (green) and removed (purple) compared with the program's drawing.

The same can be typed in the console:

    load_case("PAN_01")
    show_changes("PAN_01")           # added / removed compared with start_mask
    save_case("PAN_01")              # writes Returned/PAN_01_final.nii.gz

The editable segmentation is "<patient>_FINAL" with the segments "Pancreas" and
"Tumor". The model masks are in "<patient>_REFERENCE" (hidden; switch them on in the
Data module if useful). Only the FINAL segmentation is saved.
"""
import os

import numpy as np
import qt
import slicer
import vtk


SEGMENTS = (("Pancreas", 1, (0.90, 0.75, 0.35)), ("Tumor", 2, (0.85, 0.20, 0.20)))

REFERENCES = (
    ("ref_dints.nii.gz", "DiNTS"),
    ("ref_nnunet.nii.gz", "nnU-Net"),
    ("ref_totalseg_pancreas.nii.gz", "TotalSegmentator"),
)

REFERENCE_COLORS = {"DiNTS": (0.30, 0.50, 0.90), "nnU-Net": (0.30, 0.75, 0.40), "TotalSegmentator": (0.60, 0.60, 0.60)}

ADDED_COLOR, REMOVED_COLOR = (0.15, 0.85, 0.30), (0.65, 0.30, 0.90)


def find_package():

    here = globals().get("__file__")

    if here and os.path.isdir(os.path.join(os.path.dirname(here), "Cases")):

        return os.path.dirname(here)

    return qt.QFileDialog.getExistingDirectory(None, "Select the review package folder (it contains Cases)")


PACKAGE = find_package()

CASES = os.path.join(PACKAGE, "Cases")

RETURNED = os.path.join(PACKAGE, "Returned")


def saved_path(patient):

    return os.path.join(RETURNED, f"{patient}_final.nii.gz")


def add_segment(segmentation, name, color, mask, ct):

    segment_id = segmentation.GetSegmentation().AddEmptySegment(name, name, color)

    if mask is not None and mask.any():

        slicer.util.updateSegmentBinaryLabelmapFromArray(mask.astype(np.uint8), segmentation, segment_id, ct)

    return segment_id


def read_label(path):

    node = slicer.util.loadLabelVolume(path, {"show": False})

    array = slicer.util.arrayFromVolume(node).copy()

    slicer.mrmlScene.RemoveNode(node)

    return array


def load_case(patient):

    slicer.mrmlScene.Clear(0)

    folder = os.path.join(CASES, patient)

    ct = slicer.util.loadVolume(os.path.join(folder, "ct.nii.gz"), {"name": f"{patient}_CT"})

    display = ct.GetDisplayNode()

    display.AutoWindowLevelOff()

    display.SetWindowLevel(400, 40)

    final = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", f"{patient}_FINAL")

    final.CreateDefaultDisplayNodes()

    final.SetReferenceImageGeometryParameterFromVolumeNode(ct)

    # a case saved before reopens with its correction, not with the start mask
    start = read_label(saved_path(patient) if os.path.exists(saved_path(patient)) else os.path.join(folder, "start_mask.nii.gz"))

    for name, value, color in SEGMENTS:

        add_segment(final, name, color, start == value, ct)

    reference = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", f"{patient}_REFERENCE")

    reference.CreateDefaultDisplayNodes()

    reference.SetReferenceImageGeometryParameterFromVolumeNode(ct)

    for filename, model in REFERENCES:

        label = read_label(os.path.join(folder, filename))

        for name, value, _ in SEGMENTS:

            if model == "TotalSegmentator" and value == 2:

                continue

            segment_id = add_segment(reference, f"{model} {name.lower()}", REFERENCE_COLORS[model], label == value, ct)

            reference.GetDisplayNode().SetSegmentVisibility(segment_id, False)

    slicer.util.setSliceViewerLayers(background=ct, fit=True)

    slicer.util.selectModule("SegmentEditor")

    editor = slicer.modules.segmenteditor.widgetRepresentation().self().editor

    editor.setSegmentationNode(final)

    if hasattr(editor, "setSourceVolumeNode"):

        editor.setSourceVolumeNode(ct)

    else:

        editor.setMasterVolumeNode(ct)

    print(f"{patient} loaded. Correct the Pancreas and Tumor segments, then save.")


def current_label(patient):
    """The FINAL segmentation as it is now on screen (1 = pancreas, 2 = tumor)."""

    ct = slicer.util.getNode(f"{patient}_CT")

    final = slicer.util.getNode(f"{patient}_FINAL")

    label = np.zeros(slicer.util.arrayFromVolume(ct).shape, dtype=np.uint8)

    # tumor is written last, so it wins where the two segments overlap
    for name, value, _ in SEGMENTS:

        segment_id = final.GetSegmentation().GetSegmentIdBySegmentName(name)

        if segment_id:

            label[slicer.util.arrayFromSegmentBinaryLabelmap(final, segment_id, ct) > 0] = value

    return label


def hide_changes(patient):

    node = slicer.mrmlScene.GetFirstNodeByName(f"{patient}_CHANGES")

    if node is not None:

        slicer.mrmlScene.RemoveNode(node)


def show_changes(patient):
    """Colours what was added (green) and removed (purple) compared with the program's drawing.

    Uses the segmentation as it is now, so it works before and after saving.
    Returns a one-line summary in mL and jumps to the slice with the most changes.
    """

    hide_changes(patient)

    ct = slicer.util.getNode(f"{patient}_CT")

    start = read_label(os.path.join(CASES, patient, "start_mask.nii.gz"))

    final = current_label(patient)

    voxel_ml = float(np.prod(ct.GetSpacing())) / 1000

    changes = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", f"{patient}_CHANGES")

    changes.CreateDefaultDisplayNodes()

    changes.SetReferenceImageGeometryParameterFromVolumeNode(ct)

    changes.GetDisplayNode().SetOpacity2DFill(0.8)

    changed = np.zeros(final.shape, dtype=bool)

    summary = []

    for name, value, _ in SEGMENTS:

        added = (final == value) & (start != value)

        removed = (start == value) & (final != value)

        add_segment(changes, f"{name} added", ADDED_COLOR, added, ct)

        add_segment(changes, f"{name} removed", REMOVED_COLOR, removed, ct)

        changed |= added | removed

        summary.append(f"{name}: +{added.sum() * voxel_ml:.1f} mL added, -{removed.sum() * voxel_ml:.1f} mL removed")

    if not changed.any():

        return "No changes: the drawing is the same as the program's."

    # array axes are (k, j, i); jump to the middle of the changes on the busiest slice
    k = int(changed.sum(axis=(1, 2)).argmax())

    j, i = np.argwhere(changed[k]).mean(axis=0)

    matrix = vtk.vtkMatrix4x4()

    ct.GetIJKToRASMatrix(matrix)

    ras = matrix.MultiplyPoint([float(i), float(j), float(k), 1.0])

    slicer.modules.markups.logic().JumpSlicesToLocation(ras[0], ras[1], ras[2], True)

    return "; ".join(summary)


def save_case(patient):

    ct = slicer.util.getNode(f"{patient}_CT")

    final = slicer.util.getNode(f"{patient}_FINAL")

    label = current_label(patient)

    output = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", f"{patient}_saved")

    output.CopyOrientation(ct)

    slicer.util.updateVolumeFromArray(output, label)

    os.makedirs(RETURNED, exist_ok=True)

    slicer.util.saveNode(output, saved_path(patient))

    slicer.util.saveNode(final, saved_path(patient).replace(".nii.gz", ".seg.nrrd"))

    slicer.mrmlScene.RemoveNode(output)

    print(f"Saved {saved_path(patient)}  (pancreas {int((label == 1).sum())} voxels, tumor {int((label == 2).sum())} voxels)")


class ReviewPanel:
    """Small window: choose a patient, Open, Save, Save and open next."""

    def __init__(self):

        self.patients = sorted(name for name in os.listdir(CASES) if os.path.isdir(os.path.join(CASES, name)))

        # same order as Review_Sheet.xlsx (most uncertain cases first)
        order_file = os.path.join(PACKAGE, "review_order.txt")

        if os.path.exists(order_file):

            with open(order_file) as file:

                order = [line.strip() for line in file if line.strip() in self.patients]

            self.patients = order + [p for p in self.patients if p not in order]

        self.current = None

        self.window = qt.QWidget()

        self.window.setWindowTitle("pNET review")

        self.window.setWindowFlags(self.window.windowFlags() | qt.Qt.WindowStaysOnTopHint)

        layout = qt.QVBoxLayout(self.window)

        self.choice = qt.QComboBox()

        layout.addWidget(self.choice)

        buttons = qt.QHBoxLayout()

        for text, action in (("Open", self.open), ("Save", self.save), ("Save and open next", self.save_next)):

            button = qt.QPushButton(text)

            button.connect("clicked()", action)

            buttons.addWidget(button)

        layout.addLayout(buttons)

        self.changes_button = qt.QPushButton("Show my changes")

        self.changes_button.setToolTip("Green = added, purple = removed, compared with the program's drawing")

        self.changes_button.connect("clicked()", self.toggle_changes)

        layout.addWidget(self.changes_button)

        self.status = qt.QLabel("Choose a patient and click Open.")

        self.status.setWordWrap(True)

        layout.addWidget(self.status)

        self.refresh()

        self.window.show()

    def refresh(self):

        index = max(self.choice.currentIndex, 0)

        self.choice.clear()

        for patient in self.patients:

            self.choice.addItem(f"{patient}   (saved)" if os.path.exists(saved_path(patient)) else patient)

        self.choice.setCurrentIndex(index)

        done = sum(os.path.exists(saved_path(p)) for p in self.patients)

        self.window.setWindowTitle(f"pNET review - {done} of {len(self.patients)} saved")

    def open(self):

        self.current = self.patients[self.choice.currentIndex]

        load_case(self.current)

        self.changes_button.setText("Show my changes")

        if os.path.exists(saved_path(self.current)):

            self.status.setText(f"{self.current} is open with your saved correction. Click 'Show my changes' to see what you changed.")

        else:

            self.status.setText(f"{self.current} is open. Correct the Pancreas and Tumor segments, then click Save.")

    def toggle_changes(self):

        if self.current is None:

            self.status.setText("Open a patient first.")

            return

        if slicer.mrmlScene.GetFirstNodeByName(f"{self.current}_CHANGES") is not None:

            hide_changes(self.current)

            self.changes_button.setText("Show my changes")

            self.status.setText(f"{self.current}: changes hidden.")

            return

        summary = show_changes(self.current)

        self.changes_button.setText("Hide my changes")

        self.status.setText(f"{self.current}, green = added, purple = removed. {summary}")

    def save(self):

        if self.current is None:

            self.status.setText("Open a patient first.")

            return

        save_case(self.current)

        self.refresh()

        self.status.setText(f"{self.current} saved. Please fill in its row in Review_Sheet.xlsx.")

    def save_next(self):

        if self.current is None:

            self.status.setText("Open a patient first.")

            return

        self.save()

        position = self.patients.index(self.current) + 1

        if position < len(self.patients):

            self.choice.setCurrentIndex(position)

            self.open()


review_panel = ReviewPanel()
