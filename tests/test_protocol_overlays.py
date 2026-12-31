"""Tests for the annotated phantom panels that protocol tasks save."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from matplotlib.figure import Figure
from PIL import Image as PILImage

from hazenlib.orchestration import init_task
from hazenlib.utils import get_dicom_files
from tests import TEST_DATA_DIR

SIEMENS_T1 = TEST_DATA_DIR / "acr" / "Siemens_Sola_1.5T_T1"


class TestTaskOverlays(unittest.TestCase):
    """Each protocol task saves its annotated phantom panel on its own."""

    def test_no_title_or_legend(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        task = init_task(
            "acr_uniformity",
            get_dicom_files(str(SIEMENS_T1))[:1],
            report_dir=tmp,
        )
        # All black apart from a white title and a white legend box
        fig = Figure(facecolor="black")
        ax = fig.add_subplot()
        ax.imshow(np.zeros((8, 8)), cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
        ax.plot([1, 6], [1, 6], c="black", label="Horizontal: 190 mm")
        ax.legend(facecolor="white", framealpha=1)
        ax.set_title("Geometric Accuracy", color="white")

        task.save_overlay(fig, ax, tmp / "figure.png")

        overlay = PILImage.open(task.overlays[None]).convert("L")
        self.assertEqual(Path(task.overlays[None]).name, "figure_overlay.png")
        self.assertLess(np.asarray(overlay).max(), 50)

    def test_overlays(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        files = get_dicom_files(str(SIEMENS_T1))
        # The slice each overlay shows, where a task has several figures
        for task_name, slices in {
            "acr_slice_thickness": {None},
            "acr_slice_position": {1, 11},
            "acr_geometric_accuracy": {1, 5},
            "acr_uniformity": {None},
            "acr_ghosting": {None},
            "acr_snr": {None},
        }.items():
            with self.subTest(task=task_name):
                result = init_task(
                    task_name, files, report=True, report_dir=tmp
                ).run()
                self.assertEqual(set(result.overlays), slices)
                # Overlays are not report images: they are not opened
                # after a single task or put in the workbook
                self.assertFalse(
                    set(result.overlays.values()) & set(result.report_images),
                )
                if len(slices) > 1:
                    # Each overlay is of its own slice's figure
                    self.assertEqual(
                        [result.overlays[n] for n in sorted(slices)],
                        [
                            image.removesuffix(".png") + "_overlay.png"
                            for image in result.report_images
                        ],
                    )
                for overlay in result.overlays.values():
                    width, height = PILImage.open(overlay).size
                    # The square phantom panel, not the whole wide or
                    # tall figure
                    self.assertAlmostEqual(width / height, 1, delta=0.15)

    def test_failed_measurements_still_have_an_image(self) -> None:
        files = get_dicom_files(str(SIEMENS_T1))
        # Method that measures one slice, and the slices it is called for
        for task_name, method, slices, kwargs in (
            ("acr_slice_thickness", "get_slice_thickness", {None}, {}),
            ("acr_slice_position", "get_slice_position", {1, 11}, {}),
            ("acr_geometric_accuracy", "get_geometric_accuracy", {1, 5}, {}),
            ("acr_uniformity", "get_integral_uniformity", {None}, {}),
            ("acr_ghosting", "get_signal_ghosting", {None}, {}),
            ("acr_snr", "snr_by_smoothing", {None}, {}),
            ("acr_snr", "snr_by_subtraction", {None}, {"subtract": files}),
        ):
            for report in (True, False):
                with (
                    self.subTest(method=method, report=report),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    task = init_task(
                        task_name,
                        files,
                        report=report,
                        report_dir=tmp,
                        **kwargs,
                    )
                    with patch.object(
                        task, method, side_effect=ValueError("no wedge")
                    ):
                        result = task.run()
                    self.assertEqual(result.measurements, ())
                    # One file per slice, even with reports off
                    self.assertEqual(
                        len(list(Path(tmp).rglob("*_failed.png"))),
                        len(slices) * report,
                    )
                    for image in result.report_images:
                        # The reason is written in red above the slice
                        rgb = np.asarray(
                            PILImage.open(image).convert("RGB")
                        ).astype(int)
                        self.assertTrue(
                            (rgb[..., 0] - rgb[..., 1] > 100).any()
                        )
                    self.assertEqual(
                        set(result.overlays), slices if report else set()
                    )
                    # The reason is kept for the confirmation page
                    self.assertEqual(
                        result.failures, dict.fromkeys(slices, "no wedge")
                    )
                    images = [*result.report_images, *result.overlays.values()]
                    self.assertEqual(len(images), 2 * len(slices) * report)
                    for image in images:
                        # The slice itself, not a blank panel
                        pixels = np.asarray(PILImage.open(image).convert("L"))
                        self.assertGreater(pixels.std(), 20)

    def test_failure_image_error_is_not_raised(self) -> None:
        """It is saved while handling another error, which must survive."""
        with tempfile.TemporaryDirectory() as tmp:
            task = init_task(
                "acr_uniformity",
                get_dicom_files(str(SIEMENS_T1)),
                report=True,
                report_dir=tmp,
            )
            with (
                patch.object(
                    task.ACR_obj, "standard_view", side_effect=ValueError
                ),
                self.assertLogs("hazenlib", "ERROR") as logs,
            ):
                result = task.run()
        self.assertTrue(
            any("Could not save an image" in m for m in logs.output)
        )
        self.assertEqual((result.measurements, result.report_images), ((), ()))


if __name__ == "__main__":
    unittest.main()
