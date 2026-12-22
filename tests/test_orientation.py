"""Tests for the ACR phantom orientation detection."""

import unittest

import numpy as np
import scipy.ndimage as ndi

from hazenlib.ACRObject import ACRObject
from hazenlib.logger import logger
from hazenlib.orientation import (
    determine_phantom_orientation,
    is_slice_1,
    reorient,
    reorient_spacing,
)
from hazenlib.utils import dcmread, detect_circle, get_dicom_files
from tests import TEST_DATA_DIR


def slice_1(name):
    """Pixels and (row, column) spacing of slice 1 of a test dataset."""
    files = get_dicom_files(TEST_DATA_DIR / "acr" / name)
    acr_obj = ACRObject([dcmread(f) for f in files], orientation=(0, False))
    return acr_obj.slice_stack[0].pixel_array, acr_obj.pixel_spacing


def expected(k, flip):
    """Correction undoing an export rotated by k * 90 degrees (then mirrored)."""
    return ((-k) % 4 if not flip else k, flip)


class TestDetectsEveryOrientation(unittest.TestCase):
    """All eight 90 degree rotations / mirrorings of slice 1 are found, and
    undoing them gives back the standard view."""

    ACR_DATA = "Siemens"

    def test_every_orientation(self):
        img, spacing = slice_1(self.ACR_DATA)
        for k in range(4):
            for flip in (False, True):
                with self.subTest(k=k, flip=flip):
                    exported = reorient(img, k, flip)
                    found = determine_phantom_orientation(
                        exported, reorient_spacing(spacing, k)
                    )
                    assert found == expected(k, flip)
                    np.testing.assert_array_equal(
                        reorient(exported, *found), img
                    )


class TestDetectsEveryOrientationPhilipsAchieva(TestDetectsEveryOrientation):
    ACR_DATA = "PhilipsAchieva"


class TestDetectsEveryOrientationGEMR450W(TestDetectsEveryOrientation):
    ACR_DATA = "GE_MR450W_1.5T_T2"


class TestDetectsEveryOrientationGESigna3T(TestDetectsEveryOrientation):
    ACR_DATA = "GE_Signa_3T_T1"


class TestStrongShading(unittest.TestCase):
    """With surface coils the dimmest water can be far below the Otsu
    threshold of the raw image; the phantom must still be segmented whole."""

    def test_shaded_top_to_bottom(self):
        img, spacing = slice_1("Siemens")
        shaded = img * np.linspace(0.1, 1.0, img.shape[0])[:, None]
        exported = reorient(shaded, 1, True)
        found = determine_phantom_orientation(
            exported, reorient_spacing(spacing, 1)
        )
        assert found == expected(1, True)


class TestSlicesOffPosition(unittest.TestCase):
    """Slice 1 acquired several mm off position: the resolution insert is
    partly included, so it is grey, and the ring insert is used instead."""

    PATH = "Philips_Ingenia_1.5T_Coronal_Off_Position"

    def test_every_orientation(self):
        for series in ("Body_Cor_1", "Body_Cor_4"):
            img, spacing = slice_1(f"{self.PATH}/{series}")
            upright = reorient(img, 2, False)  # exported upside down
            for k in range(4):
                for flip in (False, True):
                    # 0 and 8 degrees: square to the image, and tilted
                    for tilt in (0, 8):
                        with self.subTest(series, k=k, flip=flip, tilt=tilt):
                            exported = reorient(
                                ndi.rotate(
                                    upright, tilt, reshape=False, order=1
                                ),
                                k,
                                flip,
                            )
                            found = determine_phantom_orientation(
                                exported, spacing
                            )
                            assert found == expected(k, flip)

    @staticmethod
    def upside_down(bar=95, circles=((45, 45),)):
        """Disc with a bar of this half-length and rings at (x, y) mm."""
        img = TestSlice1Cues.disc(bar=False, insert=False)
        y, x = np.indices(img.shape) - 127.5
        img[(np.abs(y) < 4) & (np.abs(x) < min(bar, 70))] = 50.0
        for x0, y0 in circles:
            r = np.hypot(x - x0, y - y0)
            img[(r > 10) & (r < 15)] = 50.0
        return img

    def test_ring_found(self):
        img = self.upside_down()
        cases = {
            "centred": (img, (1.0, 1.0)),
            "off centre": (np.roll(img, (20, -20), (0, 1)), (1.0, 1.0)),
            "small pixels": (ndi.zoom(img, 2, order=1), (0.5, 0.5)),
            "other circle too": (
                self.upside_down(circles=((45, 45), (0, -45))),
                (1.0, 1.0),
            ),
        }
        for name, (image, spacing) in cases.items():
            with (
                self.subTest(name),
                self.assertLogs(logger, "WARNING") as logs,
            ):
                found = determine_phantom_orientation(image, spacing)
                assert found == (2, False)
                assert any("ring insert" in m for m in logs.output)

    def test_ring_not_trusted(self):
        """No correction if the circle is not where the phantom has its ring,
        or there is no long bar to show that this is the ACR phantom."""
        cases = {
            "misplaced": self.upside_down(circles=((33, 45),)),
            "short bar": self.upside_down(bar=14),
        }
        for name, image in cases.items():
            with self.subTest(name):
                assert detect_circle(image, 1.0) is not None
                found = determine_phantom_orientation(image, (1.0, 1.0))
                assert found == (0, False)

    def test_ring_not_needed(self):
        """No off-position warning when the resolution insert is clear."""
        with self.assertNoLogs(logger, "WARNING"):
            determine_phantom_orientation(*slice_1("Siemens"))


class TestSlice1Cues(unittest.TestCase):
    """A water disc with the long dark bar through its centre and/or the
    resolution insert below it."""

    SPACING = (1.0, 1.0)

    @staticmethod
    def disc(bar, insert):
        y, x = np.indices((256, 256)) - 127.5
        img = np.where(np.hypot(x, y) < 95, 1000.0, 0.0)
        if bar:
            img[(np.abs(y) < 4) & (np.abs(x) < 70)] = 50.0
        if insert:
            img[(y > 20) & (y < 60) & (np.abs(x) < 40)] = 50.0
        return img

    def test_is_slice_1(self):
        cases = [
            (True, True, True),
            (False, True, False),  # insert but no bar
            (True, False, False),  # bar but no insert
        ]
        for bar, insert, result in cases:
            with self.subTest(bar=bar, insert=insert):
                assert is_slice_1(self.disc(bar, insert), self.SPACING) is (
                    result
                )

    def test_no_cues_no_correction(self):
        """Without the slice 1 features, no correction is applied."""
        img = np.rot90(self.disc(bar=True, insert=False))
        with self.assertLogs(logger, level="WARNING") as logs:
            found = determine_phantom_orientation(img, self.SPACING)
        assert found == (0, False)
        assert any("could not be determined" in m for m in logs.output)
