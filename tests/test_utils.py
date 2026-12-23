import unittest
import os
from unittest import mock
from unittest.mock import patch

import numpy as np
import pydicom

import hazenlib.utils as hazen_tools
from hazenlib.tasks.acr_snr import ACRSNR
from hazenlib.tasks.snr import SNR
from hazenlib.utils import dcmread
from tests import TEST_DATA_DIR


class ShapeSetUp(unittest.TestCase):
    SMALL_CIRCLE_PHANTOM_FILE = str(
        TEST_DATA_DIR
        / "ghosting"
        / "PE_COL_PHANTOM_BOTTOM_RIGHT"
        / "PE_COL_PHANTOM_BOTTOM_RIGHT.IMA"
    )
    small_circle_x, small_circle_y, small_circle_r = 1, 1, 22.579364776611328

    LARGE_CIRCLE_PHANTOM_FILE = str(
        TEST_DATA_DIR / "uniformity" / "axial_oil.IMA"
    )
    large_circle_x, large_circle_y, large_circle_r = (
        128,
        123,
        97.84805297851562,
    )

    SAG_RECTANGLE_PHANTOM_FILE = str(TEST_DATA_DIR / "uniformity" / "sag.dcm")
    rectangle_size = (204, 177.0)  # (Vertical, Horizontal)
    rectangle_angle = -90
    rectangle_centre = (130.500015, 134.499985)

    COR_RECTANGLE_PHANTOM_FILE = str(TEST_DATA_DIR / "uniformity" / "cor.dcm")
    cor_rectangle_size = (206.047546, 194.684875)
    cor_rectangle_angle = -89.1756591796875
    cor_rectangle_centre = (128.43869, 136.219971)

    COR2_RECTANGLE_PHANTOM_FILE = str(
        TEST_DATA_DIR / "uniformity" / "cor2.dcm"
    )
    cor2_rectangle_size = (194.4591522216797, 201.483292)
    cor2_rectangle_angle = -1.576546
    cor2_rectangle_centre = (127.261551, 130.001953)


# @pytest.mark.skip
class TestShapeDetector(ShapeSetUp):
    def setUp(self) -> None:
        pass

    def test_large_circle(self):
        arr = dcmread(self.LARGE_CIRCLE_PHANTOM_FILE).pixel_array
        shape_detector = hazen_tools.ShapeDetector(arr=arr)
        x, y, r = shape_detector.get_shape("circle")
        assert int(x), int(y) == (self.large_circle_x, self.large_circle_y)
        assert round(r) == round(self.large_circle_r)

    def test_small_circle(self):
        arr = dcmread(self.SMALL_CIRCLE_PHANTOM_FILE).pixel_array
        shape_detector = hazen_tools.ShapeDetector(arr=arr)
        x, y, r = shape_detector.get_shape("circle")
        assert int(x), int(y) == (self.small_circle_x, self.small_circle_y)
        assert round(r) == round(self.small_circle_r)

    def test_sag_rectangle(self):
        arr = dcmread(self.SAG_RECTANGLE_PHANTOM_FILE).pixel_array
        shape_detector = hazen_tools.ShapeDetector(arr=arr)
        centre, size, angle = shape_detector.get_shape("rectangle")
        np.testing.assert_allclose(centre, self.rectangle_centre, rtol=1e-02)
        np.testing.assert_allclose(size, self.rectangle_size, rtol=1e-02)
        np.testing.assert_allclose(angle, self.rectangle_angle, rtol=1e-02)

    def test_cor_rectangle(self):
        arr = dcmread(self.COR_RECTANGLE_PHANTOM_FILE).pixel_array
        shape_detector = hazen_tools.ShapeDetector(arr=arr)
        centre, size, angle = shape_detector.get_shape("rectangle")
        np.testing.assert_allclose(
            centre, self.cor_rectangle_centre, rtol=1e-02
        )
        np.testing.assert_allclose(size, self.cor_rectangle_size, rtol=1e-02)
        np.testing.assert_allclose(angle, self.cor_rectangle_angle, rtol=1e-02)

    def test_cor2_rectangle(self):
        arr = dcmread(self.COR2_RECTANGLE_PHANTOM_FILE).pixel_array
        shape_detector = hazen_tools.ShapeDetector(arr=arr)
        centre, size, angle = shape_detector.get_shape("rectangle")
        np.testing.assert_allclose(
            centre, self.cor2_rectangle_centre, rtol=1e-02
        )
        np.testing.assert_allclose(size, self.cor2_rectangle_size, rtol=1e-02)
        np.testing.assert_allclose(
            angle, self.cor2_rectangle_angle, rtol=1e-02
        )


class Test_is_Dicom_file(unittest.TestCase):
    def setUp(self) -> None:
        data_folder = str(TEST_DATA_DIR / "tools")
        self.true_dicom_path = os.path.join(data_folder, "dicom_yes.dcm")
        self.false_dicom_path = os.path.join(data_folder, "dicom_no.jfif")

    def test_is_dicom(self):
        result = hazen_tools.is_dicom_file(self.true_dicom_path)
        self.assertTrue(result)

        result = hazen_tools.is_dicom_file(self.false_dicom_path)
        self.assertFalse(result)

    def test_is_dicom_yes(self):
        result = hazen_tools.is_dicom_file(self.true_dicom_path)
        self.assertTrue(result)

    def test_is_dicom_no(self):
        result = hazen_tools.is_dicom_file(self.false_dicom_path)
        self.assertFalse(result)


class TestUtils(unittest.TestCase):
    def setUp(self):
        TEST_DICOM = str(
            TEST_DATA_DIR / "toshiba" / "TOSHIBA_TM_MR_DCM_V3_0.dcm"
        )
        TEST_DICOM = dcmread(TEST_DICOM)
        print(TEST_DICOM.Columns * TEST_DICOM.PixelSpacing[0])
        self.test_dicoms = {
            "philips": {
                "file": str(
                    TEST_DATA_DIR
                    / "resolution"
                    / "philips"
                    / "IM-0004-0002.dcm"
                ),
                "MANUFACTURER": "philips",
                "ROWS": 512,
                "COLUMNS": 512,
                "TR_CHECK": 500,
                "BW": 205.0,
                "ENHANCED": False,
                "PIX_ARRAY": 1,
                "SLICE_THICKNESS": 5,
                "PIX_SIZE": [0.48828125, 0.48828125],
                "AVERAGE": 1,
            },
            "siemens": {
                "file": str(
                    TEST_DATA_DIR
                    / "resolution"
                    / "resolution_site01"
                    / "256_sag.IMA"
                ),
                "MANUFACTURER": "siemens",
                "ROWS": 256,
                "COLUMNS": 256,
                "TR_CHECK": 500,
                "BW": 130.0,
                "ENHANCED": False,
                "PIX_ARRAY": 1,
                "SLICE_THICKNESS": 5,
                "PIX_SIZE": [0.9765625, 0.9765625],
                "AVERAGE": 1,
            },
            "toshiba": {
                "file": str(
                    TEST_DATA_DIR / "toshiba" / "TOSHIBA_TM_MR_DCM_V3_0.dcm"
                ),
                "MANUFACTURER": "toshiba",
                "ROWS": 256,
                "COLUMNS": 256,
                "TR_CHECK": 45.0,
                "BW": 244.0,
                "ENHANCED": False,
                "PIX_ARRAY": 1,
                "SLICE_THICKNESS": 6,
                "PIX_SIZE": [1.0, 1.0],
                "AVERAGE": 1,
            },
            "ge": {
                "file": str(TEST_DATA_DIR / "ge" / "ge_eFilm.dcm"),
                "MANUFACTURER": "ge",
                "ROWS": 256,
                "COLUMNS": 256,
                "TR_CHECK": 1000.0,
                "BW": 156.25,
                "ENHANCED": False,
                "PIX_ARRAY": 1,
                "SLICE_THICKNESS": 5,
                "PIX_SIZE": [0.625, 0.625],
                "AVERAGE": 1,
            },
        }

    def test_is_enhanced(self):
        for manufacturer in self.test_dicoms.keys():
            with dcmread(self.test_dicoms[manufacturer]["file"]) as dcm:
                enhanced = hazen_tools.is_enhanced_dicom(dcm)
                assert enhanced == self.test_dicoms[manufacturer]["ENHANCED"]

    def test_get_manufacturer(self):
        for manufacturer in self.test_dicoms.keys():
            with dcmread(self.test_dicoms[manufacturer]["file"]) as dcm:
                assert (
                    hazen_tools.get_manufacturer(dcm)
                    == self.test_dicoms[manufacturer]["MANUFACTURER"]
                )

    def get_average(self):
        for manufacturer in self.test_dicoms.keys():
            with dcmread(self.test_dicoms[manufacturer]["file"]) as dcm:
                avg = hazen_tools.get_average(dcm)
                assert avg == self.test_dicoms[manufacturer]["AVERAGE"]

    def test_get_bandwidth(self):
        for manufacturer in self.test_dicoms.keys():
            with dcmread(self.test_dicoms[manufacturer]["file"]) as dcm:
                bw = hazen_tools.get_bandwidth(dcm)
                assert bw == self.test_dicoms[manufacturer]["BW"]

    def test_get_num_of_frames(self):
        for manufacturer in self.test_dicoms.keys():
            with dcmread(self.test_dicoms[manufacturer]["file"]) as dcm:
                pix_arr = hazen_tools.get_num_of_frames(dcm)
                assert pix_arr == self.test_dicoms[manufacturer]["PIX_ARRAY"]

    def test_get_slice_thickness(self):
        for manufacturer in self.test_dicoms.keys():
            with dcmread(self.test_dicoms[manufacturer]["file"]) as dcm:
                slice_thick = hazen_tools.get_slice_thickness(dcm)
                assert (
                    slice_thick
                    == self.test_dicoms[manufacturer]["SLICE_THICKNESS"]
                )

    def get_pixel_size(self):
        for manufacturer in self.test_dicoms.keys():
            with dcmread(self.test_dicoms[manufacturer]["file"]) as dcm:
                pix_size = hazen_tools.get_pixel_size(dcm)
                pix_size = list(pix_size)
                self.assertEqual(
                    pix_size, self.test_dicoms[manufacturer]["PIX_SIZE"]
                )

    def test_get_TR(self):
        for manufacturer in self.test_dicoms.keys():
            with dcmread(self.test_dicoms[manufacturer]["file"]) as dcm:
                TR = hazen_tools.get_TR(dcm)
                assert TR == self.test_dicoms[manufacturer]["TR_CHECK"]

    def test_get_rows(self):
        for manufacturer in self.test_dicoms.keys():
            with dcmread(self.test_dicoms[manufacturer]["file"]) as dcm:
                rows = hazen_tools.get_rows(dcm)
                assert rows == self.test_dicoms[manufacturer]["ROWS"]

    def test_get_columns(self):
        for manufacturer in self.test_dicoms.keys():
            with dcmread(self.test_dicoms[manufacturer]["file"]) as dcm:
                columns = hazen_tools.get_columns(dcm)
                assert columns == self.test_dicoms[manufacturer]["COLUMNS"]

    def test_fov(self):
        self.test_dicoms = {
            "philips": {
                "file": str(
                    TEST_DATA_DIR
                    / "resolution"
                    / "philips"
                    / "IM-0004-0002.dcm"
                ),
                "MANUFACTURER": "philips",
                "FOV": 250.0,
            },
            "siemens": {
                "file": str(
                    TEST_DATA_DIR
                    / "resolution"
                    / "resolution_site01"
                    / "256_sag.IMA"
                ),
                "MANUFACTURER": "siemens",
                "FOV": 250.0,
            },
            "toshiba": {
                "file": str(
                    TEST_DATA_DIR / "toshiba" / "TOSHIBA_TM_MR_DCM_V3_0.dcm"
                ),
                "MANUFACTURER": "toshiba",
                "FOV": 256.0,
            },
        }

        for manufacturer in self.test_dicoms.keys():
            with dcmread(self.test_dicoms[manufacturer]["file"]) as dcm:
                # first test function
                fov = hazen_tools.get_field_of_view(dcm)
                print(fov)
                assert fov == self.test_dicoms[manufacturer]["FOV"]

    # def test_get_image_orientation(self):
    #     # TODO add unit test for image orientation

    def test_rescale_to_byte(self):
        test_array = np.array([[1, 2], [3, 4]])
        TEST_OUT = np.array([[63, 127], [191, 255]])
        test_array = hazen_tools.rescale_to_byte(test_array)
        test_array = test_array.tolist()
        TEST_OUT = TEST_OUT.tolist()
        self.assertListEqual(test_array, TEST_OUT)


class TestNewDicom(unittest.TestCase):
    """Tests for new_dicom function that creates DICOM copies with updated pixel data."""

    def setUp(self):
        self.test_file = str(
            TEST_DATA_DIR / "toshiba" / "TOSHIBA_TM_MR_DCM_V3_0.dcm"
        )
        self.original_dcm = dcmread(self.test_file)
        self.original_pixels = self.original_dcm.pixel_array.copy()

    def test_creates_deep_copy(self):
        """Test that new_dicom creates an independent copy, not a reference."""
        modified_pixels = self.original_pixels // 2

        new_dcm = hazen_tools.new_dicom(
            self.original_dcm, modified_pixels, instance_number=1
        )

        # Original should be unchanged
        np.testing.assert_array_equal(
            self.original_dcm.pixel_array, self.original_pixels
        )
        # New DICOM should have modified data
        np.testing.assert_array_equal(new_dcm.pixel_array, modified_pixels)
        # Should be different objects
        self.assertIsNot(new_dcm, self.original_dcm)

    def test_sets_instance_number(self):
        """Test that instance_number is correctly set in the new DICOM."""
        new_dcm = hazen_tools.new_dicom(
            self.original_dcm, self.original_pixels, instance_number=42
        )

        self.assertEqual(new_dcm.InstanceNumber, 42)

    def test_none_instance_number(self):
        """Test handling of None instance_number."""
        new_dcm = hazen_tools.new_dicom(
            self.original_dcm, self.original_pixels, instance_number=None
        )

        self.assertIsNone(new_dcm.InstanceNumber)

    def test_preserves_critical_metadata(self):
        """Test that PatientName, Study IDs and other metadata are preserved."""
        new_dcm = hazen_tools.new_dicom(
            self.original_dcm, self.original_pixels, instance_number=1
        )

        self.assertEqual(new_dcm.PatientName, self.original_dcm.PatientName)
        self.assertEqual(
            new_dcm.StudyInstanceUID, self.original_dcm.StudyInstanceUID
        )
        self.assertEqual(
            new_dcm.SeriesInstanceUID, self.original_dcm.SeriesInstanceUID
        )
        self.assertEqual(new_dcm.SOPClassUID, self.original_dcm.SOPClassUID)
        self.assertEqual(new_dcm.Rows, self.original_dcm.Rows)
        self.assertEqual(new_dcm.Columns, self.original_dcm.Columns)

    def test_photometric_interpretation_preserved(self):
        """Test that PhotometricInterpretation tag is preserved."""
        new_dcm = hazen_tools.new_dicom(
            self.original_dcm, self.original_pixels, instance_number=1
        )

        self.assertEqual(
            new_dcm.PhotometricInterpretation,
            self.original_dcm.PhotometricInterpretation,
        )

    def test_bits_stored_preserved(self):
        """Test that BitsStored tag is preserved."""
        new_dcm = hazen_tools.new_dicom(
            self.original_dcm, self.original_pixels, instance_number=1
        )

        self.assertEqual(new_dcm.BitsStored, self.original_dcm.BitsStored)


class TestSplitDicom(unittest.TestCase):
    """Tests for split_dicom function that handles multiframe DICOMs."""

    def setUp(self):
        # Use non-enhanced DICOM for base tests
        self.non_enhanced_file = str(
            TEST_DATA_DIR / "toshiba" / "TOSHIBA_TM_MR_DCM_V3_0.dcm"
        )
        self.non_enhanced_dcm = dcmread(self.non_enhanced_file)

    def test_non_enhanced_returns_single_element_list(self):
        """Test that non-enhanced DICOM returns list with single original element."""
        result = hazen_tools.split_dicom(self.non_enhanced_dcm)

        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)
        # Should be the same object (not a copy) for efficiency
        self.assertIs(result[0], self.non_enhanced_dcm)

    def test_non_enhanced_preserves_pixel_array(self):
        """Test that pixel array is unchanged for non-enhanced split."""
        result = hazen_tools.split_dicom(self.non_enhanced_dcm)

        np.testing.assert_array_equal(
            result[0].pixel_array, self.non_enhanced_dcm.pixel_array
        )

    def test_non_enhanced_preserves_instance_number(self):
        """Test that original InstanceNumber is preserved for non-enhanced."""
        original_instance_num = self.non_enhanced_dcm.InstanceNumber
        result = hazen_tools.split_dicom(self.non_enhanced_dcm)

        self.assertEqual(result[0].InstanceNumber, original_instance_num)

    def test_enhanced_splitting(self):
        # Requires enhanced multiframe test data
        enhanced_file = str(
            TEST_DATA_DIR / "acr" / "Siemens_Sola_1.5T_T1/" / "1.dcm",
        )
        enhanced_dcm = dcmread(enhanced_file)

        # Skip if not actually enhanced
        if not hazen_tools.is_enhanced_dicom(enhanced_dcm):
            self.skipTest("Test requires enhanced multiframe DICOM")

        result = hazen_tools.split_dicom(enhanced_dcm)

        # Should split into NumberOfFrames elements
        self.assertEqual(len(result), enhanced_dcm.NumberOfFrames)

        # Each should have InstanceNumber set to frame index (1-based)
        for i, frame_dcm in enumerate(result, 1):
            self.assertEqual(frame_dcm.InstanceNumber, i)
            # Each should be 2D (original is 3D)
            self.assertEqual(len(frame_dcm.pixel_array.shape), 2)


class TestInterpolationWarning(unittest.TestCase):
    """Interpolated images make the normalised SNR unreliable (#549)."""

    @staticmethod
    def classic(acquisition_matrix):
        dcm = pydicom.Dataset()
        dcm.AcquisitionMatrix = acquisition_matrix
        return dcm

    @staticmethod
    def enhanced(direction, groups="SharedFunctionalGroupsSequence"):
        """Acquired with 256 frequency and 192 phase encoding steps."""
        geometry = pydicom.Dataset()
        geometry.MRAcquisitionFrequencyEncodingSteps = 256
        geometry.MRAcquisitionPhaseEncodingStepsInPlane = 192
        geometry.InPlanePhaseEncodingDirection = direction
        group = pydicom.Dataset()
        group.MRFOVGeometrySequence = [geometry]
        dcm = pydicom.Dataset()
        # Scanners write both sequences, usually with the geometry in Shared
        dcm.PerFrameFunctionalGroupsSequence = [pydicom.Dataset()]
        setattr(dcm, groups, [group])
        return dcm

    def test_warns_only_if_sizes_differ(self):
        per_frame = "PerFrameFunctionalGroupsSequence"
        cases = [
            # header, saved (rows, columns), warns
            (self.classic([0, 256, 256, 0]), (256, 256), False),
            (self.classic([0, 256, 256, 0]), (512, 512), True),
            (self.classic([256, 0, 0, 256]), (512, 512), True),
            (self.classic([0, 256, 256, 0]), (256, 192), True),
            (self.classic([0, 256, 192, 0]), (192, 256), False),
            (self.classic([0, 256, 192, 0]), (256, 192), True),
            (self.classic([192, 0, 0, 256]), (192, 256), False),
            (self.enhanced("COLUMN"), (192, 256), False),
            (self.enhanced("COLUMN"), (256, 192), True),
            (self.enhanced("ROW"), (256, 192), False),
            (self.enhanced("ROW", per_frame), (512, 384), True),
            # acquired size not in the header
            (pydicom.Dataset(), (512, 512), False),
            (self.classic([0, 0, 0, 0]), (512, 512), False),
            (self.classic([0, 256, 0, 0]), (512, 512), False),
        ]
        for i, (dcm, (dcm.Rows, dcm.Columns), warns) in enumerate(cases):
            with self.subTest(case=i):
                with patch.object(hazen_tools.logger, "warning") as warning:
                    hazen_tools.warn_if_interpolated(dcm)
                assert warning.called == warns

    def test_snr_tasks_warn(self):
        for task_class, folder in (
            (SNR, TEST_DATA_DIR / "snr" / "Siemens"),
            (ACRSNR, TEST_DATA_DIR / "acr" / "Siemens"),
        ):
            with self.subTest(task=task_class.__name__):
                task = task_class(
                    input_data=hazen_tools.get_dicom_files(str(folder)),
                    report=False,
                )
                # SNR checks every image, so mark only its last one
                dcms = (
                    task.dcm_list[-1:]
                    if task_class is SNR
                    else (task.dcm_list)
                )
                for dcm in dcms:
                    dcm.AcquisitionMatrix = [0, 128, 128, 0]
                with self.assertLogs(hazen_tools.logger, "WARNING") as logs:
                    task.run()
                expected = "saved as 256 x 256 but acquired as 128 x 128"
                assert any(expected in m for m in logs.output)


class TestRescaleOffset(unittest.TestCase):
    def test_get_rescale_offset(self):
        rescale = pydicom.Dataset()
        rescale.RescaleIntercept, rescale.RescaleSlope = -2000, 2
        group = pydicom.Dataset()
        group.PixelValueTransformationSequence = [rescale]
        enhanced = pydicom.Dataset()
        enhanced.PerFrameFunctionalGroupsSequence = [group]
        no_slope = pydicom.Dataset()
        no_slope.RescaleIntercept = -2000
        for name, dcm, expected in (
            ("classic", rescale, -1000),
            ("enhanced", enhanced, -1000),
            ("no slope", no_slope, -2000),
            ("no tags", pydicom.Dataset(), 0),
        ):
            with self.subTest(name):
                assert hazen_tools.get_rescale_offset(dcm) == expected


class TestOpenReportImages(unittest.TestCase):
    paths = ["a.png", "b.png"]

    def open_on(
        self, platform, env, paths=paths, target="subprocess.Popen", **kw
    ):
        """Run open_report_images on a mocked platform; return the opener."""
        module, name = target.split(".")
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(hazen_tools.sys, "platform", platform),
            mock.patch.object(
                getattr(hazen_tools, module), name, create=True, **kw
            ) as opener,
        ):
            hazen_tools.open_report_images(paths)
        return opener.call_args_list

    def test_opens_per_platform(self):
        xdg_open = [mock.call(["xdg-open", p]) for p in self.paths]
        self.assertEqual(
            self.open_on("darwin", {}), [mock.call(["open", *self.paths])]
        )
        self.assertEqual(self.open_on("linux", {"DISPLAY": ":0"}), xdg_open)
        self.assertEqual(
            self.open_on("linux", {"WAYLAND_DISPLAY": "w"}), xdg_open
        )
        self.assertEqual(
            self.open_on("win32", {}, target="os.startfile"),
            [mock.call(p) for p in self.paths],
        )

    def test_does_not_open(self):
        self.assertEqual(self.open_on("darwin", {"CI": "true"}), [])
        self.assertEqual(self.open_on("linux", {}), [])
        self.assertEqual(self.open_on("darwin", {}, paths=[]), [])

    def test_viewer_failure_only_warns(self):
        with self.assertLogs(level="WARNING") as logs:
            self.open_on("darwin", {}, side_effect=OSError)
        self.assertIn("Could not open report images", logs.output[0])


if __name__ == "__main__":
    unittest.main()
