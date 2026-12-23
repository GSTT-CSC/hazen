import unittest
import pathlib

import os

import numpy as np

from tests import TEST_DATA_DIR, TEST_REPORT_DIR
from hazenlib.utils import get_dicom_files
from hazenlib.tasks.snr import SNR
from hazenlib.tasks.snr_map import SNRMap


# Note all SNR tests assume 5mm slice thickness
class TestSnr(unittest.TestCase):
    # SIEMENS MR_VE11C
    # 1.5T

    SNR_DATA = pathlib.Path(TEST_DATA_DIR / "snr")
    ORIENTATION = "Transverse"

    OBJECT_CENTRE = (
        131,
        122,
    )  # note these coordinates are (x, y) ie. (COLUMN, ROW)
    SNR_NORM_FACTOR = 9.761711312090041  # checked manually
    IMAGE_SMOOTHED_SNR = 1874.81  # this value from MATLAB for tra_250_2meas_1.IMA, single image smoothed, normalised
    IMAGE_SUBTRACT_SNR = 2130.93  # this value from MATLAB for tra_250_2meas_1.IMA and tra_250_2meas_2.IMA, subtract method, normalised

    # setting +/- 3% range for SNR results
    UPPER_SMOOTHED_SNR = IMAGE_SMOOTHED_SNR * 1.02
    LOWER_SMOOTHED_SNR = IMAGE_SMOOTHED_SNR * 0.90

    UPPER_SUBTRACT_SNR = IMAGE_SUBTRACT_SNR * 1.02
    LOWER_SUBTRACT_SNR = IMAGE_SUBTRACT_SNR * 0.98

    def setUp(self):
        self.snr = SNR(
            input_data=get_dicom_files(
                os.path.join(TEST_DATA_DIR, "snr", "Siemens"), sort=True
            ),
            report_dir=pathlib.PurePath.joinpath(TEST_REPORT_DIR),
        )

    def test_get_object_centre(self):
        object_centre = self.snr.get_object_centre(self.snr.dcm_list[0])
        assert object_centre == self.OBJECT_CENTRE

    def test_image_snr(self):
        val = self.snr.run()
        img_desc = self.snr.img_desc(self.snr.dcm_list[0])
        smoothing_snr = val.get_measurement(
            name="SNR",
            subtype="smoothing",
            measurement_type="normalised",
            description=img_desc,
        )[0].value
        self.assertTrue(
            self.LOWER_SMOOTHED_SNR
            <= smoothing_snr
            <= self.UPPER_SMOOTHED_SNR,
        )
        subtract_snr = val.get_measurement(
            name="SNR",
            subtype="subtraction",
            measurement_type="normalised",
        )[0].value
        self.assertTrue(
            self.LOWER_SUBTRACT_SNR <= subtract_snr <= self.UPPER_SUBTRACT_SNR,
        )

    def test_SNR_factor(self):
        SNR_factor = self.snr.get_normalised_snr_factor(self.snr.dcm_list[0])
        assert (SNR_factor) == self.SNR_NORM_FACTOR


class TestSnrStoredOffset(unittest.TestCase):
    """An offset recorded in the header must not change the SNR (#549)."""

    def test_offset_does_not_change_snr(self):
        files = get_dicom_files(
            os.path.join(TEST_DATA_DIR, "snr", "Siemens"), sort=True
        )
        for task_class, inputs in ((SNR, files), (SNRMap, files[:1])):
            with self.subTest(task=task_class.__name__):
                task = task_class(input_data=inputs, report=False)
                expected = [m.value for m in task.run().measurements]
                for dcm in task.dcm_list:
                    stored = dcm.pixel_array + 1000
                    dcm.PixelData = stored.astype("uint16").tobytes()
                    dcm.RescaleSlope, dcm.RescaleIntercept = 2, -2000
                values = [m.value for m in task.run().measurements]
                np.testing.assert_allclose(values, expected, rtol=1e-3)


class TestSnrPhilips(TestSnr):
    # PHILIPS_MR_53_1
    # 1.5T

    SNR_DATA = pathlib.Path(TEST_DATA_DIR / "snr")
    ORIENTATION = "Coronal"

    OBJECT_CENTRE = (
        127,
        129,
    )  # note these coordinates are (x, y) ie. (COLUMN, ROW) taken from Hazen, but checked in close proximity to Matlab
    SNR_NORM_FACTOR = (
        14.35183536242098  # value taken from Hazen, but checked manually.
    )
    # Values taken from Hazen. The MATLAB values (5684.08 smoothed, 5472.44
    # subtract) counted the images' stored offset as signal (#549).
    IMAGE_SMOOTHED_SNR = 1482.31
    IMAGE_SUBTRACT_SNR = 1443.86

    # setting +/- 2% range for SNR results
    UPPER_SMOOTHED_SNR = IMAGE_SMOOTHED_SNR * 1.02
    LOWER_SMOOTHED_SNR = IMAGE_SMOOTHED_SNR * 0.98

    UPPER_SUBTRACT_SNR = IMAGE_SUBTRACT_SNR * 1.02
    LOWER_SUBTRACT_SNR = IMAGE_SUBTRACT_SNR * 0.98

    def setUp(self):
        # self.test_file = dcmread(str(self.SNR_DATA / 'Philips' / 'Philips_IM-0011-0005.dcm'), force=True)
        # self.test_file_2 = dcmread(str(self.SNR_DATA / 'Philips' / 'Philips_IM-0011-0006.dcm'), force=True)
        self.snr = SNR(
            input_data=get_dicom_files(
                os.path.join(TEST_DATA_DIR, "snr", "Philips"), sort=True
            ),
            report_dir=pathlib.PurePath.joinpath(TEST_REPORT_DIR),
        )


class TestSnrGE(TestSnr):
    # GE ACCESSNET69-45B
    # 1.5T

    SNR_DATA = pathlib.Path(TEST_DATA_DIR / "snr")
    ORIENTATION = "Sagittal"

    OBJECT_CENTRE = (
        127,
        129,
    )  # note these coordinates are (x, y) ie. (COLUMN, ROW) taken from Hazen, but checked in close proximity to Matlab
    SNR_NORM_FACTOR = (
        8.254476647778304  # value taken from Hazen, but checked manually
    )
    IMAGE_SMOOTHED_SNR = 1551.19  # this value from MATLAB for GE_IM-0003-0001.dcm, single image smoothed, normalised
    IMAGE_SUBTRACT_SNR = 1517.88  # this value from MATLAB for GE_IM-0003-0001.dcm and Philips_IM-0004-0001.dcm, subtract method, normalised

    # setting +/- 2% range for SNR results
    UPPER_SMOOTHED_SNR = IMAGE_SMOOTHED_SNR * 1.02
    LOWER_SMOOTHED_SNR = IMAGE_SMOOTHED_SNR * 0.90

    UPPER_SUBTRACT_SNR = IMAGE_SUBTRACT_SNR * 1.02
    LOWER_SUBTRACT_SNR = IMAGE_SUBTRACT_SNR * 0.98

    def setUp(self):
        # self.test_file = dcmread(str(self.SNR_DATA / 'GE' / 'IM-0003-0001.dcm'), force=True)
        # self.test_file_2 = dcmread(str(self.SNR_DATA / 'GE' / 'IM-0004-0001.dcm'), force=True)
        self.snr = SNR(
            input_data=get_dicom_files(
                os.path.join(TEST_DATA_DIR, "snr", "GE"), sort=True
            ),
            report_dir=pathlib.PurePath.joinpath(TEST_REPORT_DIR),
        )


class TestSnrThreshold(TestSnr):
    # SIEMENS VIDA
    # Example of shape detection failure

    SNR_DATA = pathlib.Path(TEST_DATA_DIR / "snr_threshold")
    SNR_DATA_2 = pathlib.Path(TEST_DATA_DIR / "snr")

    OBJECT_CENTRE = (129, 126)
    SNR_NORM_FACTOR = 13.537071812733949  # value taken from Hazen
    IMAGE_SMOOTHED_SNR = 5508.12  # TODO: get this value from Matlab, as in other tests (currently using Hazen value)
    IMAGE_SUBTRACT_SNR = 4809.91  # TODO: get this value from Matlab, as in other tests (currently using Hazen value)

    # setting +/- 2% range for SNR results
    UPPER_SMOOTHED_SNR = IMAGE_SMOOTHED_SNR * 1.02
    LOWER_SMOOTHED_SNR = IMAGE_SMOOTHED_SNR * 0.84

    UPPER_SUBTRACT_SNR = IMAGE_SUBTRACT_SNR * 1.02
    LOWER_SUBTRACT_SNR = IMAGE_SUBTRACT_SNR * 0.98

    def setUp(self):
        # self.test_file = dcmread(str(self.SNR_DATA / 'VIDA' / 'HC_SNR_SAG_1.dcm'), force=True)
        # self.test_file_2 = dcmread(str(self.SNR_DATA / 'VIDA' / 'HC_SNR_SAG_2.dcm'), force=True)
        self.snr = SNR(
            input_data=get_dicom_files(
                os.path.join(TEST_DATA_DIR, "snr_threshold", "VIDA"), sort=True
            ),
            report_dir=pathlib.PurePath.joinpath(TEST_REPORT_DIR),
        )
