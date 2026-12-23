"""Tests for the GSTT ACR protocol."""

# ruff: noqa: PT009 PT027 SLF001

# Python imports
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

# Module imports
import numpy as np
import openpyxl
import pydicom
import pytest
from PIL import Image as PILImage
from pydicom.uid import GrayscaleSoftcopyPresentationStateStorage, generate_uid

# Local imports
import hazenlib
from hazenlib.orchestration import init_task
from hazenlib.protocols import engine
from hazenlib.protocols.acr_gstt import ROLES, ACRGSTTProtocol, match_role
from hazenlib.protocols.engine import (
    Cell,
    Table,
    TableRow,
    Step,
    StepOutcome,
    detect_vendor,
)
from hazenlib.protocols.outputs import (
    ImageGroup,
    table_records,
    write_records,
    write_workbook,
)
from hazenlib.types import Measurement, Result
from hazenlib.utils import wait_on_parallel_results
from tests import TEST_DATA_DIR, mock_detect_orientation
from tests.test_acr_remote import make_dicomdir

SUPPORTED = ACRGSTTProtocol.supported_vendors

SIEMENS_T1 = TEST_DATA_DIR / "acr" / "Siemens_Sola_1.5T_T1"
GE_T1 = TEST_DATA_DIR / "acr" / "GE_Artist_1.5T_T1"
SIEMENS_ENHANCED = SIEMENS_T1  # one Enhanced MR Image Storage file
LOGGER = "hazenlib.protocols.acr_gstt"
PHILIPS_SESSION = (
    TEST_DATA_DIR / "acr" / "Philips_Ingenia_Ambition_1.5T_all_series"
)


def make_session(root: Path, roles: dict[str, Path]) -> Path:
    """Create a session folder of symlinked series named by role."""
    root.mkdir(parents=True, exist_ok=True)
    for name, src in roles.items():
        (root / name).symlink_to(src, target_is_directory=True)
    return root


def copy_series(
    src: Path,
    dest: Path,
    *,
    n: int | None = None,
    pixels: bool = True,
    **tags: object,
) -> list[Path]:
    """Copy *src* into *dest* as a new series, with header edits.

    A tag set to None is deleted. Files are numbered IM_0001... across
    the folder, as in a flat scanner export.
    """
    dest.mkdir(parents=True, exist_ok=True)
    tags = {"SeriesInstanceUID": generate_uid(), **tags}
    out = []
    for f in sorted(p for p in src.iterdir() if p.is_file())[:n]:
        ds = pydicom.dcmread(f, stop_before_pixels=not pixels)
        ds.SOPInstanceUID = generate_uid()
        for keyword, value in tags.items():
            if value is None:
                delattr(ds, keyword)
            else:
                setattr(ds, keyword, value)
        ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        path = dest / f"IM_{len(list(dest.iterdir())) + 1:04d}"
        ds.save_as(path, enforce_file_format=True)
        out.append(path)
    return out


def fake_result(task: str, *measurements: Measurement) -> Result:
    """Build a Result without reading DICOM metadata."""
    result = Result(task=task, _load_metadata=False)
    for m in measurements:
        result.add_measurement(m)
    result.add_report_image(f"/report/{task}.png")
    return result


COLUMNS = ["Head TRA", "Body TRA", "Body SAG", "Body COR"]
SLICE_WIDTH = Measurement("SliceWidth", 4.6, subtype="slice width")
UNIFORMITY = Measurement(
    "Uniformity",
    97.0,
    subtype="Integral uniformity",
    unit="%",
)
SNR = Measurement("SNR", 2000.0, type="normalised", subtype="subtraction")


def fake_init_task(task_name: str, files: list, **kwargs) -> Mock:
    """Stand-in for init_task returning canned results per task."""
    measurements = {
        "acr_slice_thickness": [SLICE_WIDTH],
        "acr_slice_position": [
            Measurement("SlicePosition", 0.5, subtype=f"bars slice {n}")
            for n in (1, 11)
        ],
        "acr_geometric_accuracy": [
            Measurement("GeometricAccuracy", 190.0, description=f"Slice {n}")
            for n in (1, 5)
        ],
        "acr_snr": [SNR],
    }.get(task_name, [UNIFORMITY])
    task = Mock()
    task.run.return_value = fake_result(task_name, *measurements)
    return task


class TestRoleMatching(unittest.TestCase):
    """Folder names map to roles regardless of case, separators and order."""

    def test_names(self) -> None:
        for name, role in {
            "Head_1": "Head_1",
            "HEAD1": "Head_1",
            "head-5": "Head_5",
            "Head_tra_1": "Head_1",
            "head tra 1": "Head_1",
            "Head_1_tra": "Head_1",
            "Head_axial_1": "Head_1",
            "Head1_ax": "Head_1",
            "HEAD2_rep": "Head_2",
            "Body_Sag_4": "Body_Sag_4",
            "body sag 4": "Body_Sag_4",
            "BODY_TRA_1": "Body_Tra_1",
            "Body_Ax_1": "Body_Tra_1",
            "BODY1_ax": "Body_Tra_1",
            "Body_Tra1": "Body_Tra_1",
            "Body1_tra": "Body_Tra_1",
            "Body_axial_1": "Body_Tra_1",
            "Body-tra-1": "Body_Tra_1",
            "BODY2_cor": "Body_Cor_2",
            "body3 axial": "Body_Tra_3",
            "body cor3 SENSE": "Body_Cor_3",
            "BODY4_sag_rotMAT": "Body_Sag_4",
            "Body_Sag_4_rotated": "Body_Sag_4",
            # Scanner series descriptions
            "WIP Head_1": "Head_1",
            "ACR_Head_1": "Head_1",
            "WIP ACR Head_1": "Head_1",
            "QA_Body_tra_1": "Body_Tra_1",
            "Head_01": "Head_1",
            "Body_trans_1": "Body_Tra_1",
            # Suffixes are ignored: of a Siemens ND copy and its corrected
            # series, discovery keeps the newer
            "Head_1_ND": "Head_1",
            # No role
            "RF_noise1": None,
            "Head_6": None,
            "Head_12": None,
            "Body_Sag_5": None,
            "Body_tra_5": None,
            "BODY1": None,  # no plane
            "Body_1": None,
            "Body_Sag_1_cor": None,  # two planes
            "Head_Sag_1": None,
            "Head_T1_1": None,
            "Body1axx": None,
            "my_Head_1": None,
            "DelRec - Head_1": None,
            "Survey": None,
            "T1W_FFE": None,
            "coil_image_test": None,
            "knee_coil_test": None,
            "DelRec - knee_coil_test": None,
        }.items():
            with self.subTest(name=name):
                self.assertEqual(match_role(name), role)

    def test_role_count(self) -> None:
        self.assertEqual(len(ROLES), 17)


class TestBuildSteps(unittest.TestCase):
    """Vendor rules from the GSTT work instruction."""

    @staticmethod
    def roles_for(steps: tuple[Step, ...], test: str) -> list[str]:
        return [s.role for s in steps if s.test == test]

    def test_siemens(self) -> None:
        steps = ACRGSTTProtocol.build_steps("siemens")
        self.assertEqual(len(steps), 21)
        self.assertEqual(self.roles_for(steps, "ghosting"), ["Head_1"])
        self.assertEqual(
            self.roles_for(steps, "geometric_accuracy"),
            ["Head_4", "Body_Tra_4", "Body_Sag_4", "Body_Cor_4"],
        )
        self.assertEqual(
            self.roles_for(steps, "uniformity"),
            ["Head_3", "Body_Tra_3", "Body_Sag_3", "Body_Cor_3"],
        )

    def test_philips_ghosting_uses_head_5(self) -> None:
        steps = ACRGSTTProtocol.build_steps("philips")
        self.assertEqual(self.roles_for(steps, "ghosting"), ["Head_5"])

    def test_ge_uses_series_1(self) -> None:
        steps = ACRGSTTProtocol.build_steps("ge")
        for test in (
            "slice_thickness",
            "slice_position",
            "geometric_accuracy",
        ):
            with self.subTest(test=test):
                self.assertEqual(
                    self.roles_for(steps, test),
                    ["Head_1", "Body_Tra_1", "Body_Sag_1", "Body_Cor_1"],
                )
        self.assertEqual(
            self.roles_for(steps, "uniformity"),
            ["Head_3", "Body_Tra_1", "Body_Sag_1", "Body_Cor_1"],
        )

    def test_snr_pairs_and_slice_width_source(self) -> None:
        snr = [
            s
            for s in ACRGSTTProtocol.build_steps("siemens")
            if s.test == "snr"
        ]
        self.assertEqual(
            [(s.role, s.subtract, s.slice_width_from) for s in snr],
            [
                ("Head_1", "Head_2", "Head_4"),
                ("Body_Tra_1", "Body_Tra_2", "Body_Tra_4"),
                ("Body_Sag_1", "Body_Sag_2", "Body_Sag_4"),
                ("Body_Cor_1", "Body_Cor_2", "Body_Cor_4"),
            ],
        )


class TestSessionAndVendor(unittest.TestCase):
    """Session discovery and vendor detection on real DICOM folders."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp)

    def test_roles_found_and_others_ignored(self) -> None:
        root = make_session(
            self.tmp / "s",
            {"HEAD1": SIEMENS_T1, "Body_Sag_4": SIEMENS_T1},
        )
        (root / "RF_noise1").mkdir()
        (root / "Head_2").mkdir()  # empty, so ignored
        (root / "hazen_report").mkdir()  # earlier output, not listed
        session = ACRGSTTProtocol.discover(root)
        self.assertEqual(list(session.roles), ["Head_1", "Body_Sag_4"])
        self.assertEqual(
            sorted(ls.path.name for ls in session.listed),
            ["Head_2", "RF_noise1"],
        )

    def test_duplicate_role_raises(self) -> None:
        root = make_session(
            self.tmp / "s",
            {"Head_1": SIEMENS_T1, "head-1": SIEMENS_T1},
        )
        with self.assertRaisesRegex(ValueError, "both match role Head_1"):
            ACRGSTTProtocol.discover(root)

    def test_missing_session_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            ACRGSTTProtocol.discover(self.tmp / "nope")

    def test_vendor_detected(self) -> None:
        root = make_session(self.tmp / "s", {"Head_1": SIEMENS_T1})
        self.assertEqual(
            detect_vendor(ACRGSTTProtocol.discover(root), SUPPORTED), "siemens"
        )

    def test_mixed_vendors_raise(self) -> None:
        root = make_session(
            self.tmp / "s",
            {"Head_1": SIEMENS_T1, "Head_2": GE_T1},
        )
        with self.assertRaisesRegex(ValueError, "single scanner"):
            detect_vendor(ACRGSTTProtocol.discover(root), SUPPORTED)

    def test_override_wins(self) -> None:
        root = make_session(
            self.tmp / "s",
            {"Head_1": SIEMENS_T1, "Head_2": GE_T1},
        )
        self.assertEqual(
            detect_vendor(
                ACRGSTTProtocol.discover(root), SUPPORTED, override="Philips"
            ),
            "philips",
        )

    def test_canon_refused(self) -> None:
        canon = self.tmp / "canon"
        canon.mkdir()
        for src in sorted(SIEMENS_T1.iterdir()):
            ds = pydicom.dcmread(src)
            ds.Manufacturer = "Canon Medical Systems"
            ds.save_as(canon / src.name)
        root = make_session(self.tmp / "s", {"Head_1": canon})
        with self.assertRaisesRegex(ValueError, "'canon' is not covered"):
            detect_vendor(ACRGSTTProtocol.discover(root), SUPPORTED)

    def test_summary_names_ignored_folders(self) -> None:
        root = make_session(self.tmp / "s", {"Head_1": SIEMENS_T1})
        (root / "Head_2").mkdir()  # empty, so ignored
        protocol = ACRGSTTProtocol(root, report=False)
        line = protocol.summary([]).splitlines()[0]
        self.assertTrue(
            line.endswith(" - 1 roles found · listed: 1 ignored (Head_2)"),
            line,
        )

    def test_no_roles_raises(self) -> None:
        (self.tmp / "s" / "RF_noise1").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "No role folders"):
            ACRGSTTProtocol(self.tmp / "s")


class TestSeriesDiscovery(unittest.TestCase):
    """Roles matched on the headers of a scanner export."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.root = self.tmp / "26082815"

    def series(self, role: str, dest: Path, **tags: Any) -> list[Path]:
        return copy_series(PHILIPS_SESSION / role, dest, **tags)

    def test_flat_export(self) -> None:
        flat = self.root / "15440002"
        head = self.series(
            "Head_1",
            flat,
            SeriesDescription="WIP Head_1",
            ProtocolName="Head_2",  # SeriesDescription wins
            SeriesNumber=201,
        )
        self.series("Head_2", flat, SeriesDescription="Survey")
        self.series("Head_3", flat, SeriesDescription="DelRec - Head_1")
        # Matched on ProtocolName when SeriesDescription has no role
        self.series(
            "Body_Sag_4",
            flat,
            SeriesDescription="sT1",
            ProtocolName="Body_sag_4",
            SeriesNumber=1601,
        )
        # A presentation state (SeriesNumber 0) named like a role, and a
        # Philips private object in Head_1's series: Rows but no pixels
        copy_series(
            flat,
            self.tmp / "objects",
            n=1,
            pixels=False,
            SOPClassUID=GrayscaleSoftcopyPresentationStateStorage,
            SeriesNumber=0,
            SeriesDescription="Body_Sag_3",
            Rows=None,
        )
        copy_series(
            flat,
            self.tmp / "objects",
            n=1,
            pixels=False,
            SOPClassUID="1.3.46.670589.11.0.0.12.2",
            SeriesInstanceUID=pydicom.dcmread(head[0]).SeriesInstanceUID,
        )
        for f in (self.tmp / "objects").iterdir():
            f.rename(flat / f"PS_{f.name}")

        with self.assertLogs(LOGGER, "INFO") as logs:
            session = ACRGSTTProtocol.discover(self.root)
        self.assertEqual(
            {name: rs.series_number for name, rs in session.roles.items()},
            {"Head_1": "201", "Body_Sag_4": "1601"},
        )
        self.assertEqual(
            sorted(Path(f).name for f in session.roles["Head_1"].files),
            [f.name for f in head],
        )
        self.assertEqual(session.roles["Head_1"].path, flat.resolve())
        self.assertEqual(
            sorted(ls.series_description for ls in session.listed),
            ["DelRec - Head_1", "Survey"],
        )
        log = "\n".join(logs.output)
        self.assertIn("Series 201 'WIP Head_1' is Head_1", log)
        self.assertIn("do not match a role: series", log)
        self.assertIn("No series found for Head_2, Head_3,", log)

    def test_nested_with_and_without_dicomdir(self) -> None:
        for dicomdir in (False, True):
            with self.subTest(dicomdir=dicomdir):
                root = self.tmp / str(dicomdir)
                head = self.series(
                    "Head_1",
                    root / "DICOM" / "0001" / "0001",
                    SeriesDescription="Head_1",
                )
                enhanced = copy_series(
                    SIEMENS_ENHANCED,
                    root / "DICOM" / "0002" / "0001",
                    SeriesDescription="Head_3",
                )
                if dicomdir:
                    make_dicomdir(
                        root,
                        {
                            "Head_1": [
                                f.relative_to(root).as_posix() for f in head
                            ],
                            "Head_3": [
                                enhanced[0].relative_to(root).as_posix(),
                            ],
                        },
                    )
                with self.assertLogs(LOGGER, "WARNING") as logs:
                    session = ACRGSTTProtocol.discover(root)
                self.assertEqual(
                    {n: len(rs.files) for n, rs in session.roles.items()},
                    {"Head_1": 11, "Head_3": 1},
                )
                self.assertNotIn("DICOMDIR", "\n".join(logs.output))

    def test_role_folders_take_priority(self) -> None:
        make_session(self.root, {"Head_1": SIEMENS_T1})
        self.series(
            "Body_Sag_4",
            self.root / "export",
            SeriesDescription="Body_Sag_4",
        )
        session = ACRGSTTProtocol.discover(self.root)
        self.assertEqual(list(session.roles), ["Head_1"])
        self.assertEqual([ls.path.name for ls in session.listed], ["export"])

    def test_newer_of_two_series_is_used(self) -> None:
        # Siemens numbers the distortion-corrected series after its ND copy
        self.series(
            "Head_4",
            self.root / "a",
            SeriesDescription="Head_4",
            SeriesNumber=4001,
        )
        self.series(
            "Head_4",
            self.root / "b",
            SeriesDescription="Head_4_ND",
            SeriesNumber=3001,
        )
        with self.assertLogs(LOGGER, "WARNING") as logs:
            session = ACRGSTTProtocol.discover(self.root)
        self.assertEqual(session.roles["Head_4"].series_number, "4001")
        self.assertEqual(
            [ls.series_description for ls in session.listed], ["Head_4_ND"]
        )
        self.assertIn("the newer of two candidates", logs.output[0])

    def test_two_scanners_raise(self) -> None:
        self.series("Head_1", self.root, DeviceSerialNumber="A")
        self.series("Head_2", self.root, DeviceSerialNumber="B")
        with self.assertRaisesRegex(ValueError, "more than one scanner"):
            ACRGSTTProtocol.discover(self.root)


@patch("hazenlib.protocols.engine.init_task", side_effect=fake_init_task)
class TestRun(unittest.TestCase):
    """Staging, skipping and failure handling, with tasks mocked out."""

    def setUp(self) -> None:
        self.detect = mock_detect_orientation(self)
        self.tmp = Path(tempfile.mkdtemp())
        self.root = make_session(
            self.tmp / "s",
            {f"Head_{n}": SIEMENS_T1 for n in range(1, 6)},
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp)

    def run_protocol(self) -> tuple[ACRGSTTProtocol, list]:
        protocol = ACRGSTTProtocol(self.root, report=False)
        return protocol, protocol.run(debug=True)

    def test_table_columns_by_coil_and_plane(self, *_mocks: Mock) -> None:
        protocol, outcomes = self.run_protocol()
        table = protocol.table(outcomes)
        self.assertEqual(
            table.columns,
            ("Head TRA", "Body TRA", "Body SAG", "Body COR"),
        )
        rows = {(r.test, r.measurement): r.cells for r in table.rows}
        red = Cell(None, missing=True)
        # Body roles are missing, so red; ghosting is head-only, so blank
        self.assertEqual(
            rows["uniformity", "Integral uniformity"],
            {
                "Head TRA": Cell(UNIFORMITY.value, "%"),
                "Body TRA": red,
                "Body SAG": red,
                "Body COR": red,
            },
        )
        # SNR records the measured slice width it was normalised by,
        # below the SNR value
        self.assertEqual(
            [r.measurement for r in table.rows if r.test == "snr"],
            ["Normalised SNR (subtraction)", "Slice width used"],
        )
        self.assertEqual(
            rows["snr", "Slice width used"],
            {
                "Head TRA": Cell(SLICE_WIDTH.value, "mm"),
                "Body TRA": red,
                "Body SAG": red,
                "Body COR": red,
            },
        )
        # fake_init_task gives ghosting the uniformity measurement
        self.assertEqual(
            rows["ghosting", "Integral uniformity"],
            {"Head TRA": Cell(UNIFORMITY.value, "%")},
        )

    @staticmethod
    def outcome(outcomes: list, role: str, test: str):  # noqa: ANN205
        return next(
            o for o in outcomes if o.step.role == role and o.step.test == test
        )

    @staticmethod
    def snr_call(init: Mock):  # noqa: ANN205
        return next(c for c in init.call_args_list if c[0][0] == "acr_snr")

    def test_missing_roles_are_skipped(self, _init: Mock) -> None:
        _, outcomes = self.run_protocol()
        head = [o for o in outcomes if o.step.role.startswith("Head")]
        body = [o for o in outcomes if o.step.role.startswith("Body")]
        self.assertTrue(all(o.status == "ok" for o in head))
        self.assertTrue(all(o.status == "skipped" for o in body))
        self.assertEqual(
            self.outcome(outcomes, "Body_Tra_3", "uniformity").detail,
            "missing Body_Tra_3",
        )

    def test_snr_uses_measured_slice_width(self, init: Mock) -> None:
        protocol, outcomes = self.run_protocol()
        snr_call = self.snr_call(init)
        self.assertEqual(snr_call.kwargs["measured_slice_width"], 4.6)
        # The repeat's files, not its folder, which may hold every series
        self.assertEqual(
            snr_call.kwargs["subtract"],
            list(protocol.session.roles["Head_2"].files),
        )
        snr = self.outcome(outcomes, "Head_1", "snr")
        self.assertEqual(snr.slice_width, 4.6)
        self.assertEqual(snr.slice_width_source, "Head_4")

    def test_snr_falls_back_to_nominal(self, init: Mock) -> None:
        def broken_thickness(task_name: str, files: list, **kwargs) -> Mock:
            if task_name == "acr_slice_thickness":
                msg = "no ramps found"
                raise RuntimeError(msg)
            return fake_init_task(task_name, files, **kwargs)

        init.side_effect = broken_thickness
        protocol, outcomes = self.run_protocol()

        thickness = self.outcome(outcomes, "Head_4", "slice_thickness")
        self.assertEqual(thickness.status, "failed")
        self.assertIn("RuntimeError: no ramps found", thickness.detail)

        snr_call = self.snr_call(init)
        self.assertIsNone(snr_call.kwargs["measured_slice_width"])
        snr = self.outcome(outcomes, "Head_1", "snr")
        self.assertEqual(snr.status, "ok")
        self.assertTrue(snr.slice_width_source.startswith("nominal"))

        # The nominal width gets its own row so it stands out
        rows = {
            (r.test, r.measurement): r.cells
            for r in protocol.table(outcomes).rows
        }
        self.assertEqual(
            rows["snr", "Slice width used (nominal)"]["Head TRA"],
            Cell(5.0, "mm"),  # SliceThickness of the Siemens T1 data
        )
        self.assertNotIn(("snr", "Slice width used"), rows)

    def test_snr_without_repeat_is_skipped(self, init: Mock) -> None:
        (self.root / "Head_2").unlink()
        _, outcomes = self.run_protocol()
        snr = self.outcome(outcomes, "Head_1", "snr")
        self.assertEqual(snr.status, "skipped")
        self.assertEqual(snr.detail, "missing Head_2")
        self.assertNotIn(
            "acr_snr",
            [c[0][0] for c in init.call_args_list],
        )

    def test_system_exit_is_a_failure(self, init: Mock) -> None:
        def exits(task_name: str, files: list, **kwargs) -> Mock:
            if task_name == "acr_ghosting":
                raise SystemExit
            return fake_init_task(task_name, files, **kwargs)

        init.side_effect = exits
        _, outcomes = self.run_protocol()
        self.assertEqual(
            self.outcome(outcomes, "Head_1", "ghosting").status,
            "failed",
        )

    def test_no_final_measurements_is_a_failure(self, init: Mock) -> None:
        # Tasks log and swallow their own errors, returning a result
        # with only intermediate measurements, or none at all
        intermediate = Measurement(
            "Uniformity",
            1.0,
            visibility="intermediate",
        )
        for name, measurements, status in (
            ("intermediate only", (intermediate,), "failed"),
            ("none", (), "failed"),
            ("final and intermediate", (UNIFORMITY, intermediate), "ok"),
        ):
            result = fake_result("acr_uniformity", *measurements)

            def swallows(task_name: str, files: list, **kwargs) -> Mock:
                task = fake_init_task(task_name, files, **kwargs)
                if task_name == "acr_uniformity":
                    task.run.return_value = result  # noqa: B023
                return task

            init.side_effect = swallows
            with self.subTest(name):
                protocol, outcomes = self.run_protocol()
                uniformity = self.outcome(outcomes, "Head_3", "uniformity")
                self.assertEqual(uniformity.status, status)
                # Kept, so its report images are still shown
                self.assertIs(uniformity.result, result)
                if status == "ok":
                    continue
                self.assertEqual(
                    uniformity.detail,
                    "no final measurements (see the log)",
                )
                rows = [
                    r
                    for r in protocol.table(outcomes).rows
                    if r.test == "uniformity"
                ]
                self.assertEqual(
                    rows[0].cells["Head TRA"],
                    Cell(None, missing=True, failed=True),
                )
                self.assertIn(
                    "FAILED  Head_3      uniformity",
                    protocol.summary(outcomes),
                )

    def test_orientation_detected_once_per_role(self, init: Mock) -> None:
        def role_of(files: list) -> str:
            return Path(files[0]).relative_to(self.root.resolve()).parts[0]

        # A different correction per role, so each must reach its own steps
        expected = {f"Head_{n}": (n, n % 2 == 0) for n in range(1, 6)}
        self.detect.side_effect = lambda files: expected[role_of(files)]
        self.run_protocol()

        # Head_5 is in the session, but no Siemens step uses it
        self.assertEqual(
            sorted(role_of(c.args[0]) for c in self.detect.call_args_list),
            ["Head_1", "Head_2", "Head_3", "Head_4"],
        )
        for c in init.call_args_list:
            with self.subTest(task=c.args[0], role=role_of(c.args[1])):
                self.assertEqual(
                    c.kwargs["orientation"],
                    expected[role_of(c.args[1])],
                )
        snr_call = self.snr_call(init)
        self.assertEqual(snr_call.kwargs["orientation2"], expected["Head_2"])

    def test_report_dir_per_role(self, init: Mock) -> None:
        protocol = ACRGSTTProtocol(self.root, report_dir=self.tmp / "rep")
        protocol.run(debug=True)
        uniformity = next(
            c for c in init.call_args_list if c[0][0] == "acr_uniformity"
        )
        self.assertEqual(
            Path(uniformity.kwargs["report_dir"]),
            self.tmp / "rep" / "Head_3",
        )


class TestDetectOrientation(unittest.TestCase):
    """Stage 0 detection gives None, not an error, when it cannot run."""

    def test_detect_orientation(self) -> None:
        files = sorted(str(p) for p in SIEMENS_T1.glob("*.dcm"))
        mirrored = sorted(
            str(p) for p in (PHILIPS_SESSION / "Body_Sag_1").glob("*.dcm")
        )
        with tempfile.NamedTemporaryFile(suffix=".dcm") as junk:
            for name, args, side_effect, expected in (
                ("standard", files, None, (0, False)),
                ("mirrored", mirrored, None, (0, True)),
                ("unreadable", [junk.name], None, None),
                ("exits", files, SystemExit, None),
            ):
                with (
                    self.subTest(name),
                    patch(
                        "hazenlib.protocols.engine.ACRObject",
                        side_effect=side_effect,
                        wraps=engine.ACRObject,
                    ),
                ):
                    self.assertEqual(
                        engine.detect_orientation(args),
                        expected,
                    )


@patch("hazenlib.protocols.engine.init_task", side_effect=fake_init_task)
@patch(
    "hazenlib.protocols.engine.wait_on_parallel_results",
    # Mocked tasks do not survive into worker processes, so run in-process
    side_effect=lambda f, args, **_: wait_on_parallel_results(
        f, args, debug=True
    ),
)
class TestCliOutput(unittest.TestCase):
    """Where ``hazen acr_gstt`` writes its result rows."""

    def setUp(self) -> None:
        mock_detect_orientation(self)
        self.tmp = Path(tempfile.mkdtemp()).resolve()
        self.root = make_session(
            self.tmp / "s",
            {f"Head_{n}": SIEMENS_T1 for n in range(1, 6)},
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp)

    def test_result_path(self, *_mocks: Mock) -> None:
        header = ["test", "measurement", *COLUMNS]
        custom = self.tmp / "custom.json"
        default = {
            fmt: self.root / f"hazen_results.{fmt}"
            for fmt in ("xlsx", "csv", "tsv", "json")
        }
        outputs = (custom, *default.values())
        for extra, written in [
            ([], default["xlsx"]),
            (["--format", "csv"], default["csv"]),
            (["--format", "tsv"], default["tsv"]),
            (["--format", "json"], default["json"]),
            (["--result", str(custom), "--format", "json"], custom),
            (["--result", "-", "--format", "csv"], None),
        ]:
            with self.subTest(extra=extra):
                for path in outputs:
                    path.unlink(missing_ok=True)
                argv = ["hazen", "acr_gstt", str(self.root), "--no-report"]
                with (
                    patch.object(sys, "argv", [*argv, *extra]),
                    patch("sys.stdout", new_callable=io.StringIO) as out,
                ):
                    hazenlib.main()
                self.assertEqual(
                    [p for p in outputs if p.exists()],
                    [written] if written else [],
                )
                if written is None:
                    lines = out.getvalue().splitlines()
                    self.assertIn(",".join(header), lines)
                    # Units go with the value; missing cells are empty
                    self.assertIn(
                        "uniformity,Integral uniformity,97.0 %,,,",
                        lines,
                    )
                    # Nobody has checked the images
                    self.assertIn("confirmation,,not confirmed,,,", lines)
                    self.assertNotIn("Results:", out.getvalue())
                    continue
                self.assertIn(f"Results: {written}", out.getvalue())
                if written.suffix == ".json":
                    records = json.loads(written.read_text())
                    self.assertEqual(list(records[0]), header)
                elif written.suffix in {".csv", ".tsv"}:
                    first = written.read_text().splitlines()[0]
                    sep = "," if written.suffix == ".csv" else "\t"
                    self.assertEqual(first, sep.join(header))
                else:
                    ws = openpyxl.load_workbook(written)["Results"]
                    self.assertEqual([c.value for c in ws[1]], header)

    def test_xlsx_to_stdout_is_rejected(
        self,
        _wait: Mock,
        init_task: Mock,
    ) -> None:
        argv = ["hazen", "acr_gstt", str(self.root), "--result", "-"]
        with (
            patch.object(sys, "argv", argv),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()) as err,
            self.assertRaises(SystemExit) as raised,
        ):
            hazenlib.main()
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("xlsx", err.getvalue())
        self.assertIn("csv, tsv or json", err.getvalue())
        init_task.assert_not_called()  # refused before running anything


class TestOutputs(unittest.TestCase):
    """Record writers."""

    records = [
        {"role": "Head_3", "value": 97.0, "unit": "%"},
        {"role": "Head_5", "value": 0.08, "unit": "%"},
    ]

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp)

    def test_csv_and_json(self) -> None:
        write_records(self.records, "csv", self.tmp / "r.csv")
        self.assertEqual(
            (self.tmp / "r.csv").read_text().splitlines(),
            ["role,value,unit", "Head_3,97.0,%", "Head_5,0.08,%"],
        )
        write_records(self.records, "json", self.tmp / "r.json")
        self.assertEqual(
            json.loads((self.tmp / "r.json").read_text()),
            self.records,
        )

    def test_bad_format(self) -> None:
        with self.assertRaises(ValueError):
            write_records(self.records, "xml")

    def test_workbook(self) -> None:
        red = Cell(None, missing=True)
        table = Table(
            ("TRA", "SAG", "COR"),
            (
                TableRow(
                    "snr",
                    "Normalised SNR (smoothing)",
                    {"TRA": Cell(np.float64(2671.54)), "SAG": red},
                ),
                TableRow(
                    "slice_position",
                    "Length difference (slice 1)",
                    {"TRA": Cell(0.2, "mm"), "SAG": Cell(-0.59), "COR": red},
                ),
                # A missing cell is left empty whatever it holds
                TableRow(
                    "slice_position",
                    "Length difference (slice 11)",
                    {
                        "TRA": Cell(-1.76, "mm"),
                        "SAG": Cell(1.0, missing=True),
                        "COR": red,
                    },
                ),
            ),
        )
        tall, short = self.tmp / "tall.png", self.tmp / "short.png"
        PILImage.new("RGBA", (400, 600), "blue").save(tall)
        PILImage.new("RGBA", (400, 300), "blue").save(short)
        images_only = "an_images_only_test_with_a_long_name"
        # Image sheets follow the results order, then tests only here
        images = {
            images_only: [ImageGroup("TRA_Extra", (str(short),))],
            "other": [],
            "slice_position": [
                ImageGroup("SAG_SlicePosition", (str(tall), str(short))),
                ImageGroup("TRA_SlicePosition", (str(short),)),
            ],
            "snr": [ImageGroup("TRA_SNR", (str(short),))],
        }
        path = self.tmp / "r.xlsx"
        write_workbook(table, images, path)
        wb = openpyxl.load_workbook(path)
        self.assertEqual(
            wb.sheetnames,
            ["Results", "snr", "slice_position", images_only[:31]],
        )

        ws = wb["Results"]
        self.assertEqual(
            [[c.value for c in row] for row in ws.iter_rows()],
            [
                ["test", "measurement", "TRA", "SAG", "COR"],
                ["snr", "Normalised SNR (smoothing)", 2671.54, None, None],
                [
                    "slice_position",
                    "Length difference (slice 1)",
                    0.2,
                    -0.59,
                    None,
                ],
                [None, "Length difference (slice 11)", -1.76, None, None],
            ],
        )
        self.assertTrue(ws["A1"].font.b)
        self.assertEqual([str(r) for r in ws.merged_cells.ranges], ["A3:A4"])
        self.assertEqual(ws["A3"].alignment.vertical, "top")
        self.assertEqual(
            [ws[c].number_format for c in ("C2", "C3", "D3")],
            ["General", 'General" mm"', "General"],
        )
        # Red only where a step was skipped or failed, not for blanks
        self.assertEqual(
            [
                c.coordinate
                for row in ws.iter_rows(min_row=2)
                for c in row
                if c.fill.fill_type == "solid"
            ],
            ["D2", "E3", "D4", "E4"],
        )
        self.assertEqual(ws["D2"].fill.fgColor.rgb, "00FFC7CE")

        ws = wb["slice_position"]
        self.assertTrue(ws["A1"].font.b)
        headings = {c.value: c.row for c in ws["A"] if c.value is not None}
        # Next group below the tallest image: 600 px scaled to 540 px is
        # 27 rows of 20 px, after the heading row and before a gap row
        self.assertEqual(
            headings,
            {"SAG_SlicePosition": 1, "TRA_SlicePosition": 30},
        )
        loaded = ws._images  # type: ignore[attr-defined]
        self.assertEqual(
            [(i.anchor._from.row + 1, i.anchor._from.col) for i in loaded],
            [(2, 0), (2, 1), (31, 0)],
        )
        self.assertEqual({i.anchor.ext.width for i in loaded}, {360 * 9525})
        with zipfile.ZipFile(path) as xlsx:
            media = [n for n in xlsx.namelist() if "/media/" in n]
        self.assertEqual(len(media), 5)
        self.assertTrue(all(n.endswith(".jpeg") for n in media))

        self.assertEqual(
            table_records(table),
            [
                {
                    "test": "snr",
                    "measurement": "Normalised SNR (smoothing)",
                    "TRA": 2671.54,
                    "SAG": "",
                    "COR": "",
                },
                {
                    "test": "slice_position",
                    "measurement": "Length difference (slice 1)",
                    "TRA": "0.2 mm",
                    "SAG": -0.59,
                    "COR": "",
                },
                {
                    "test": "slice_position",
                    "measurement": "Length difference (slice 11)",
                    "TRA": "-1.76 mm",
                    "SAG": "",
                    "COR": "",
                },
            ],
        )

        write_workbook(table, {}, self.tmp / "no_images.xlsx")
        self.assertEqual(
            openpyxl.load_workbook(self.tmp / "no_images.xlsx").sheetnames,
            ["Results"],
        )


@pytest.mark.slow
class TestPhilipsSession(unittest.TestCase):
    """End to end on the scrubbed Philips Head 1-5 / Body Sag 1-4 data."""

    protocol: ACRGSTTProtocol
    outcomes: list[StepOutcome]
    report_dir: Path

    @classmethod
    def setUpClass(cls) -> None:
        # Tasks create their report folders even without --report
        cls.report_dir = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, cls.report_dir)
        cls.protocol = ACRGSTTProtocol(
            PHILIPS_SESSION,
            report=False,
            report_dir=cls.report_dir,
        )
        cls.outcomes = cls.protocol.run()

    def test_statuses(self) -> None:
        self.assertEqual(self.protocol.vendor, "philips")
        ran = {o.step.role for o in self.outcomes if o.status == "ok"}
        self.assertEqual(
            ran,
            {"Head_1", "Head_3", "Head_4", "Head_5"}
            | {"Body_Sag_1", "Body_Sag_3", "Body_Sag_4"},
        )
        self.assertFalse(any(o.status == "failed" for o in self.outcomes))
        skipped = {o.step.role for o in self.outcomes if o.status == "skipped"}
        self.assertTrue(
            all(r.startswith(("Body_Tra", "Body_Cor")) for r in skipped)
        )

    def test_matches_individual_tasks(self) -> None:
        """Protocol output must equal running each task on its own."""
        for o in self.outcomes:
            if o.status != "ok":
                continue
            if o.result is None:
                self.fail(f"{o.step.role} {o.step.test} has no result")
            with self.subTest(role=o.step.role, test=o.step.test):
                kwargs: dict[str, Any] = {}
                if o.step.subtract:
                    kwargs["subtract"] = str(PHILIPS_SESSION / o.step.subtract)
                    kwargs["measured_slice_width"] = o.slice_width
                files = [
                    str(p) for p in (PHILIPS_SESSION / o.step.role).iterdir()
                ]
                expected = init_task(
                    o.step.task,
                    files,
                    report=False,
                    report_dir=str(self.report_dir / "individual"),
                    **kwargs,
                ).run()
                self.assertEqual(
                    o.result.measurements,
                    expected.measurements,
                )

    def test_snr_slice_width_from_head_4(self) -> None:
        snr = next(
            o
            for o in self.outcomes
            if o.step.role == "Head_1" and o.step.test == "snr"
        )
        thickness = next(
            o
            for o in self.outcomes
            if o.step.role == "Head_4" and o.step.test == "slice_thickness"
        )
        if thickness.result is None:
            self.fail("Head_4 slice thickness has no result")
        self.assertEqual(
            snr.slice_width,
            thickness.result.get_measurement(subtype="slice width")[0].value,
        )


@pytest.mark.slow
class TestCli(unittest.TestCase):
    """``hazen acr_gstt`` on real data writes the results xlsx, returns 0."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp)

    def test_cli(self) -> None:
        root = make_session(
            self.tmp / "s",
            {
                p.name: p
                for p in PHILIPS_SESSION.iterdir()
                if p.name.startswith(("Head", "Body"))
            },
        )
        argv = ["hazen", "acr_gstt", str(root), "--no-report"]
        with (
            patch.object(sys, "argv", argv),
            patch("sys.stdout", new_callable=io.StringIO) as out,
        ):
            hazenlib.main()
        self.assertIn("failed 0", out.getvalue())
        ws = openpyxl.load_workbook(root / "hazen_results.xlsx")["Results"]
        header = [c.value for c in ws[1]]
        self.assertEqual(header, ["test", "measurement", *COLUMNS])
        rows = {(r[0].value, r[1].value): r for r in ws.iter_rows(min_row=2)}
        # Head uniformity from Head_3, body sagittal geometry from Body_Sag_4
        for column, key in [
            ("Head TRA", ("uniformity", "Integral uniformity")),
            (
                "Body SAG",
                ("geometric_accuracy", "Slice 1 Horizontal distance"),
            ),
        ]:
            with self.subTest(column=column, test=key[0]):
                cell = rows[key][header.index(column)]
                self.assertIsInstance(cell.value, (int, float))


@pytest.mark.slow
@unittest.skipUnless(
    os.environ.get("HAZEN_GSTT_SESSION"),
    "set HAZEN_GSTT_SESSION to a full local session to run",
)
class TestLocalFullSession(unittest.TestCase):
    """Every step succeeds on a complete local session (not committed)."""

    def test_all_steps_ok(self) -> None:
        protocol = ACRGSTTProtocol(
            os.environ["HAZEN_GSTT_SESSION"],
            report=False,
        )
        outcomes = protocol.run()
        self.assertEqual(
            [(o.step.role, o.step.test) for o in outcomes if o.status != "ok"],
            [],
        )
        self.assertTrue(protocol.table(outcomes).rows)
