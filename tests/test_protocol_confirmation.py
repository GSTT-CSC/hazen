"""Tests for failed, confirmed and rejected images in protocol results."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import openpyxl

from hazenlib.protocols.acr_gstt import ACRGSTTProtocol
from hazenlib.protocols.engine import Answer, Cell, StepOutcome
from hazenlib.protocols.outputs import table_records, write_workbook
from hazenlib.types import Measurement, Result
from tests import TEST_DATA_DIR, mock_detect_orientation

SIEMENS_T1 = TEST_DATA_DIR / "acr" / "Siemens_Sola_1.5T_T1"

HEAD = "Head TRA"
AT = "2026-12-23T12:00:00"
FAILED = Cell(None, missing=True, failed=True)
POSITION_1 = ("slice_position", "Length difference (slice 1)")
POSITION_11 = ("slice_position", "Length difference (slice 11)")
SNR = ("snr", "Normalised SNR (subtraction)")


def position(slice_number: int, value: float) -> Measurement:
    return Measurement(
        "SlicePosition",
        value,
        subtype="length difference",
        description=f"Slice {slice_number} series_1_{slice_number}",
        unit="mm",
    )


def distance(slice_number: int, value: float) -> Measurement:
    return Measurement(
        "GeometricAccuracy",
        value,
        subtype=f"Slice {slice_number} Horizontal distance",
        unit="mm",
    )


MEASUREMENTS: dict[object, list[Measurement]] = {
    "acr_slice_thickness": [
        Measurement("SliceWidth", 4.0, subtype="slice width", unit="mm"),
    ],
    "acr_slice_position": [position(1, 0.5), position(11, -1.5)],
    "acr_geometric_accuracy": [distance(1, 190.1), distance(5, 190.5)],
    "acr_uniformity": [
        Measurement(
            "Uniformity", 97.0, subtype="Integral uniformity", unit="%"
        ),
    ],
    "acr_ghosting": [
        Measurement("Ghosting", 0.1, subtype="signal ghosting", unit="%"),
    ],
}


class ProtocolCase(unittest.TestCase):
    """GSTT session with the head coil only and the tasks mocked out."""

    def setUp(self) -> None:
        mock_detect_orientation(self)
        self.root = Path(tempfile.mkdtemp()).resolve()
        self.addCleanup(shutil.rmtree, self.root)
        for n in range(1, 6):
            (self.root / f"Head_{n}").symlink_to(SIEMENS_T1)
        self.measurements = dict(MEASUREMENTS)
        patcher = patch(
            "hazenlib.protocols.engine.init_task",
            side_effect=self.fake_init_task,
        )
        self.init_task = patcher.start()
        self.addCleanup(patcher.stop)

    def fake_init_task(self, task: str, _files: list, **kwargs) -> Mock:
        """Canned measurements; SNR depends on the slice width given."""
        result = Result(task=task, _load_metadata=False)
        width = kwargs.get("measured_slice_width") or 5.0
        snr = Measurement(
            "SNR", 1000 / width, type="normalised", subtype="subtraction"
        )
        # A (role, task) entry overrides the task's for one role
        role = Path(kwargs["report_dir"]).name
        default = self.measurements.get(task, [snr])
        for m in self.measurements.get((role, task), default):
            result.add_measurement(m)
        return Mock(run=Mock(return_value=result))

    def add_body_tra(self) -> None:
        for n in range(1, 5):
            (self.root / f"Body_Tra_{n}").symlink_to(SIEMENS_T1)

    def run_protocol(self) -> tuple[ACRGSTTProtocol, list[StepOutcome]]:
        protocol = ACRGSTTProtocol(self.root, report=False)
        return protocol, protocol.run(debug=True)

    @staticmethod
    def answers(
        outcomes: list[StepOutcome],
        *rejected: tuple,
    ) -> dict[tuple[str, str, int | None], Answer]:
        """Confirm every measured image except *rejected*.

        Each is (test, slice), or (role, test, slice) for one role.
        """
        return {
            (o.step.role, o.step.test, n): Answer(
                confirmed=not {
                    (o.step.test, n),
                    (o.step.role, o.step.test, n),
                }
                & set(rejected),
                at=AT,
                by="Sam",
            )
            for o in outcomes
            for n, check in o.images.items()
            if check.state != "failed"
        }

    def confirm(
        self,
        protocol: ACRGSTTProtocol,
        outcomes: list[StepOutcome],
        *rejected: tuple,
    ) -> list[StepOutcome]:
        # In-process, as mocked tasks do not survive into workers
        return protocol.confirm(
            outcomes, self.answers(outcomes, *rejected), debug=True
        )

    @staticmethod
    def head(
        protocol: ACRGSTTProtocol,
        outcomes: list[StepOutcome],
    ) -> dict[tuple[str, str], Cell | None]:
        """Head coil column of the results table."""
        return {
            (r.test, r.measurement): r.cells.get(HEAD)
            for r in protocol.table(outcomes).rows
        }

    @staticmethod
    def outcome(outcomes: list[StepOutcome], test: str) -> StepOutcome:
        return next(o for o in outcomes if o.step.test == test)


class TestHalfFailedTest(ProtocolCase):
    """A slice hazen could not measure fails without losing the other."""

    def test_other_slice_keeps_its_value(self) -> None:
        self.measurements["acr_slice_position"] = [position(11, -1.5)]
        protocol, outcomes = self.run_protocol()

        failed = self.outcome(outcomes, "slice_position")
        self.assertEqual(
            (failed.status, failed.detail),
            ("failed", "no measurement on slice 1 (see the log)"),
        )
        head = self.head(protocol, outcomes)
        self.assertEqual(head[POSITION_11], Cell(-1.5, "mm"))
        # No coil or plane measured slice 1, so its label is not known
        self.assertEqual(head["slice_position", "Slice 1"], FAILED)
        self.assertEqual(
            self.outcome(outcomes, "geometric_accuracy").status, "ok"
        )

    def test_slice_named_by_another_column(self) -> None:
        """Only the failed column is red, on the rows the other names."""
        self.add_body_tra()
        self.measurements["Head_4", "acr_slice_position"] = [
            position(11, -1.5)
        ]
        protocol, outcomes = self.run_protocol()
        rows = {
            (r.test, r.measurement): r.cells
            for r in protocol.table(outcomes).rows
        }
        self.assertEqual(rows[POSITION_1][HEAD], FAILED)
        self.assertEqual(rows[POSITION_1]["Body TRA"], Cell(0.5, "mm"))
        self.assertNotIn(("slice_position", "Slice 1"), rows)


class TestConfirm(ProtocolCase):
    """The user's answers change only the values of rejected images."""

    def test_rejected_image(self) -> None:
        protocol, before = self.run_protocol()
        after = self.confirm(protocol, before, ("slice_position", 1))

        self.assertEqual(
            [
                (o.step.test, o.status, o.detail)
                for o in after
                if o.status == "failed"
            ],
            [("slice_position", "failed", "slice 1 rejected")],
        )
        expected = self.head(protocol, before)
        # The number is kept, to compare with a manual measurement
        expected[POSITION_1] = Cell(0.5, "mm", failed=True)
        expected["confirmation", ""] = Cell("1 rejected")
        self.assertEqual(self.head(protocol, after), expected)
        # Nothing was measured again
        self.assertEqual(self.init_task.call_count, 6)

    def test_unanswered_image_is_an_error(self) -> None:
        protocol, outcomes = self.run_protocol()
        answers = self.answers(outcomes)
        del answers["Head_4", "slice_position", 11]
        with self.assertRaisesRegex(
            ValueError, r"Head_4 slice_position \(slice 11\)"
        ):
            protocol.confirm(outcomes, answers)

    def test_rejected_slice_thickness_recalculates_snr(self) -> None:
        for rejected, snr, label, width in (
            ((), 250.0, "Slice width used", 4.0),
            # 5 mm is the nominal width in the DICOM headers
            (
                (("slice_thickness", None),),
                200.0,
                "Slice width used (nominal)",
                5.0,
            ),
        ):
            with self.subTest(rejected=rejected):
                protocol, before = self.run_protocol()
                self.init_task.reset_mock()
                after = self.confirm(protocol, before, *rejected)
                head = self.head(protocol, after)
                self.assertEqual(head[SNR], Cell(snr))
                self.assertEqual(
                    {k[1]: v for k, v in head.items() if "width used" in k[1]},
                    {label: Cell(width, "mm")},
                )
                # Same ROIs, so the user's answer for SNR still stands
                self.assertEqual(
                    self.outcome(after, "snr").images[None].state, "confirmed"
                )
                # Only SNR is run again, on the same images
                self.assertEqual(
                    [c.args[0] for c in self.init_task.call_args_list],
                    ["acr_snr"] * len(rejected),
                )

    def test_only_the_rejected_roles_snr_is_recalculated(self) -> None:
        self.add_body_tra()
        protocol, before = self.run_protocol()
        self.init_task.reset_mock()
        after = self.confirm(
            protocol, before, ("Head_4", "slice_thickness", None)
        )
        self.init_task.assert_called_once()
        snr = next(r for r in protocol.table(after).rows if r.test == "snr")
        self.assertEqual(
            (snr.cells[HEAD], snr.cells["Body TRA"]),
            (Cell(200.0), Cell(250.0)),
        )

    def test_failed_image_stays_failed(self) -> None:
        """Whatever is answered for it, or for the other slice."""
        self.measurements["acr_slice_position"] = [position(11, -1.5)]
        protocol, before = self.run_protocol()
        answers = self.answers(before)
        answers["Head_4", "slice_position", 1] = Answer(True, AT)
        after = self.outcome(
            protocol.confirm(before, answers, debug=True), "slice_position"
        )
        self.assertEqual(after.images[1].state, "failed")
        self.assertEqual(
            (after.status, after.detail),
            ("failed", "no measurement on slice 1 (see the log)"),
        )

    def test_failed_or_rejected_snr_is_kept(self) -> None:
        """Rejected with slice thickness: recalculated, still failed.

        Failed in hazen: not run again.
        """
        both = (("slice_thickness", None), ("snr", None))
        protocol, before = self.run_protocol()
        after = self.confirm(protocol, before, *both)
        self.assertEqual(
            self.head(protocol, after)[SNR], Cell(200.0, failed=True)
        )
        snr = self.outcome(after, "snr")
        self.assertEqual(
            (snr.status, snr.detail),
            (
                "failed",
                "slice width 5.0 mm from nominal (DICOM) - Head_4 rejected;"
                " rejected",
            ),
        )

        self.measurements["acr_snr"] = []
        protocol, before = self.run_protocol()
        self.init_task.reset_mock()
        after = self.confirm(protocol, before, *both)
        self.init_task.assert_not_called()
        self.assertEqual(
            self.outcome(after, "snr").images[None].state, "failed"
        )


class TestConfirmationOutputs(ProtocolCase):
    """What the results say about each image and its confirmation."""

    def test_confirmation_row(self) -> None:
        protocol, before = self.run_protocol()
        for name, outcomes, text in (
            ("no answers", before, "not confirmed"),
            ("all confirmed", self.confirm(protocol, before), "confirmed"),
            (
                "rejected",
                self.confirm(
                    protocol, before, ("snr", None), ("slice_position", 1)
                ),
                "2 rejected",
            ),
        ):
            with self.subTest(name):
                row = protocol.table(outcomes).rows[-1]
                # Nothing to confirm on the body coil: it was skipped
                self.assertEqual(
                    (row.test, row.cells),
                    ("confirmation", {HEAD: Cell(text)}),
                )

    def test_confirmation_row_when_every_image_failed(self) -> None:
        self.measurements = dict.fromkeys([*MEASUREMENTS, "acr_snr"], [])
        protocol, outcomes = self.run_protocol()
        after = self.confirm(protocol, outcomes)
        for o in (outcomes, after):
            self.assertEqual(protocol.table(o).rows[-1].cells, {})

    def test_image_records(self) -> None:
        self.measurements["acr_geometric_accuracy"] = [distance(5, 190.5)]
        protocol, before = self.run_protocol()
        after = self.confirm(protocol, before, ("slice_position", 1))

        def record(test: str, n: int | str, answer: str, **extra: str) -> dict:
            return {
                "coil and plane": HEAD,
                "test": test,
                "slice": n,
                "image": answer,
                "time": AT,
                "name": "Sam",
                **extra,
            }

        no_answer = {"time": "", "name": ""}
        expected = [
            record("slice_thickness", "", "confirmed"),
            record("slice_position", 1, "rejected"),
            record("slice_position", 11, "confirmed"),
            record("geometric_accuracy", 1, "failed in hazen", **no_answer),
            record("geometric_accuracy", 5, "confirmed"),
            record("uniformity", "", "confirmed"),
            record("ghosting", "", "confirmed"),
            record("snr", "", "confirmed"),
        ]
        self.assertEqual(protocol.image_records(after), expected)
        self.assertEqual(
            {r["image"] for r in protocol.image_records(before)},
            {"not confirmed", "failed in hazen"},
        )

    def test_written_files(self) -> None:
        self.measurements["acr_geometric_accuracy"] = [distance(5, 190.5)]
        protocol, before = self.run_protocol()
        after = self.confirm(protocol, before, ("uniformity", None))
        table = protocol.table(after)
        records = {
            (r["test"], r["measurement"]): (r[HEAD], r["Body TRA"])
            for r in table_records(table)
        }
        uniformity = ("uniformity", "Integral uniformity")
        slice_1 = ("geometric_accuracy", "Slice 1")
        # Text formats have no colour, so failures are in words; a
        # skipped test stays empty
        self.assertEqual(records[uniformity], ("97.0 % (failed)", ""))
        self.assertEqual(records[slice_1], ("failed", ""))
        self.assertEqual(records["confirmation", ""], ("1 rejected", ""))

        path = self.root / "r.xlsx"
        write_workbook(table, {}, path, protocol.image_records(after))
        wb = openpyxl.load_workbook(path)
        self.assertEqual(wb.sheetnames, ["Results", "Confirmation"])
        test: object = ""
        cells = {}
        for row in wb["Results"].iter_rows(min_row=2):
            test = row[0].value or test
            cells[test, row[1].value or ""] = row[2]
        for key, value, red in (
            (uniformity, 97.0, True),
            (slice_1, None, True),
            (POSITION_1, 0.5, False),
            (("confirmation", ""), "1 rejected", False),
        ):
            with self.subTest(key):
                self.assertEqual(cells[key].value, value)
                self.assertEqual(cells[key].fill.fill_type == "solid", red)
        self.assertEqual(cells[uniformity].number_format, 'General" %"')

        sheet = [
            [c.value for c in row] for row in wb["Confirmation"].iter_rows()
        ]
        self.assertEqual(
            sheet[:2],
            [
                ["coil and plane", "test", "slice", "image", "time", "name"],
                [HEAD, "slice_thickness", None, "confirmed", AT, "Sam"],
            ],
        )
        self.assertEqual(len(sheet), 9)


if __name__ == "__main__":
    unittest.main()
