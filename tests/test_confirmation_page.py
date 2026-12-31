"""Tests for the browser page where the images of a run are confirmed."""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image as PILImage

import hazenlib
from hazenlib.protocols import confirmation
from hazenlib.protocols.confirmation import (
    PageImage,
    confirm_in_browser,
    page_images,
    skipped_tests,
)
from hazenlib.types import Measurement, Result
from hazenlib.utils import wait_on_parallel_results
from tests import TEST_DATA_DIR, mock_detect_orientation

SIEMENS_T1 = TEST_DATA_DIR / "acr" / "Siemens_Sola_1.5T_T1"

THICKNESS = ("Head_4", "slice_thickness", None)
POSITION = ("Head_4", "slice_position", 11)
GHOSTING = ("Head_1", "ghosting", None)


# Not through a proxy, which might not let this computer reach itself
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(url: str, body: object = None) -> tuple[int, bytes]:
    """GET, or POST if there is a body; the status and what came back."""
    data = None if body is None else json.dumps(body).encode()
    try:
        with OPENER.open(url, data, timeout=20) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as err:
        with err:
            return err.code, b""


def distance(slice_number: int, name: str, value: float) -> Measurement:
    return Measurement(
        "GeometricAccuracy",
        value,
        subtype=f"Slice {slice_number} {name} distance",
        unit="mm",
    )


MEASUREMENTS = {
    "acr_slice_thickness": [
        Measurement("SliceWidth", 4.98, subtype="slice width", unit="mm"),
        Measurement(
            "SliceWidth",
            50.0,
            subtype="Ramps",
            unit="mm",
            visibility="intermediate",
        ),
    ],
    "acr_slice_position": [
        Measurement(
            "SlicePosition",
            value,
            subtype="length difference",
            description=f"Slice {n} series_1_{n}",
        )
        for n, value in ((1, -0.001), (11, -1.1))
    ],
    "acr_geometric_accuracy": [
        # Nothing for slice 1: its measurement failed
        distance(5, "Horizontal", 190.2),
        distance(5, "Vertical", 189.9),
        distance(5, "Diagonal SW", 190.3),
        distance(5, "Diagonal SE", 190.0),
    ],
    "acr_uniformity": [
        Measurement(
            "Uniformity", 97.0, subtype="Integral uniformity", unit="%"
        ),
    ],
    # No final measurement, so the step fails but keeps its overlay
    "acr_ghosting": [
        Measurement(
            "Ghosting",
            1000.0,
            subtype="ROI mean",
            visibility="intermediate",
        ),
    ],
    "acr_snr": [
        Measurement("SNR", 1500.0, type="normalised", subtype="smoothing"),
        Measurement("SNR", 2000.0, type="normalised", subtype="subtraction"),
    ],
}
OVERLAY_SLICES = {
    "acr_slice_position": (1, 11),
    "acr_geometric_accuracy": (1, 5),
}


def head_session(test: unittest.TestCase) -> Path:
    """Session folder with the five head roles, removed after the test."""
    mock_detect_orientation(test)
    root = Path(tempfile.mkdtemp()).resolve()
    test.addCleanup(shutil.rmtree, root)
    for n in range(1, 6):
        (root / f"Head_{n}").symlink_to(SIEMENS_T1)
    return root


def fake_init_task(task_name: str, files: list, **kwargs) -> Mock:
    """Stand-in for init_task: canned measurements and overlay paths."""
    result = Result(task=task_name, _load_metadata=False)
    for m in MEASUREMENTS[task_name]:
        result.add_measurement(m)
    for n in OVERLAY_SLICES.get(task_name, (None,)):
        overlay = Path(kwargs["report_dir"]) / f"{task_name}_{n}.png"
        overlay.parent.mkdir(parents=True, exist_ok=True)
        PILImage.new("RGB", (8, 8), "red").save(overlay)
        result.overlays[n] = str(overlay)
    task = Mock()
    task.run.return_value = result
    return task


class BrowserCase(unittest.TestCase):
    """Runs a function in place of the user's browser."""

    def browse(self, visit: Callable[[str], None]) -> None:
        """Have the browser call visit(url) in a thread of its own."""
        self.errors: list[BaseException] = []

        def run(url: str) -> None:
            try:
                visit(url)
            except BaseException as err:  # noqa: BLE001
                self.errors.append(err)
                # Let hazen stop, so the failure is reported
                request(url + "closed/x", "")

        def open_page(url: str) -> bool:
            self.thread = threading.Thread(
                target=run, args=(url,), daemon=True
            )
            self.thread.start()
            return True

        for patcher in (
            patch.object(confirmation.webbrowser, "open", open_page),
            patch.object(confirmation, "CLOSED_AFTER", 0.6),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def check_browser(self) -> None:
        """Wait for the browser and raise what went wrong, if anything."""
        self.thread.join(20)
        self.assertFalse(self.thread.is_alive())
        if self.errors:
            raise self.errors[0]


class TestConfirmInBrowser(BrowserCase):
    """The page collects one answer per measured image."""

    def setUp(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        self.image = tmp / "overlay.png"
        self.image.write_bytes(b"an overlay")
        self.images = [
            PageImage(THICKNESS, "Head TRA", str(self.image)),
            PageImage(POSITION, "Head TRA", str(self.image)),
            PageImage(GHOSTING, "Head TRA", None, failed="no <signal>"),
        ]
        self.finish = Mock(return_value="results.xlsx")

    def confirm(self, visit: Callable[[str], None]) -> bool:
        self.browse(visit)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            done = confirm_in_browser(self.images, ["SAG snr"], self.finish)
        self.printed = out.getvalue()
        self.check_browser()
        return done

    def test_answers(self) -> None:
        def visit(url: str) -> None:
            self.url = url
            body = {"answers": {"0": True, "1": False}, "name": " Sam "}
            status, reply = request(url + "answers", body)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(reply), {"written": "results.xlsx"})

        self.assertTrue(self.confirm(visit))
        self.finish.assert_called_once()
        answers = self.finish.call_args.args[0]
        # None for the image hazen could not measure
        self.assertEqual(set(answers), {THICKNESS, POSITION})
        self.assertTrue(answers[THICKNESS].confirmed)
        self.assertFalse(answers[POSITION].confirmed)
        self.assertEqual({a.by for a in answers.values()}, {"Sam"})
        # Local time with its offset from UTC
        self.assertRegex(
            answers[THICKNESS].at,
            r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d$",
        )
        # In case the browser does not open by itself
        self.assertIn(self.url, self.printed)

    def test_unanswered_image_is_refused(self) -> None:
        def visit(url: str) -> None:
            bodies: tuple[object, ...] = (
                {"answers": {"0": True}},
                {"answers": {"0": True, "1": None}},
                {"answers": {"0": True, "1": "false"}},
                {},
                [],
            )
            for body in bodies:
                self.assertEqual(request(url + "answers", body)[0], 400, body)
            request(url + "closed/x", "")

        self.assertFalse(self.confirm(visit))
        self.finish.assert_not_called()

    def test_contents(self) -> None:
        def visit(url: str) -> None:
            status, page = request(url)
            self.assertEqual(status, 200)
            self.assertIn(b"<!doctype html>", page)
            with OPENER.open(url, timeout=20) as response:
                self.assertEqual(
                    response.headers.get_content_type(), "text/html"
                )
            data = json.loads(request(url + "data")[1])
            self.assertEqual(data["skipped"], ["SAG snr"])
            self.assertEqual(
                [
                    (i["title"], i["saved"], i["failed"])
                    for i in data["images"]
                ],
                [
                    ("Slice thickness", True, None),
                    ("Slice position (slice 11)", True, None),
                    ("Ghosting", False, "no <signal>"),
                ],
            )
            self.assertEqual(request(url + "image/0"), (200, b"an overlay"))
            reference = confirmation.REFERENCE_DIR / "slice_position_11.png"
            self.assertEqual(
                request(url + "reference/1"), (200, reference.read_bytes())
            )
            for missing in ("image/2", "image/9", "image/x", "other"):
                self.assertEqual(request(url + missing)[0], 404, missing)
            request(url + "closed/x", "")

        self.confirm(visit)

    def test_only_the_page_hazen_opened_is_answered(self) -> None:
        def visit(url: str) -> None:
            self.assertTrue(url.startswith("http://127.0.0.1:"))
            root = url[: url.rstrip("/").rindex("/") + 1]
            body = {"answers": {"0": True, "1": True}}
            for other in (root, root + "guess/"):
                self.assertEqual(request(other)[0], 404)
                self.assertEqual(request(other + "data")[0], 404)
                self.assertEqual(request(other + "image/0")[0], 404)
                self.assertEqual(request(other + "answers", body)[0], 404)
            request(url + "closed/x", "")

        self.assertFalse(self.confirm(visit))
        self.finish.assert_not_called()

    def test_stops_only_once_every_tab_stays_closed(self) -> None:
        after = confirmation.CLOSED_AFTER
        with (
            confirmation._Server([], []) as server,
            patch.object(confirmation.time, "monotonic") as now,
        ):
            self.assertEqual(server.server_address[0], "127.0.0.1")
            now.return_value = 0
            self.assertFalse(server.closed())  # not opened yet
            # A reload: closed, then open again as a new visit
            server.tab("a", is_open=True)
            server.tab("a", is_open=False)
            now.return_value = after - 1
            self.assertFalse(server.closed())
            server.tab("b", is_open=True)
            now.return_value = 3 * after
            self.assertFalse(server.closed())
            # Closing one of two tabs
            server.tab("c", is_open=True)
            server.tab("b", is_open=False)
            now.return_value = 5 * after
            self.assertFalse(server.closed())
            server.tab("c", is_open=False)
            now.return_value = 6 * after + 1
            self.assertTrue(server.closed())

    def test_can_try_again_if_the_file_cannot_be_written(self) -> None:
        self.finish.side_effect = [PermissionError("in use"), "results.xlsx"]

        def visit(url: str) -> None:
            body = {"answers": {"0": True, "1": True}}
            _, first = request(url + "answers", body)
            self.assertIn("in use", json.loads(first)["error"])
            _, second = request(url + "answers", body)
            self.assertEqual(json.loads(second), {"written": "results.xlsx"})

        self.assertTrue(self.confirm(visit))
        self.assertEqual(self.finish.call_count, 2)

    def test_other_errors_are_raised(self) -> None:
        self.finish.side_effect = RuntimeError("bug")

        def visit(url: str) -> None:
            body = {"answers": {"0": True, "1": True}}
            self.assertIn(
                "error", json.loads(request(url + "answers", body)[1])
            )

        with self.assertRaisesRegex(RuntimeError, "bug"):
            self.confirm(visit)
        self.check_browser()

    def test_ctrl_c(self) -> None:
        with patch.object(
            confirmation.queue.Queue, "get", side_effect=KeyboardInterrupt
        ):
            self.assertFalse(self.confirm(lambda _url: None))
        self.finish.assert_not_called()


@patch("hazenlib.protocols.engine.init_task", side_effect=fake_init_task)
class TestPageImages(unittest.TestCase):
    """What a protocol run puts on the page."""

    def test_images_and_skipped(self, _init: Mock) -> None:
        root = head_session(self)
        protocol = hazenlib.ACRGSTTProtocol(root, report_dir=root / "out")
        outcomes = protocol.run(debug=True)
        for o in outcomes:
            if o.step.test == "geometric_accuracy" and o.result:
                o.result.failures[1] = "no edge"
        images = page_images(protocol, outcomes)

        self.assertEqual(
            [(i.reference.title, i.failed) for i in images],
            [
                ("Slice thickness", None),
                ("Slice position (slice 1)", None),
                ("Slice position (slice 11)", None),
                ("Geometric accuracy (slice 1)", "no edge"),
                ("Geometric accuracy (slice 5)", None),
                ("SNR", None),
                ("Uniformity", None),
                # The step's own detail if the task gave no reason
                ("Ghosting", "no final measurements (see the log)"),
            ],
        )
        self.assertEqual({i.column for i in images}, {"Head TRA"})
        self.assertEqual(
            images[2].path,
            str(root / "out" / "Head_4" / "acr_slice_position_11.png"),
        )
        skipped = skipped_tests(protocol, outcomes)
        # Five tests on each body plane; there is no body ghosting
        self.assertEqual(len(skipped), 15)
        self.assertIn("Body SAG uniformity: missing Body_Sag_3", skipped)
        self.assertIn("Body SAG slice thickness: missing Body_Sag_4", skipped)
        self.assertTrue(any(s.startswith("Body SAG SNR: ") for s in skipped))


@patch("hazenlib.protocols.engine.init_task", side_effect=fake_init_task)
@patch(
    "hazenlib.protocols.engine.wait_on_parallel_results",
    # Mocked tasks do not survive into worker processes, so run in-process
    side_effect=lambda f, args, **_: wait_on_parallel_results(
        f, args, debug=True
    ),
)
class TestCli(BrowserCase):
    """``hazen acr_gstt`` waits for the page before writing results."""

    def run_cli(self, *flags: str, display: bool = True) -> str:
        self.root = head_session(self)
        self.results = self.root / "hazen_results.csv"
        argv = ["hazen", "acr_gstt", str(self.root), "--format", "csv"]
        with (
            patch.object(sys, "argv", [*argv, *flags]),
            patch("hazenlib.has_display", return_value=display),
            contextlib.redirect_stdout(io.StringIO()) as out,
            # The mocked ghosting step fails, so hazen exits with 1
            self.assertRaises(SystemExit) as stop,
        ):
            hazenlib.main()
        self.assertEqual(stop.exception.code, 1)
        return out.getvalue()

    def test_written_after_answers(self, *_mocks: Mock) -> None:
        def visit(url: str) -> None:
            self.assertFalse(self.results.exists())
            images = json.loads(request(url + "data")[1])["images"]
            answers = {
                str(n): i["title"] != "Uniformity"
                for n, i in enumerate(images)
                if i["failed"] is None
            }
            _, reply = request(url + "answers", {"answers": answers})
            self.assertEqual(json.loads(reply), {"written": str(self.results)})

        self.browse(visit)
        out = self.run_cli()
        self.check_browser()
        text = self.results.read_text()
        self.assertIn("97.0 % (failed)", text)
        self.assertIn("1 rejected", text)
        self.assertRegex(out, r"FAILED +Head_3 +uniformity: rejected")
        self.assertIn(f"Results: {self.results}", out)

    def test_closed_page_writes_nothing(self, *_mocks: Mock) -> None:
        def visit(url: str) -> None:
            if self.earlier:
                self.results.write_text("earlier")
            request(url + "closed/x", "")

        for self.earlier in (False, True):
            with self.subTest(earlier=self.earlier):
                self.browse(visit)
                out = self.run_cli()
                self.check_browser()
                self.assertIn("no results written", out)
                self.assertNotIn("Results:", out)
                self.assertEqual("from an earlier run" in out, self.earlier)
                self.assertEqual(self.results.exists(), self.earlier)
                if self.earlier:
                    self.assertEqual(self.results.read_text(), "earlier")

    def test_when_it_asks(self, *_mocks: Mock) -> None:
        # flags, display: (asked, reason in the warning)
        for (flags, display), (asked, reason) in {
            ((), True): (True, None),
            (("--confirm",), True): (True, None),
            ((), False): (False, None),
            (("--no-confirm",), True): (False, None),
            (("--no-report",), True): (False, None),
            (("--confirm",), False): (False, "without a display"),
            (("--no-report", "--confirm"), True): (
                False,
                "with --no-report",
            ),
        }.items():
            with (
                self.subTest(flags=flags, display=display),
                patch(
                    "hazenlib.confirm_in_browser", return_value=False
                ) as page,
                patch.object(hazenlib.logger, "warning") as warn,
            ):
                self.run_cli(*flags, display=display)
                self.assertEqual(page.called, asked)
                self.assertEqual(self.results.exists(), not asked)
                if not asked:
                    self.assertIn("not confirmed", self.results.read_text())
                self.assertEqual(
                    [
                        c.args[1]
                        for c in warn.call_args_list
                        if c.args[0].startswith("--confirm has no effect")
                    ],
                    [reason] if reason else [],
                )

    def test_nothing_to_confirm(self, *_mocks: Mock) -> None:
        with (
            patch("hazenlib.page_images", return_value=[]),
            patch("hazenlib.confirm_in_browser") as page,
        ):
            self.run_cli()
        page.assert_not_called()
        self.assertTrue(self.results.exists())

    def test_results_to_stdout(self, *_mocks: Mock) -> None:
        def visit(url: str) -> None:
            images = json.loads(request(url + "data")[1])["images"]
            answers = {str(n): True for n in range(len(images))}
            _, reply = request(url + "answers", {"answers": answers})
            self.assertEqual(json.loads(reply), {"written": "In the terminal"})

        self.browse(visit)
        out = self.run_cli("--result", "-")
        self.check_browser()
        self.assertIn("test,measurement,Head TRA", out)


if __name__ == "__main__":
    unittest.main()
