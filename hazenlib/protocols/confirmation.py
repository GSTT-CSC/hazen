"""Browser page where the user confirms a protocol run's images.

The page is served by hazen itself, to this computer only, and shows one
test at a time: a reference image, then the image of every coil and plane.
The user marks the ones whose ROIs or lines are in the wrong place and
confirms the rest. Nothing is written until every image is answered.
"""

from __future__ import annotations

# Type Checking
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from hazenlib.protocols.engine import (
        ImageKey,
        SessionProtocol,
        StepOutcome,
    )

# Python imports
import datetime
import json
import logging
import queue
import secrets
import threading
import time
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Local imports
from hazenlib.protocols.engine import Answer

logger = logging.getLogger(__name__)

PAGE = Path(__file__).with_name("confirmation.html")
REFERENCE_DIR = Path(__file__).with_name("reference_images")

# How long after its page is closed hazen gives up (s). Reloading closes the
# page too, but it is back well within this.
CLOSED_AFTER = 5.0
_POLL = 0.25  # s; also how quickly Ctrl+C is noticed on Windows


@dataclass(frozen=True)
class Reference:
    """What an image should look like, and what to check on it."""

    title: str
    check: str
    path: Path


def _reference(name: str, title: str, check: str) -> Reference:
    return Reference(title, check, REFERENCE_DIR / f"{name}.png")


_POSITION_CHECK = (
    "One line runs down each dark bar at the top and carries on past its end."
)

# By test and slice, in the order they are shown. Regenerate the images with
# "make reference-images".
REFERENCES: dict[tuple[str, int | None], Reference] = {
    ("slice_thickness", None): _reference(
        "slice_thickness",
        "Slice thickness",
        "Green box fits the long dark insert. The two coloured lines sit on"
        " the faint ramps inside it.",
    ),
    ("slice_position", 1): _reference(
        "slice_position_1", "Slice position (slice 1)", _POSITION_CHECK
    ),
    ("slice_position", 11): _reference(
        "slice_position_11", "Slice position (slice 11)", _POSITION_CHECK
    ),
    ("geometric_accuracy", 1): _reference(
        "geometric_accuracy_1",
        "Geometric accuracy (slice 1)",
        "Both lines cross at the phantom centre and stop at its edge.",
    ),
    ("geometric_accuracy", 5): _reference(
        "geometric_accuracy_5",
        "Geometric accuracy (slice 5)",
        "All four lines cross at the phantom centre and stop at its edge."
        " The middle may be a grid or a solid square.",
    ),
    ("snr", None): _reference(
        "snr",
        "SNR",
        "Five squares, evenly spaced around the centre, all inside the"
        " phantom.",
    ),
    ("uniformity", None): _reference(
        "uniformity",
        "Uniformity",
        "Large circle is centred and clear of the notch. The two small"
        " circles are inside it; their position varies.",
    ),
    ("ghosting", None): _reference(
        "ghosting",
        "Ghosting",
        "Large circle is inside the phantom. The ellipses are in the"
        " background, not over the phantom. There may be three if space is"
        " tight.",
    ),
}


@dataclass(frozen=True)
class PageImage:
    """One image on the page.

    Attributes:
        key: Role, test and slice, as for the user's answers.
        column: Coil and plane, e.g. ``Body SAG``.
        path: Image file, None if none was saved.
        failed: Why hazen could not measure it; None if it did, in which
            case the user has to answer.

    """

    key: ImageKey
    column: str
    path: str | None
    failed: str | None = None

    @property
    def reference(self) -> Reference:
        """What this image should look like."""
        return REFERENCES[self.key[1:]]


def page_images(
    protocol: SessionProtocol,
    outcomes: Sequence[StepOutcome],
) -> list[PageImage]:
    """Every image of a run, test by test in the order they are shown."""
    roles = {r.name: r for r in protocol.roles}
    images = []
    for o in outcomes:
        for n, check in o.images.items():
            failed = None
            if check.state == "failed":
                failed = (o.result and o.result.failures.get(n)) or o.detail
            images.append(
                PageImage(
                    (o.step.role, o.step.test, n),
                    protocol.column(roles[o.step.role]),
                    o.result.overlays.get(n) if o.result else None,
                    failed,
                ),
            )
    order = list(REFERENCES)
    return sorted(images, key=lambda i: order.index(i.key[1:]))


def skipped_tests(
    protocol: SessionProtocol,
    outcomes: Sequence[StepOutcome],
) -> list[str]:
    """Tests with nothing to show, e.g. ``Body SAG uniformity: missing``."""
    roles = {r.name: r for r in protocol.roles}
    return [
        f"{protocol.column(roles[o.step.role])}"
        f" {o.step.test.replace('_', ' ').replace('snr', 'SNR')}: {o.detail}"
        for o in outcomes
        if o.status == "skipped"
    ]


@dataclass
class _Submission:
    """Answers sent by the page, and what to tell it once dealt with."""

    answers: dict[ImageKey, Answer]
    reply: dict[str, str] = field(default_factory=dict)
    ready: threading.Event = field(default_factory=threading.Event)
    sent: threading.Event = field(default_factory=threading.Event)

    def respond(self, **reply: str) -> None:
        """Send the reply, waiting briefly until it has gone."""
        self.reply = reply
        self.ready.set()
        self.sent.wait(5)


class _Server(ThreadingHTTPServer):
    """Serves the page on a random port and path of this computer."""

    daemon_threads = True

    def __init__(
        self, images: Sequence[PageImage], skipped: Sequence[str]
    ) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.images = images
        # Only the page hazen opened knows the token, so other pages and
        # programs cannot read the images or answer for the user
        self.token = secrets.token_urlsafe(16)
        self.url = f"http://127.0.0.1:{self.server_port}/{self.token}/"
        self.submissions: queue.Queue[_Submission] = queue.Queue()
        self.open_tabs: set[str] = set()
        # When the last open tab was closed; None before and while one is open
        self.closed_at: float | None = None
        self._lock = threading.Lock()
        self.data = json.dumps(
            {
                "skipped": list(skipped),
                "images": [
                    {
                        "title": i.reference.title,
                        "check": i.reference.check,
                        "column": i.column,
                        "saved": i.path is not None,
                        "failed": i.failed,
                    }
                    for i in images
                ],
            },
        ).encode()

    def tab(self, name: str, *, is_open: bool) -> None:
        """Note that a browser tab showing the page was opened or closed."""
        with self._lock:
            if is_open:
                self.open_tabs.add(name)
                self.closed_at = None
            else:
                self.open_tabs.discard(name)
                if not self.open_tabs:
                    self.closed_at = time.monotonic()

    def closed(self) -> bool:
        """Whether the page was closed and has not come back."""
        with self._lock:
            return (
                self.closed_at is not None
                and time.monotonic() - self.closed_at > CLOSED_AFTER
            )

    def parse(self, body: dict[str, Any]) -> dict[ImageKey, Answer]:
        """Answers by image from the page's ``{index: confirmed}``.

        Raises:
            ValueError: If an image that needs an answer has none.

        """
        now = datetime.datetime.now().astimezone()
        at = now.isoformat(timespec="seconds")
        by = str(body.get("name", "")).strip()
        answers = {}
        for index, image in enumerate(self.images):
            if image.failed is not None:
                continue
            confirmed = body["answers"].get(str(index))
            if not isinstance(confirmed, bool):
                msg = f"No answer for image {index}"
                raise ValueError(msg)  # noqa: TRY004
            answers[image.key] = Answer(confirmed, at, by)
        return answers

    def handle_error(self, *_: Any) -> None:
        """Log errors such as the browser dropping a connection."""
        logger.debug("Confirmation page request failed", exc_info=True)


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.debug(format, *args)

    def reply(
        self,
        body: bytes = b"",
        content_type: str = "text/plain",
        code: int = 200,
    ) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def route(self) -> list[str]:
        """Parts of the path after the token; empty if the token is wrong."""
        _, token, *parts = [*self.path.split("/"), ""][:-1]
        return parts if token == self.server.token else []

    def do_GET(self) -> None:  # noqa: N802
        match self.route():
            case [""]:
                self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
            case ["data"]:
                self.reply(self.server.data, "application/json")
            case ["image" | "reference" as kind, index]:
                self.image(kind, index)
            case _:
                self.reply(code=404)

    def image(self, kind: str, index: str) -> None:
        try:
            image = self.server.images[int(index)]
            path = image.reference.path if kind == "reference" else image.path
            body = Path(path or "").read_bytes()
        except (ValueError, IndexError, OSError):
            self.reply(code=404)
            return
        self.reply(body, "image/png")

    def do_POST(self) -> None:  # noqa: N802
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        match self.route():
            case ["opened" | "closed" as event, tab]:
                self.server.tab(tab, is_open=event == "opened")
                self.reply()
            case ["answers"]:
                self.answers(body)
            case _:
                self.reply(code=404)

    def answers(self, body: bytes) -> None:
        """Hand the answers to the main thread and pass on its reply."""
        try:
            submission = _Submission(self.server.parse(json.loads(body)))
        except (ValueError, KeyError, AttributeError, TypeError):
            self.reply(code=400)
            return
        self.server.submissions.put(submission)
        submission.ready.wait()
        try:
            self.reply(
                json.dumps(submission.reply).encode(), "application/json"
            )
        finally:
            submission.sent.set()


def confirm_in_browser(
    images: Sequence[PageImage],
    skipped: Sequence[str],
    finish: Callable[[dict[ImageKey, Answer]], str],
) -> bool:
    """Show the images in the browser and wait for the user's answers.

    Args:
        images: What to show, from :func:`page_images`.
        skipped: Tests with nothing to show, listed on the last screen.
        finish: Called with one answer per measured image to write the
            results; returns where they are. If it raises an ``OSError``,
            e.g. as the file is open in Excel, the page shows the error
            and the user can try again without losing any answers.

    Returns:
        False if the user closed the page or pressed Ctrl+C first.

    """
    with _Server(images, skipped) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            print(  # noqa: T201
                f"Check the {len(images)} images in your browser. The results"
                " are written once you have answered them all.\n"
                f"If the page did not open, go to {server.url}\n"
                "To stop without writing results, close the page or press"
                " Ctrl+C.",
                flush=True,
            )
            webbrowser.open(server.url)
            return _wait(server, finish)
        finally:
            server.shutdown()


def _wait(
    server: _Server,
    finish: Callable[[dict[ImageKey, Answer]], str],
) -> bool:
    """Wait for answers *finish* accepts, or for the page to be closed.

    *finish* runs here, on the main thread, as it may start processes.
    """
    while True:
        try:
            submission = server.submissions.get(timeout=_POLL)
        except queue.Empty:
            if server.closed():
                return False
            continue
        except KeyboardInterrupt:
            return False
        try:
            written = finish(submission.answers)
        except OSError as err:
            logger.warning("Could not write the results: %s", err)
            submission.respond(
                error=f"Could not write the results: {err}. If the file is"
                " open in another program, close it and try again."
            )
        except BaseException:
            submission.respond(
                error="hazen stopped with an error, shown in the terminal."
            )
            raise
        else:
            submission.respond(written=written)
            return True
