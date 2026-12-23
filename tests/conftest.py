from unittest import mock

import pytest


@pytest.fixture(autouse=True)
def _no_image_viewer():
    """Stop CLI tests opening the image viewer or the confirmation page."""
    with (
        mock.patch("hazenlib.open_report_images"),
        mock.patch("hazenlib.has_display", return_value=False),
    ):
        yield
