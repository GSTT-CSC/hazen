"""Tests that the confirmation page's reference images are up to date."""

from __future__ import annotations

import json
import unittest

from PIL import Image as PILImage

from hazenlib.protocols.confirmation import REFERENCES
from tests.reference_images import VALUES, run, values


class TestReferenceImages(unittest.TestCase):
    """The images are shipped and the methods still give the same values.

    A change to the drawing alone is not noticed.
    """

    def test_every_image_is_shipped(self) -> None:
        for key, reference in REFERENCES.items():
            with (
                self.subTest(image=key),
                PILImage.open(reference.path) as image,
            ):
                self.assertGreater(min(image.size), 300)
                self.assertEqual(
                    reference.path.stem,
                    "_".join(str(k) for k in key if k is not None),
                )

    def test_values_have_not_changed(self) -> None:
        saved = json.loads(VALUES.read_text(encoding="utf-8"))
        self.assertEqual(set(saved), {test for test, _ in REFERENCES})
        for test, expected in saved.items():
            with self.subTest(test=test):
                found = values(run(test))
                hint = (
                    "The method has changed: run 'make reference-images' and"
                    " check the new images"
                )
                self.assertEqual(
                    [m[:-1] for m in found], [m[:-1] for m in expected], hint
                )
                for new, old in zip(found, expected, strict=True):
                    self.assertAlmostEqual(
                        new[-1],
                        old[-1],
                        delta=0.01 + 1e-3 * abs(old[-1]),
                        msg=f"{old[:-1]}. {hint}",
                    )


if __name__ == "__main__":
    unittest.main()
