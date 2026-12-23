"""Regenerate the reference images shown beside each scan's own images.

Run with ``make reference-images`` after changing where a task draws its
ROIs or lines, then look at the images before committing them. The values
measured are saved beside the images, so that ``test_reference_images.py``
fails when a method has changed and the images have not.
"""

from __future__ import annotations

import json
import shutil
import tempfile

from hazenlib.orchestration import init_task
from hazenlib.protocols.confirmation import REFERENCE_DIR, REFERENCES
from hazenlib.types import Result
from hazenlib.utils import get_dicom_files
from tests import TEST_DATA_DIR

SERIES = TEST_DATA_DIR / "acr" / "Siemens_Aera_1.5T_T1"
VALUES = REFERENCE_DIR / "values.json"


def run(test: str, report_dir: str | None = None) -> Result:
    """Run a test on the reference series, with images if given a folder."""
    return init_task(
        f"acr_{test}",
        get_dicom_files(str(SERIES)),
        report=report_dir is not None,
        report_dir=report_dir,
    ).run()


def values(result: Result) -> list[list]:
    """Every measurement of a result, as saved beside the images."""
    return [
        [m.name, m.type, m.subtype, m.description, round(float(m.value), 4)]
        for m in result.measurements
    ]


def main() -> None:
    """Replace the images and the values saved with them."""
    REFERENCE_DIR.mkdir(exist_ok=True)
    found = {}
    with tempfile.TemporaryDirectory() as tmp:
        for test in dict.fromkeys(test for test, _ in REFERENCES):
            result = run(test, tmp)
            found[test] = values(result)
            for (name, slice_number), reference in REFERENCES.items():
                if name == test:
                    shutil.copy(result.overlays[slice_number], reference.path)
    VALUES.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    print(f"Reference images: {REFERENCE_DIR}")


if __name__ == "__main__":
    main()
