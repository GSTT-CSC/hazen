"""Base class for Hazen tasks."""

# Typing imports
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pydicom
    from matplotlib.axes import Axes

    from hazenlib.ACRObject import ACRObject

# Python imports
from pathlib import Path

# Module imports
from matplotlib.figure import Figure
from pydicom import dcmread

# Local imports
from hazenlib.logger import logger
from hazenlib.types import Result
from hazenlib.utils import REGEX_SCRUBNAME, scrub


class HazenTask:
    """Base class for performing tasks on image sets."""

    ACR_obj: ACRObject  # set by the ACR tasks only

    def __init__(
        self,
        input_data: Sequence,
        *,
        verbose: bool = False,
        report: bool = False,
        report_dir: str | Path | None = None,
    ) -> None:
        """Initialise a HazenTask instance.

        Args:
            input_data : list of filepaths to DICOM images
            report : Whether to create measurement visualisation diagrams.
                     Defaults to False.
            report_dir : Path to output report images. Defaults to None.

        """
        self._data_paths = [Path(p) for p in sorted(input_data)]
        self.dcm_list = [dcmread(dicom) for dicom in self._data_paths]

        # Log acquisition information for each DICOM file
        for dcm in self.dcm_list:
            acq_number = dcm.get("AcquisitionNumber", "N/A")
            series_desc = dcm.get("SeriesDescription", "N/A")
            series_number = dcm.get("SeriesNumber", "N/A")
            instance_number = dcm.get("InstanceNumber", "N/A")
            logger.info(
                "Loaded DICOM - AcquisitionNumber: %s, "
                "SeriesDescription: %s, SeriesNumber: %s, "
                "InstanceNumber: %s",
                acq_number,
                series_desc,
                series_number,
                instance_number,
            )

        self.report: bool = report
        self.report_path = (
            Path().cwd() / "report_image" / type(self).__name__
            if report_dir is None
            else Path(report_dir) / type(self).__name__
        )

        self.report_path.mkdir(parents=True, exist_ok=True)
        self.report_files: list[str] = []
        self.overlays: dict[int | None, str] = {}
        self.failures: dict[int | None, str] = {}

    def init_result_dict(self, desc: str = "") -> Result:
        """Initialise measurement results holder and input description.

        Returns
            d : holds measurement results and task input description.

        """
        result = Result(
            task=type(self).__name__,
            desc=desc,
            files=[p.as_posix() for p in self._data_paths],
        )
        # Shared, so failures recorded later are on the result too
        result.failures = self.failures
        return result

    def save_overlay(
        self,
        fig: Figure,
        ax: Axes,
        img_path: str | Path,
        slice_number: int | None = None,
    ) -> None:
        """Save one panel of a saved report figure, without title or legend.

        The panel showing the phantom with its annotations is what a
        protocol montage shows for a visual check. Call this after the
        figure itself has been saved, as it removes the panel's title and
        legend.

        Args:
            fig: The report figure.
            ax: The panel to save.
            img_path: Where the figure was saved; the overlay goes next
                to it with an ``_overlay`` suffix.
            slice_number: Slice shown, for tasks with several figures.

        """
        ax.set_title("")
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        fig.canvas.draw()
        bbox = ax.get_tightbbox().transformed(fig.dpi_scale_trans.inverted())
        path = Path(img_path)
        path = path.with_name(f"{path.stem}_overlay.png")
        fig.savefig(path, bbox_inches=bbox, dpi=100)
        self.overlays[slice_number] = str(path)

    def save_failure_image(
        self,
        dcm: pydicom.Dataset,
        error: Exception,
        slice_number: int | None = None,
    ) -> None:
        """Record why a measurement failed and save the slice it failed on.

        The slice is shown as it was analysed, so that the user can see why
        the measurement failed. No image is saved if reports are off. Never
        raises, as it is called while handling the measurement's own error.

        Args:
            dcm: The image that could not be measured.
            error: The reason, shown in the title.
            slice_number: Slice shown, for tasks with several figures.

        """
        self.failures[slice_number] = str(error)
        if not self.report:
            return
        try:
            img = self.ACR_obj.standard_view(dcm)
            row_sp, col_sp = self.ACR_obj.spacing
            fig = Figure(figsize=(8, 8.5), layout="constrained")
            ax = fig.add_subplot()
            ax.imshow(img, cmap="gray", aspect=row_sp / col_sp)
            ax.set_title(f"FAILED: {error}", color="red", wrap=True)
            ax.axis("off")
            path = str(
                (
                    self.report_path / f"{self.img_desc(dcm)}_failed.png"
                ).resolve(),
            )
            fig.savefig(path, dpi=80)
            self.save_overlay(fig, ax, path, slice_number)
            self.report_files.append(path)
        except Exception:  # noqa: BLE001
            logger.exception("Could not save an image of the failed slice")

    def img_desc(
        self,
        dcm: pydicom.Dataset,
        properties: Sequence | None = None,
    ) -> str:
        """Obtain values from the DICOM header to identify input series.

        Args:
            dcm : DICOM image object
            properties : list of DICOM header field names supported by pydicom
                that shuld be used to generate sereis identifier.
                Defaults to None.

        Returns:
            str: contatenation of the specified DICOM header property values

        """
        if properties is None:
            properties = [
                "SeriesDescription",
                "SeriesNumber",
                "InstanceNumber",
            ]
        try:
            metadata = [str(dcm.get(field)) for field in properties]
        except KeyError:
            logger.warning(
                f"Could not find one or more of the following "
                f"properties: {properties}",
            )
            metadata = [
                str(dcm.get(field))
                for field in ["SeriesDescription", "SeriesNumber"]
            ]

        join_char = "_"
        img_desc = join_char.join(metadata).replace(" ", join_char)
        # Let's make sure dirty names do not contaminate the file names
        # or any other string operations.
        return (
            scrub(
                img_desc,
                REGEX_SCRUBNAME,
                join_char,
            )
            .strip(join_char)
            .replace(join_char * 2, join_char)
        )
