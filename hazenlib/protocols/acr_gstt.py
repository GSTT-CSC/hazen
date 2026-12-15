"""GSTT ACR Large Phantom QA protocol.

Runs every hazen measurement required by the GSTT ACR work instruction
on one session folder: a scanner's DICOM export of the exam, whose series
are matched on their SeriesDescription (or ProtocolName), or a folder with
one subfolder per acquisition named after its role. See :func:`match_role`
for the names accepted.

======================  ==================================================
Role                    Acquisition
======================  ==================================================
``Head_1``, ``Head_2``  No filters on: repeat pair for subtraction SNR
``Head_3``              Intensity correction / normalisation (uniformity)
``Head_4``              Distortion correction (slice and geometry tests)
``Head_5``              Philips CLASSIC reconstruction (for ghosting test)
``Body_<Plane>_1``-4    As for Head 1-4, ``<Plane>`` is Tra, Sag or Cor
======================  ==================================================

Vendor rules (from the DICOM ``Manufacturer`` unless overridden):

- Philips measures ghosting on ``Head_5``, other vendors on ``Head_1``.
- GE has no distortion correction instructions, so slice thickness, slice position
  and geometric accuracy use series 1. Body uniformity also uses series 1.

SNR is measured by subtraction (series 1 - series 2) once the
slice thickness of the matching distortion-corrected series is known,
and that measured slice width is used to normalise the SNR.

Series rotated by a multiple of 90 degrees or mirrored, as sagittal and
coronal series often are, need no rotating first: the orientation of each
role is detected once from slice 1 and every task on it is corrected.
"""

from __future__ import annotations

# Python imports
import logging
import re
from pathlib import Path

# Module imports
import pydicom

# Local imports
from hazenlib.protocols.acr_remote import (
    _check_one_scanner,
    _newness,
    _read_series,
)
from hazenlib.protocols.engine import (
    PLANE_ALIASES,
    PLANE_PATTERN,
    REPORT_DIR_NAME,
    ListedSeries,
    Role,
    RoleSeries,
    Session,
    SessionProtocol,
    Step,
)
from hazenlib.utils import get_dicom_files, get_manufacturer

logger = logging.getLogger(__name__)

HEAD = "head"
BODY = "body"
PLANES = ("tra", "sag", "cor")


#########
# Roles #
#########


def _role_name(coil: str, plane: str, number: int) -> str:
    """Canonical folder name for a GSTT role."""
    if coil == HEAD:
        return f"Head_{number}"
    return f"Body_{plane.capitalize()}_{number}"


ROLES: tuple[Role, ...] = (
    *(Role(_role_name(HEAD, "tra", n), HEAD, "tra") for n in range(1, 6)),
    *(
        Role(_role_name(BODY, plane, n), BODY, plane)
        for plane in PLANES
        for n in range(1, 5)
    ),
)
ROLES_BY_NAME = {r.name: r for r in ROLES}

_SEP = r"[\W_]*"
# Optional WIP/ACR/QA prefixes (Philips adds "WIP " to scans of unapproved
# ExamCards), the coil, then the plane before or after the number, then an
# optional suffix after a separator, e.g. Body_Sag_4, BODY4_sag_rotMAT,
# HEAD2_rep, WIP Head_01
_ROLE_PATTERN = re.compile(
    r"(?:(?:wip|acr|qa)[\W_]+)*"
    rf"(?P<coil>head|body){_SEP}"
    rf"(?:(?P<plane_before>{PLANE_PATTERN}){_SEP})?"
    rf"0?(?P<number>\d)"
    rf"(?:{_SEP}(?P<plane_after>{PLANE_PATTERN}))?"
    r"(?:[\W_]+.*)?",
    re.IGNORECASE,
)


def match_role(name: str) -> str | None:
    """Return the role a folder name or series description refers to.

    Case and separators are ignored, the plane may come before or after
    the number (``ax``/``axial``/``trans`` for ``tra``), the number may
    be zero-padded, ``WIP``/``ACR``/``QA`` prefixes and anything after a
    trailing separator are ignored. Returns None if there is no match.
    """
    found = _ROLE_PATTERN.fullmatch(name)
    if found is None:
        return None
    before, after = found["plane_before"], found["plane_after"]
    if before and after:
        return None
    coil = found["coil"].lower()
    plane = PLANE_ALIASES[(before or after or "tra").lower()]
    if coil == BODY and not (before or after):
        return None
    if coil == HEAD and plane != "tra":
        return None
    name = _role_name(coil, plane, int(found["number"]))
    return name if name in ROLES_BY_NAME else None


def _read_role_series(
    role: Role,
    path: Path,
    files: tuple[str, ...],
) -> RoleSeries:
    dcm = pydicom.dcmread(files[0], stop_before_pixels=True)
    try:
        vendor = get_manufacturer(dcm)
    except Exception:  # noqa: BLE001 - unknown or missing manufacturer
        vendor = None
    return RoleSeries(
        role=role,
        path=path,
        files=files,
        series_description=str(dcm.get("SeriesDescription", "")),
        series_number=str(dcm.get("SeriesNumber", "")),
        manufacturer=str(dcm.get("Manufacturer", "")),
        vendor=vendor,
    )


############
# Protocol #
############


class ACRGSTTProtocol(SessionProtocol):
    """GSTT ACR Large Phantom QA protocol over a single session folder."""

    name = "ACR Large Phantom (GSTT)"
    roles = ROLES
    supported_vendors = ("siemens", "philips", "ge")

    @classmethod
    def discover(cls, path: str | Path) -> Session:
        """Identify the role of each acquisition in a session folder.

        Subfolders named by role are used if there are any. Otherwise
        every series under *path* is matched on its SeriesDescription,
        or its ProtocolName, and of two series for one role the newer is
        used, as in ``acr_remote``.

        Raises:
            NotADirectoryError: If *path* is not a folder.
            ValueError: If two subfolders map to the same role, or the
                series come from more than one scanner.

        """
        path = Path(path).resolve()
        if not path.is_dir():
            msg = f"Session folder not found: {path}"
            raise NotADirectoryError(msg)

        subfolders = sorted(
            p
            for p in path.iterdir()
            if p.is_dir() and p.name != REPORT_DIR_NAME
        )
        if any(match_role(p.name) for p in subfolders):
            found, ignored = cls._discover_folders(subfolders)
        else:
            found, ignored = cls._discover_series(path)

        if ignored:
            logger.warning(
                "Ignoring folders or series that do not match a role: %s",
                ", ".join(
                    f"series {ls.series_number} {ls.series_description!r}"
                    if ls.series_number
                    else ls.path.name
                    for ls in ignored
                ),
            )
        missing = [r.name for r in cls.roles if r.name not in found]
        if missing:
            logger.warning("No series found for %s", ", ".join(missing))
        ordered = {r.name: found[r.name] for r in cls.roles if r.name in found}
        return Session(path, ordered, tuple(ignored))

    @staticmethod
    def _discover_folders(
        subfolders: list[Path],
    ) -> tuple[dict[str, RoleSeries], list[ListedSeries]]:
        """Match subfolders named by role."""
        folders: dict[str, RoleSeries] = {}
        ignored: list[ListedSeries] = []
        for sub in subfolders:
            role = match_role(sub.name)
            if role is None:
                ignored.append(ListedSeries("ignored", sub))
                continue
            if role in folders:
                msg = (
                    f"Folders {folders[role].path.name!r} and {sub.name!r}"
                    f" both match role {role}. Rename or move the one"
                    " that should not be used."
                )
                raise ValueError(msg)
            files = tuple(sorted(get_dicom_files(str(sub))))
            if not files:
                logger.warning("No DICOM images in %s - ignoring", sub)
                ignored.append(ListedSeries("ignored", sub))
                continue
            folders[role] = _read_role_series(
                ROLES_BY_NAME[role],
                sub,
                files,
            )
        return folders, ignored

    @staticmethod
    def _discover_series(
        path: Path,
    ) -> tuple[dict[str, RoleSeries], list[ListedSeries]]:
        """Match the series of an export on their headers, newest last."""
        series = sorted(_read_series(path), key=lambda s: _newness(s[0]))
        _check_one_scanner([dcm for dcm, _ in series])
        found: dict[str, RoleSeries] = {}
        ignored: list[ListedSeries] = []
        for dcm, files in series:
            description = str(dcm.get("SeriesDescription", ""))
            number = str(dcm.get("SeriesNumber", ""))
            folder = Path(files[0]).parent
            role = match_role(description) or match_role(
                str(dcm.get("ProtocolName", "")),
            )
            if role is None:
                ignored.append(
                    ListedSeries("ignored", folder, description, number),
                )
                continue
            if role in found:
                older = found[role]
                logger.warning(
                    "Using series %s %r for %s, the newer of two"
                    " candidates; ignoring series %s %r",
                    number,
                    description,
                    role,
                    older.series_number,
                    older.series_description,
                )
                ignored.append(
                    ListedSeries(
                        "ignored",
                        older.path,
                        older.series_description,
                        older.series_number,
                    ),
                )
            logger.info("Series %s %r is %s", number, description, role)
            found[role] = _read_role_series(
                ROLES_BY_NAME[role],
                folder,
                tuple(files),
            )
        return found, ignored

    @classmethod
    def build_steps(cls, vendor: str) -> tuple[Step, ...]:
        """Return the steps the GSTT work instruction requires for a vendor."""
        steps: list[Step] = []
        for coil, plane in (
            (HEAD, "tra"),
            (BODY, "tra"),
            (BODY, "sag"),
            (BODY, "cor"),
        ):

            def role(n: int, coil: str = coil, plane: str = plane) -> str:
                return _role_name(coil, plane, n)

            geometry = role(1 if vendor == "ge" else 4)
            # For GE, the uniformity test is run on a different role
            uniformity = role(1 if vendor == "ge" and coil == BODY else 3)
            steps += [
                Step("slice_thickness", "acr_slice_thickness", geometry),
                Step("slice_position", "acr_slice_position", geometry),
                Step("geometric_accuracy", "acr_geometric_accuracy", geometry),
                Step("uniformity", "acr_uniformity", uniformity),
            ]
            if coil == HEAD:
                # Philips uses the CLASSIC filter for ghosting
                ghosting = role(5 if vendor == "philips" else 1)
                steps.append(Step("ghosting", "acr_ghosting", ghosting))
            steps.append(
                Step(
                    "snr",
                    "acr_snr",
                    role(1),
                    subtract=role(2),
                    slice_width_from=geometry,
                ),
            )
        return tuple(steps)
