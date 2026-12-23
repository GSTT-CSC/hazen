<!-- PROJECT HEADING -->
<br />
<p align="center">
<img src="https://upload.wikimedia.org/wikipedia/commons/a/a3/Ibn_Al-Haytham_portrait.jpg" alt="Ibn Al-Haytham" width="512">
</p>   
<h1 align="center">hazen</h1>
<p align="center">
Quality assurance framework for Magnetic Resonance Imaging
<br />
<a href="https://hazen.readthedocs.io/en/latest/"><strong>Explore the docs »</strong></a>
<br />
<br />
<a href="https://github.com/GSTT-CSC/hazen">View repo</a>
·
<a href="https://github.com/GSTT-CSC/hazen/issues">Report Bug</a>
·
<a href="https://github.com/GSTT-CSC/hazen/issues">Request Feature</a>
</p>
<p align="center">
<img src="https://github.com/GSTT-CSC/hazen/actions/workflows/tests_release.yml/badge.svg?branch=main">
<img src="https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/laurencejackson/ba102d5f3e592fcd50451c2eff8a803d/raw/hazen_pytest-coverage-comment.json">
</p>
<p align="center">Please <b>STAR</b> this repo to receive updates about new versions of hazen!</p>

---

## Overview

hazen is a command line tool (Python package) for performing automated analysis of magnetic resonance imaging (MRI) quality assurance 
(QA) data. hazen consists of multiple [Tasks](hazenlib/tasks) which perform quantitative processing and analysis of 
MRI phantom data. Currently, hazen supports the [ACR Large MRI Phantom](https://www.acraccreditation.org/-/media/acraccreditation/documents/mri/largephantomguidance.pdf)
and the MagNET Test Objects collection of phantoms.

The hazen Tasks provide the following measurements within these phantoms:
- Signal-to-noise ratio (SNR)
- Spatial resolution
- Slice position
- Slice width
- Geometric accuracy
- Uniformity
- Ghosting
- MR relaxometry
- Low contrast object detectability

Each Task outputs numerical results to the user's terminal. Below is an output from the `hazen snr` Task performed on 
some example MRI data:

```shell
$ hazen snr tests/data/snr/Siemens/
{
  "task": "SNR",
  "desc": "",
  "files": [
    "seFoV250_2meas_slice5mm_tra_repeat_PSN_noDC_2_1",
    "seFoV250_2meas_slice5mm_tra_repeat_PSN_noDC_3_1"
  ],
  "measurements": [
    {
      "name": "SNR",
      "value": 220.73,
      "type": "measured",
      "subtype": "subtraction",
      "description": "",
      "unit": ""
    },
    ...
    {
      "name": "SNR",
      "value": 1909.2,
      "type": "normalised",
      "subtype": "smoothing",
      "description": "seFoV250_2meas_slice5mm_tra_repeat_PSN_noDC_3_1",
      "unit": ""
    }
  ],
}
```

The optional `--report` flag allows the user to generate diagrams that visualise the image processing performed by each hazen Task:

| `hazen snr tests/data/snr/Siemens --report` | `hazen acr_ghosting tests/data/acr/Siemens --report` |
|---------------------------------------------|------------------------------------------------------|
| <img src="/docs/assets/snr.png?raw=true">   | <img src="/docs/assets/acr_ghosting.png?raw=true">   |

---

## Installation and usage

hazen is installed with Python and run from the command line (CLI).

### Python install and run (CLI)

hazen 2.0 needs Python 3.11, 3.12 or 3.13. We recommend using [uv](https://docs.astral.sh/uv/) for installation, and
adding `--python 3.13` to every install command as shown below. uv then downloads Python 3.13 for hazen if you don't
have it, without changing any Python already on your computer.

> [!WARNING]
> **Always include `--python 3.13`.** Without it, uv uses whichever Python it finds first. If that is 3.10 or older,
> uv quietly installs an old hazen (1.3.4) instead of the latest release that crashes. It gives no error or warning. Check with `hazen --version`, and see
> [Troubleshooting installation](#troubleshooting-installation) if it does not show the latest release.

#### Installing with uv (recommended)

First, install uv if you haven't already:

```bash
# On macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```
```bash
# On Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```


#### Installing hazen

For most users, install hazen once:

```bash
uv tool install --python 3.13 hazen
hazen --version
```

`hazen --version` should print the latest release shown on [PyPI](https://pypi.org/project/hazen/). You can then run
`hazen ...` from any terminal. To update to a new release later, run:

```bash
uv tool install --reinstall --python 3.13 hazen
```

Alternatively, `uvx` runs the latest release without installing it. Replace `hazen ...` with
`uvx --python 3.13 hazen ...` in every command:

```bash
uvx --python 3.13 hazen --help
uvx --python 3.13 hazen --version
uvx --python 3.13 hazen snr tests/data/snr/Philips
```

uvx checks for a new release and downloads it. If hazen was released only a few minutes ago, add `--reinstall` to make
sure you get it:

```bash
uvx --reinstall --python 3.13 hazen --version
```

##### Troubleshooting installation

If `hazen --version` shows an older version than the latest release, or hazen fails to start with an `ImportError`,
reinstall it with Python 3.13:

```bash
uv tool install --reinstall --python 3.13 hazen
hazen --version
```

You need `--reinstall` here: without it, uv reports that hazen "is already installed" and keeps the old version.
`uv tool upgrade hazen` doesn't help either, because it keeps the old Python and reports "Nothing to upgrade".

If `hazen --version` still shows the old version after reinstalling, an older copy of hazen is probably being run
instead (for example, one installed with `pip` or through Anaconda). Run `uv tool update-shell`, close and reopen the
terminal, and check again. If it still shows the old version, ask whoever supports hazen at your site.

##### Using the latest development version

The `main` branch on GitHub sometimes contains new features and fixes that have not yet been released.
Check the unreleased changes below to decide whether you need them.

###### Unreleased changes (since 2.0.0)

- **ACR uniformity: smaller large ROI.** The large ROI is now 195 cm² instead of 200 cm² (the lower end of the
  ACR's 195–205 cm² range), so it no longer overlaps the notch at the top of the phantom. Percent integral uniformity
  is slightly higher than with 2.0.0, by about 0.1–1 percentage points on the bundled test data, so results are not
  directly comparable between the two versions. Pixels within 2 mm of dark areas that reach in from the edge of
  the ROI (the notch) are also left out; dark areas wholly inside it, such as a region of signal loss, are measured.
- **Report images are now generated by default.** `--report` is now on unless you pass `--no-report`. Every run writes
  visualisations to `report_image/` in the current directory (or the `--output` directory), and runs take longer
  (about 30% longer for `acr_all` on the bundled data). Add `--no-report` to get the previous behaviour.
- **ACR tasks: rotated/flipped series and more robust measurements.** Series exported rotated by a multiple of 90°
  or mirrored are now detected from slice 1 and analysed (and reported) in the standard view, so sagittal
  datasets no longer need pre-rotating. Geometric accuracy, slice position and slice thickness now locate
  edges with sub-pixel precision in mm (handling non-square pixels and phantom tilt); uniformity, ghosting
  and SNR place their ROIs from an edge-based phantom centre, and uniformity excludes the notch edge.
  Results are not directly comparable with 2.0.0.
- **ACR SNR: values move.** SNR now uses 20 mm square ROIs with the outer four 40 mm from the centre (they were
  20 × 20 pixels, so their size and position depended on the field of view and matrix), for both the smoothing and
  the subtraction method, and the smoothing method now works in floating point instead of integers. On a Siemens
  Aera 1.5T session single-image SNR rose by 1.4% (transverse), 7.9% (sagittal) and 2.6% (coronal), mostly because
  the outer ROIs moved. Reset SNR trend baselines when upgrading from 2.0.0.
- **`snr` and `snr_map`: a stored offset no longer counts as signal.** Some images are saved with a constant added to
  every pixel, recorded in the DICOM header (`RescaleIntercept`). This made SNR read too high; it is now removed. On
  the bundled Philips pair, normalised SNR falls from 5540 to 1444 (subtraction). Images without an offset give the
  same SNR as before. If yours have one, start a new trend baseline.
- **`snr` and `acr_snr`: warning for interpolated images.** Normalised SNR uses the saved pixel and matrix size, so it
  is wrong if the scanner interpolated the image (e.g. acquired at 256 x 256 and saved at 512 x 512, about 4 times too
  high). hazen now logs a warning when the two sizes differ. The value itself is unchanged.
- **`slice_width`: more accurate fit.** The fit to the wedge profile could widen its ramps but never narrow them, so it
  could stop early. Some slice widths change: one of the two bundled images goes from 4.97 to 5.22 mm, the other stays
  at 5.43 mm. Expect a possible step in slice width trends.
- **ACR: missing slices.** If images are missing from a series, the remaining slices keep their positions
  (so e.g. uniformity still uses slice 7) and a warning names the missing slices. A task that needs a
  missing slice stops with an error naming it (low contrast object detectability used to crash).
- **New `acr_gstt` command for the GSTT ACR QA protocol.** `hazen acr_gstt /path/to/session` runs every measurement in
  GSTT's ACR QA work instruction (slice thickness, slice position, geometric accuracy, uniformity and subtraction SNR
  for the head coil (transverse) and the body coil in all three planes, plus ghosting on the head coil) on one session
  folder, and writes the results to `hazen_results.xlsx` in the session folder: one row per report-ready measurement,
  one column per coil and plane, red cells for skipped or failed tests, and the report images (also saved in
  `hazen_report/` in the session folder) on one sheet per test. `--result` writes CSV, TSV or JSON instead. Each
  acquisition goes in a subfolder named by its role (`Head_1` to `Head_5`, `Body_Tra_1` to `Body_Cor_4`). The Siemens,
  Philips or GE rules are chosen from the DICOM headers, and SNR is normalised with the measured slice thickness.
  `acr_all` is unchanged. Adds `openpyxl` as a dependency. See the [getting started
  guide](https://hazen.readthedocs.io/en/latest/gettingstarted.html) for folder names and outputs.
- **`acr_gstt` runs on a scanner's DICOM export.** Export the whole exam to one folder with the scanner's standard
  DICOM export (classic or enhanced, with or without a `DICOMDIR`) and run `hazen acr_gstt` on it: series are matched
  on their SeriesDescription (or ProtocolName), so scan names must contain the role names (`Head_1` ... `Body_Cor_4`).
  Surveys, coil tests and other series are listed and ignored, and if two series match one role the newer is used.
  Role-named subfolders still work and take priority. Names may now have a `WIP`, `ACR` or `QA` prefix, a
  zero-padded number (`Head_01`) or `trans` for the plane. `acr_remote` now also skips Philips private objects,
  which have no pixel data.
- **New `acr_remote` command for remotely acquired ACR QA.** `hazen acr_remote /path/to/export` runs the ACR part of
  the NHSBSP breast-screening MRI QA on a site's export as it arrives: series are matched on their DICOM headers
  (`ACR_TRA`, `ACR Axial`, `acr-coronal`, ...), not folder names. SNR, uniformity, ghosting, slice thickness, slice
  position and geometric accuracy are measured on the distortion-corrected series of each plane (single-image SNR),
  with uncorrected, visual-check (RF noise, field map, NONSUP/FATSUP) and unknown series listed in the summary.
  Results are written to `hazen_results.xlsx` as for `acr_gstt`, with one column per plane. If an export's
  `DICOMDIR` lists images that are not in the folder, `acr_remote` warns and names the series, so an incomplete
  export is not mistaken for a missing plane. Siemens enhanced (multi-frame) exports are supported, and
  presentation states, reports and duplicated series in an export are skipped. See the
  [getting started guide](https://hazen.readthedocs.io/en/latest/gettingstarted.html) for the matching rules.
- **`acr_gstt` and `acr_remote`: orientation, failures and values.** Each series' orientation is detected once and
  every test on it is corrected, so rotated or mirrored sagittal and coronal series need no rotating first. A test
  that runs but gives no result (the reason is in the log) is shown as failed, not left blank, and `hazen` exits
  with a non-zero status if any test failed. Because of the ACR method changes above, results differ from reports
  made with hazen 2.0.0 (SNR most of all), so start new trend baselines at the upgrade.
- **Report images open automatically after single tasks.** When a single task (e.g. `hazen acr_uniformity`) finishes,
  its report images open in your default image viewer so you can check them visually. Add `--no-show` to stop this.
  `acr_all` does not open images unless you pass `--show`, and `hazen batch` never opens them. Nothing is opened when
  the `CI` environment variable is set or on Linux without a display.
- **`acr_gstt` and `acr_remote`: one montage for a visual check.** Each run writes `hazen_report/montage.png`, opened
  when it finishes only if you turn off the confirmation page below with `--no-confirm`. The montage has one row
  per coil and plane and one tile per report image, showing only the phantom with its ROIs and lines, captioned with
  the result (e.g. `HEAD_TRA: Slice Thickness = 4.98mm`). Skipped tests are grey tiles. The ACR tasks also
  save each tile next to its report image as `*_overlay.png`.
- **ACR tasks: slices off position, and images of failed tests.** An upside-down, rotated or mirrored series whose
  slices were acquired several mm off position is now put in the standard view using the small ring insert, so slice
  position reports how far off it is instead of failing. A warning says when this happens. Subtraction SNR changes if
  only one of its two series was affected, as they used to be subtracted in different orientations. When an ACR
  measurement fails, the slice it failed on is now saved as `*_failed.png` with the reason, and is shown in the
  `acr_gstt` and `acr_remote` montage and workbook.
- **`acr_gstt` and `acr_remote`: check the images before the results are written.** hazen now opens a page in your
  browser showing each test's ROIs and lines beside a reference image. Click any that are in the wrong place and press
  Enter to confirm the rest. Nothing is written until every image is answered, and closing the page or pressing Ctrl+C
  writes no results. A value whose image you reject is kept but marked failed, and if you reject slice thickness,
  `acr_gstt` recalculates SNR with the nominal slice thickness. The page runs only on your own computer. Use
  `--no-confirm` in scripts: the results are then marked `not confirmed`, as they are with `--no-report`, `--no-show`,
  the `CI` environment variable or no display.
- **`acr_gstt` and `acr_remote`: failed slices and confirmation.** Slice position and geometric accuracy use two slices
  each. If hazen can't measure one of them, the test now counts as failed: that slice's cells are red, `hazen` exits
  with a non-zero status, and the other slice keeps its values. CSV, TSV and JSON results say `failed` instead of
  leaving the cell empty. A `confirmation` row and a *Confirmation* sheet in the workbook record whether the ROI and
  line placement was checked.
- **Python 3.14 support and simpler install.** hazen now supports Python 3.11 to 3.14 (2.0.0 stops at 3.13). Don't use
  Python 3.15 yet: some packages hazen needs, such as numpy, have no ready-built version for it. hazen no longer
  depends on `imutils` or `opencv-python`: it uses only `opencv-python-headless`, so installing needs no build step and
  no longer installs two copies of OpenCV over each other. It also stops using scikit-image functions that scikit-image
  0.27 and 0.28 remove, which would otherwise break `snr_map`, `relaxometry` and
  `acr_low_contrast_object_detectability` on new installs. Results are unchanged.
- **Docker image discontinued.** hazen is no longer published to Docker Hub, and the `hazen-app` script has been
  removed. Install hazen with uv instead (see above).

###### Installing the development version

To use it, point uv at the GitHub repository instead of the released package:

```bash
uvx --from git+https://github.com/GSTT-CSC/hazen@main hazen --help
uvx --from git+https://github.com/GSTT-CSC/hazen@main hazen snr tests/data/snr/Philips
```

uv caches the downloaded code, so add `--reinstall` to pick up changes merged since you last ran it:

```bash
uvx --reinstall --from git+https://github.com/GSTT-CSC/hazen@main hazen --help
```

Running `uvx --from git+...` does not change what a plain `uvx hazen` uses: without `--from`, uvx goes back to the
released version. To use the development version with the normal `hazen ...` (or `uvx hazen ...`) commands, install it
as a tool instead (run the same command again with `--reinstall` to update):

```bash
uv tool install --python 3.13 git+https://github.com/GSTT-CSC/hazen@main
```

If you are not using uv, pip works too: `pip install git+https://github.com/GSTT-CSC/hazen@main`.

The development version is not a formal release and may be less stable. `hazen --version` reports the most
recent release number, not the commit, so if you need reproducible results, pin a specific commit instead of `main`:

```bash
uvx --from git+https://github.com/GSTT-CSC/hazen@<commit-hash> hazen --help
```

To go back to the released version, use `uvx --python 3.13 hazen ...` as normal, or
`uv tool install --reinstall --python 3.13 hazen`.

##### Hazen Wales

Uses of hazen-wales will need to use `--from hazen-wales` in the command. E.g.

```bash
uvx --python 3.13 --from hazen-wales hazen --version
```

or alternatively install the hazen-wales tool:

```bash
uv tool install --python 3.13 hazen-wales
```

As with hazen, leaving out `--python 3.13` on Python 3.10 or older silently installs hazen-wales 1.3.4.

As an aside, hazen-wales makes use of pre-releases which require the `--pre` flag to use the most up-to-date (and possibly unstable) releases.

```bash
uvx --pre --python 3.13 --from hazen-wales hazen --version
```

#### Running hazen via CLI
The CLI version of hazen is designed to be pointed at single folders containing DICOM file(s). Example datasets are 
provided in the `tests/data/` directory.

```bash
# To see the full list of available Tasks and optional arguments, enter:
hazen -h

# To perform the SNR Task on example data:
hazen snr tests/data/snr/Philips

# The `--report` option generates additional visualisation about the image processing measurement methods and is available 
# for all Tasks. Example usage for the SNR Task, which returns images showing the regions used for SNR calculation.
hazen snr tests/data/snr/Philips --report

# a directory path can be provided to save the report images to:
hazen snr tests/data/snr/Philips --report ./report_images
```

### Web Interface

Development of a [web interface for hazen](https://github.com/GSTT-CSC/hazen-web-app) is in progress.

---

## Contributing to hazen

### Users
Please [raise an Issue](https://github.com/GSTT-CSC/hazen/issues) for any of the following reasons:
- Problems installing or running hazen
- Suggestions for improvements
- Requests for new features

We have used hazen with MRI data from a handful of different MRI scanners, including multiple different vendors. If 
hazen does not perform with your MRI data, or the results are unexpected, please raise an Issue.

### Developers
Please see [CONTRIBUTING.md](CONTRIBUTING.md) for developer guidelines.

---
