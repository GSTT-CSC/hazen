Getting started
===============
.. attention:: These guidelines are written for developers to install *hazen* on MacOS, Linux and Windows and are a work in progress!

If you would like to use with *hazen* via the CLI or contribute to its development, this is the installation guide for you.

If, however, you are interested in using or contributing to the *hazen web app*, please visit that project's GitHub repository `here <https://github.com/GSTT-CSC/hazen-web-app>`_ for its installation guide.

Prerequisites
-------------

* Python 3.11, 3.12 or 3.13 (uv can download Python 3.13 for you, see below)
* Git
* uv

Install
-------

Quick usage with uv (no installation required)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
The fastest way to run *hazen* without permanently installing it is using ``uvx`` (requires `uv <https://docs.astral.sh/uv/>`_):

.. code-block:: bash

   # Install uv if you haven't already
   # On macOS and Linux:
   curl -LsSf https://astral.sh/uv/install.sh | sh
   
   # On Windows:
   # powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

   # Then run hazen directly (no install needed):
   uvx --python 3.13 hazen --help
   uvx --python 3.13 hazen snr tests/data/snr/Philips

This downloads and runs the latest version in a temporary environment. To force the absolute latest version (bypassing cache):
``uvx --reinstall --python 3.13 hazen <command>``

.. warning::
   Always include ``--python 3.13``. Without it, uv uses whichever Python it finds first. If that is Python 3.10
   or older, uv quietly installs an old *hazen* (1.3.4) instead of the latest release, with no error or warning.
   See `Troubleshooting installation`_.

.. note::
   For the Wales-specific version (*hazen-wales*), use ``--from hazen-wales``:
   
   .. code-block:: bash
   
      uvx --python 3.13 --from hazen-wales hazen --help

Install with uv (recommended)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
To install *hazen* permanently using ``uv`` (recommended for most users):

.. code-block:: bash

   uv tool install --python 3.13 hazen
   
   # Or for the Wales-specific version:
   uv tool install --python 3.13 hazen-wales

   # Verify installation: this should print the latest release shown on PyPI
   hazen --version

This installs *hazen* in an isolated environment and adds it to your PATH. ``--python 3.13`` makes uv use
Python 3.13 for *hazen*, and download it if needed, without changing any Python already on your computer.

To update to a new release later:

.. code-block:: bash

   uv tool install --reinstall --python 3.13 hazen

Troubleshooting installation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^
If ``hazen --version`` shows an older version than the latest release, or *hazen* fails to start with
``ImportError: numpy.core.multiarray failed to import``, uv installed *hazen* with an unsupported Python and
fell back to an old release. Reinstall it with Python 3.13:

.. code-block:: bash

   uv tool install --reinstall --python 3.13 hazen
   hazen --version

You need ``--reinstall`` here: without it, uv reports that *hazen* "is already installed" and keeps the old version.
``uv tool upgrade hazen`` doesn't help either, because it keeps the old Python and reports "Nothing to upgrade".

If ``hazen --version`` still shows the old version, an older copy of *hazen* (for example, one installed with
``pip`` or through Anaconda) is probably being run instead. Run ``uv tool update-shell``, close and reopen the
terminal, and check again.

Development install (clone repository)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
For developers contributing to *hazen*:

.. code-block:: bash

   git clone https://github.com/GSTT-CSC/hazen.git
   cd hazen

   # Install dependencies (including dev dependencies)
   uv sync --group dev

   # Run tests to ensure everything is working
   uv run pytest tests/

Legacy install with pip (not recommended)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Alternatively, hazen can be installed using ``pip`` in a virtual environment, though ``uv`` is strongly preferred for better dependency resolution and reproducibility.

.. code-block:: bash

   # Install dependencies (macOS example with Homebrew)
   brew update
   brew upgrade
   brew install openssl openblas lapack
   
   # Set environment variables
   export LDFLAGS="-L`brew --prefix openssl`/lib -L/usr/local/opt/openblas/lib -L/usr/local/opt/lapack/lib"
   export CPPFLAGS="-I`brew --prefix openssl`/include -I/usr/local/opt/openblas/include -I/usr/local/opt/lapack/include"
   export PKG_CONFIG_PATH="/usr/local/opt/openblas/lib/pkgconfig:/usr/local/opt/lapack/lib/pkgconfig"

   # Create and activate a virtual environment
   cd hazen
   python3 -m venv ./hazen-venv
   source hazen-venv/bin/activate

   # Install hazen in editable mode with dev dependencies (needs pip 25.1 or later)
   pip install --upgrade pip setuptools wheel
   pip install -e . --group dev

   # Run tests to ensure everything is working
   pytest tests/

Usage
-----

Command Line
^^^^^^^^^^^^
The CLI version of hazen is designed to be pointed at single folders containing DICOM file(s). Example datasets are provided in the `tests/data/` directory. Depending on your installation method:

* If you used ``uv tool install`` or pip: use ``hazen``
* If you are using ``uvx`` (no installation): use ``uvx hazen``
* If you are using the development install (cloned repo): use ``uv run hazen``

Examples:

.. code-block:: bash

   # Installed version (uv tool install or pip)
   hazen snr tests/data/snr/Philips

   # Development version (from cloned repo)
   uv run hazen snr tests/data/snr/Philips

To see the full list of available tools:

.. code-block:: bash

   hazen --help

The ``--report`` option provides additional information for some of the functions:

.. code-block:: bash

   hazen snr tests/data/snr/Philips --report

After a single task finishes, its report images open in your default image
viewer so you can check them visually. Use ``--no-show`` to stop this. For
``acr_all`` the images are only opened if you pass ``--show``, and
``hazen batch`` never opens them. ``acr_gstt`` and ``acr_remote`` open a page
to confirm the images instead (see `Confirming the Images`_):

.. code-block:: bash

   hazen acr_uniformity tests/data/acr/GE_Artist_1.5T_T1 --no-show
   hazen acr_all /path/to/T1 /path/to/T2 /path/to/SagittalLocaliser --show

Task-Specific Arguments
^^^^^^^^^^^^^^^^^^^^^^^

Several tasks accept additional arguments to modify their behaviour.

Signal-to-Noise Ratio (snr, acr_snr)
"""""""""""""""""""""""""""""""""""""
The SNR tasks support the following optional arguments:

- ``--measured_slice_width``: Provide a float value for the measured slice
  thickness (in mm) to calculate normalised SNR. If omitted, the value is
  parsed from the DICOM header.
- ``--subtract``: Path to a second folder containing an
  identical repeated acquisition to enable calculation via the subtraction
  method.
- ``--coil`` (*snr only*): Specify the coil type as ``"head"`` or ``"body"``.

Example usage:

.. code-block:: bash

   hazen snr tests/data/snr/Philips --measured_slice_width 5.0 --coil head
   hazen acr_snr tests/data/acr/Siemens --subtract tests/data/acr/Siemens_repeat

Relaxometry (relaxometry)
""""""""""""""""""""""""""
The relaxometry task requires the following arguments:

- ``--calc``: Choose calculation type, either ``"T1"`` or ``"T2"``.
- ``--plate_number``: Select which phantom plate to analyse, either ``4`` or
  ``5``.

**Example:**

.. code-block:: bash

   hazen relaxometry tests/data/relaxometry/T1/site1/plate5 --calc T1 --plate_number 5

Profile Mode (--profile)
""""""""""""""""""""""""
Add the ``--profile`` flag to any task to include execution timing metadata
in the results. This is useful for performance monitoring and optimisation.

.. code-block:: bash

   hazen acr_snr tests/data/acr/Philips --profile


Output Formats
^^^^^^^^^^^^^^

Hazen supports multiple output formats controlled by the ``--format`` option:

- ``json`` (default): JavaScript Object Notation, ideal for programmatic processing
- ``csv``: Comma-separated values, suitable for spreadsheet applications  
- ``tsv``: Tab-separated values, useful for data analysis pipelines

.. code-block:: bash

   # CSV format for import into Excel
   hazen snr tests/data/snr/Philips --format csv
   
   # TSV format for data analysis
   hazen acr_snr tests/data/acr/Siemens --format tsv

Result Visibility (--level)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Results are categorized by visibility levels to distinguish between final report 
values and intermediate calculations:

- ``final``: Report-ready metrics suitable for QA records and publication
- ``intermediate``: Detailed metrics for scientific verification and validation
- ``all``: All available measurements including internal calculations (default)

.. code-block:: bash

   # Get only final report values
   hazen snr tests/data/snr/Philips --level final
   
   # Include intermediate values for detailed verification
   hazen acr_uniformity tests/data/acr/Philips --level intermediate

Word Reports (--report-docx, --report-template)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Generate Microsoft Word documents for archival or sharing. This requires the 
``--report`` flag to include measurement visualisations.

.. code-block:: bash

   # Generate Word report with images
   hazen snr tests/data/snr/Philips --report --report-docx ./qa_report.docx
   
   # Use a custom template for institutional styling
   hazen acr_all /path/to/T1 /path/to/T2 /path/to/Localiser \
       --report --report-docx ./monthly_qa.docx \
       --report-template ./hospital_template.docx

When using batch processing, these options correspond to the ``report_docx`` 
and ``report_template`` configuration fields (see Batch Processing section).


Batch Processing
^^^^^^^^^^^^^^^^
For processing multiple acquisitions or running multiple tasks in a single operation, *hazen* provides a batch mode using YAML configuration files.

Generating Configuration Files
""""""""""""""""""""""""""""""""
The easiest way to get started with batch processing is to auto-generate a configuration file from a directory of DICOM files:

.. code-block:: bash

   # Generate config from directory structure
   hazen batch --init /path/to/dicom/data

   # Specify custom output location
   hazen batch --init /path/to/dicom/data --output ./my_batch_config.yml

This scans the directory for DICOM acquisitions and generates a template configuration file with detected tasks and folder paths.

Configuration Schema
""""""""""""""""""""
Batch configuration files are written in YAML with the following structure:

.. code-block:: yaml

   # Required: Configuration format version
   version: "1.0"
   
   # Optional: Constrain compatible hazen versions
   hazen_version_constraint: ">=2.0.0"
   
   # Optional: Description of this batch job
   description: "Monthly QA Analysis"
   
   # Required: Output path for results
   output: "./results/batch_output.json"
   
   # Optional: Result visibility levels to include
   levels: ["final", "all"]
   
   # Optional: Generate Word report (requires --report for images)
   report_docx: "./results/report.docx"
   
   # Optional: Custom template for Word reports
   report_template: "./templates/custom_template.docx"
   
   # Default parameters applied to all jobs
   defaults:
       report: false
       verbose: false
   
   # List of analysis jobs to execute
   jobs:
     - task: acr_all
       folders:
         - "./data/acr/T1"
         - "./data/acr/T2"
         - "./data/acr/SagittalLocaliser"
       overrides:
         report: true
         verbose: true
     
     - task: snr
       folders:
         - "./data/snr/head coil 1"
       overrides:
         subtract: "./data/snr/head coil 2"
         coil: "head"
         measured_slice_width: 5.0

**Key Fields:**

- **version** (required): Configuration file format version (currently "1.0")
- **output** (required): File path for batch results (JSON, CSV, or TSV based on extension)
- **levels**: List of visibility levels to output. Options: ``"final"``, ``"intermediate"``, ``"all"``
- **defaults**: Global parameters applied to all jobs (e.g., ``report``, ``verbose``)
- **jobs**: List of analysis tasks, each specifying:
  - **task**: Task name (e.g., ``acr_snr``, ``snr``, ``uniformity``)
  - **folders**: List of paths to DICOM directories
  - **overrides** (optional): Task-specific parameters that override defaults

Validation with Dry-Run
"""""""""""""""""""""""""
Before executing a batch, validate the configuration without running analysis:

.. code-block:: bash

   # Validate config and list jobs without executing
   hazen batch my_config.yml --dry-run

This parses the configuration, checks folder existence, validates task names, and displays the execution plan. Use this to verify paths and parameters before processing.

Running Batch Jobs
""""""""""""""""""
Execute the batch configuration:

.. code-block:: bash

   # Run batch with default logging
   hazen batch my_config.yml
   
   # Run with detailed logging
   hazen batch my_config.yml --log=debug
   
   # Profile execution time for each job
   # (Note: batch mode always runs with timed execution)

Output and Reports
""""""""""""""""""
Results are written to the path specified in the ``output`` field. When ``report_docx`` is specified, Word documents are generated for each visibility level (e.g., ``report_final.docx``, ``report_all.docx``).

The original configuration file is backed up with a ``.bak`` extension upon successful completion.

Example: Complete ACR Protocol
""""""""""""""""""""""""""""""
Process a full ACR Large Phantom protocol in one command:

.. code-block:: yaml

   version: "1.0"
   output: "./acr_monthly.json"
   levels: ["final"]
   report_docx: "./acr_report.docx"
   
   defaults:
       report: true
       verbose: false
   
   jobs:
     - task: acr_all
       folders:
         - "./data/acr/T1"
         - "./data/acr/T2"
         - "./data/acr/sag_localiser"


GSTT ACR Protocol (acr_gstt)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^
``acr_gstt`` runs every measurement in the GSTT ACR QA work instruction on one
session folder and writes the results to a single workbook. Unlike
``acr_all`` (T1, T2 and sagittal localiser), all GSTT acquisitions use the same
T1 sequence and differ only by coil, plane and reconstruction filters, so each
acquisition is identified by its name.

.. code-block:: bash

   hazen acr_gstt /path/to/session

Preparing the Session Folder
""""""""""""""""""""""""""""
Export the whole exam to one folder with the scanner's standard DICOM export
(classic or enhanced, with or without a ``DICOMDIR``, any folder nesting) and
run ``hazen acr_gstt`` on that folder. The scan names must contain the role
names in the table below (``Head_1`` ... ``Body_Cor_4``), as in the GSTT
ExamCard. hazen groups the images into series and matches each series on its
SeriesDescription, or its ProtocolName if that has no role. Other series
(surveys, coil tests, ``DelRec`` copies) are listed and ignored, and objects
that are not MR images (presentation states, ExamCards) are skipped. If two
series match one role, the newer is used and the other is named in a warning.
The log lists the series used for each role and any role not found. Your
files are not changed.

Alternatively, place each acquisition in a subfolder of the session folder
named after its role. If any subfolder is named after a role, only role
subfolders are used and the DICOM headers are not matched. Two folders matching
the same role (e.g. ``HEAD2`` and ``HEAD2_rep``) stop the run, so rename or
move the one not to use. Other folders (e.g. RF noise) are listed and ignored.

Names are matched ignoring case and separators (``HEAD1``, ``head-1`` and
``Head_1`` are equivalent). The plane can come before or after the number, with
``ax``, ``axial`` or ``trans`` accepted for ``Tra``, and the number may be
zero-padded (``Head_01``). ``WIP``, ``ACR`` and ``QA`` prefixes (Philips adds
``WIP`` to scans of unapproved ExamCards) and anything after a trailing
separator are ignored, so ``WIP Head_1``, ``BODY1_ax``, ``BODY4_sag_rotMAT``
and ``Body_Sag_4`` are all recognised.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Role
     - Acquisition
   * - ``Head_1``, ``Head_2``
     - Head coil, no filters (repeat pair)
   * - ``Head_3``
     - Head coil, intensity correction / normalisation on
   * - ``Head_4``
     - Head coil, 2D distortion correction on
   * - ``Head_5``
     - Head coil, Philips CLASSIC reconstruction (Philips only)
   * - ``Body_Tra_1`` ... ``Body_Tra_4``
     - Body coil, transverse; series 1-4 as for the head coil
   * - ``Body_Sag_1`` ... ``Body_Sag_4``
     - Body coil, sagittal
   * - ``Body_Cor_1`` ... ``Body_Cor_4``
     - Body coil, coronal

Sagittal and coronal images do not need rotating first. A series rotated by a
multiple of 90° or mirrored is detected from slice 1 and analysed (and
reported) in the standard transverse view, as for the individual ACR tasks.

Measurements
""""""""""""
For each coil and plane:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Test
     - Siemens / Philips
     - GE
   * - Slice thickness, slice position, geometric accuracy
     - series 4
     - series 1
   * - Uniformity
     - series 3
     - series 3 (head), series 1 (body)
   * - SNR (subtraction, series 1 minus series 2)
     - series 1, 2
     - series 1, 2
   * - Ghosting (head only)
     - ``Head_1`` (Philips: ``Head_5``)
     - ``Head_1``

The vendor is read from the DICOM ``Manufacturer`` tag; use ``--vendor`` to
override it. Other manufacturers are not supported.

SNR is normalised using the slice thickness measured on the same coil and
plane's slice thickness series (series 4, or series 1 for GE). If that is
unavailable the nominal DICOM slice thickness is used and a warning is logged.
The slice width used is recorded under SNR as ``Slice width used``, or
``Slice width used (nominal)`` when the DICOM value was used.

A test whose folders are missing is recorded as ``skipped``; a test that raises
an error, or gives no report-ready measurement (its error is in the log), is
recorded as ``failed`` and the rest still run. Slice position (slices 1 and 11)
and geometric accuracy (slices 1 and 5) are ``failed`` if either slice could not
be measured; the other slice keeps its values. ``hazen`` exits with
a non-zero status if anything failed. SNR is skipped, not measured with the
single-image method, when the repeat series is missing.

Confirming the Images
"""""""""""""""""""""
Before writing any results, ``acr_gstt`` and ``acr_remote`` open a page in your
browser so you can check that the ROIs and lines are in the right place. It
shows one test at a time: a reference image, then the image of every coil and
plane.

1. Click any image where the placement is wrong. *Enlarge* shows it at a larger
   size beside the reference.
2. Press Enter to confirm the rest and go to the next test.
3. On the last screen, check your answers, add your name if you want it
   recorded, and choose *Write results*.

An image hazen could not measure is shown with the reason, and skipped tests are
listed on the last screen.

- A value whose image you reject stays in the results, marked failed. Measure it
  again by hand.
- If you reject slice thickness, ``acr_gstt`` recalculates SNR on the same coil
  and plane with the nominal slice thickness.
- Reloading the page keeps your answers. Closing it, or pressing Ctrl+C in the
  terminal, stops hazen without writing results, and it exits with a non-zero
  status.
- If the results file cannot be written, for example because it is open in
  Excel, the page says so and you can try again.

The page is served by hazen to your own computer only. Use ``--no-confirm`` to
write the results without asking, for example in a script. They are then marked
``not confirmed``. The same happens with ``--no-report`` or ``--no-show``, when
the ``CI`` environment variable is set, and on Linux without a display.

Outputs
"""""""
- ``<session>/hazen_results.xlsx``. The *Results* sheet has one row per test
  and report-ready measurement (e.g. ``uniformity`` / ``Integral uniformity``)
  and one column per coil and plane (``Head TRA``, ``Body TRA``, ``Body SAG``,
  ``Body COR``). Values stay numeric with their unit shown in the cell format.
  A cell is filled red when its test was skipped or failed there; the reason
  is in the summary printed at the end. The last row, ``confirmation``, says
  whether the ROI and line placement was checked, and the *Confirmation* sheet
  lists every image. Each test then has its own sheet of
  report images, labelled by role and task, e.g. ``Body_Sag_4_SlicePosition``.
- ``--result PATH`` writes the results elsewhere and ``--format csv|tsv|json``
  writes the same table as text, without images and with units after each
  value (``-`` writes it to stdout). A test hazen could not measure is written
  as ``failed``, and a skipped one is left empty.
- ``<session>/hazen_report/<Role>/<Task>/`` report images (``--output`` to change,
  ``--no-report`` to disable).
- ``<session>/hazen_report/montage.png`` one image for a visual check of the
  whole session, opened in your default image viewer when the run finishes if
  you use ``--no-confirm`` (add ``--no-show`` to stop this).
  It has one row per coil and plane and one tile per report image, showing
  only the phantom with its ROIs and lines, captioned with the result, e.g.
  ``HEAD_TRA: Slice Thickness = 4.98mm``. A failed test shows the
  slice it failed on, and a skipped test is a grey tile. Each tile is also saved next to its report image as ``*_overlay.png``.

Remote ACR Protocol (acr_remote)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
``acr_remote`` runs the ACR measurements of the NHSBSP breast-screening MRI QA
on a session acquired by a site and sent to us: one T1 acquisition per plane,
transverse on the head/neck coil and sagittal and coronal on the body and spine
coils. Results go to the same workbook layout as ``acr_gstt``.

.. code-block:: bash

   hazen acr_remote /path/to/export

Series Matching
"""""""""""""""
Pass the whole export as it arrives; folder names are ignored. Every DICOM file
under the session folder is read (``hazen_report``, ``DICOMDIR`` and non-DICOM
files are skipped), grouped into series by ``SeriesInstanceUID`` and matched on
its headers:

- The plane is ``ACR`` followed by a plane name in the ``SeriesDescription``,
  ignoring case and separators: ``tra``, ``ax``, ``axial`` or ``transverse``;
  ``sag`` or ``sagittal``; ``cor`` or ``coronal``. So ``ACR_TRA``,
  ``ACR Axial`` and ``acr-coronal`` all match. ``ProtocolName`` is used when the
  description names no plane; if both name a plane and disagree, the
  description wins and a warning is logged.
- On Siemens, only the distortion-corrected series (``DIS2D`` in
  ``ImageType``) of each plane is analysed. ``ImageType`` wins over an ``_ND``
  suffix in the name; a mismatch is warned about.
  Enhanced (multi-frame) exports are read too: their ``ImageType`` has
  neither marker, so the per-frame Siemens private copy of it is used.
- Objects that are not images (presentation states, reports) and second
  copies of an image (the same series exported into two folders) are
  skipped.

Everything else is listed in the summary but not analysed:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Listed as
     - Series
   * - uncorrected
     - The same acquisition without distortion correction (``ND`` in
       ``ImageType``, "unfiltered images")
   * - visual check
     - RF noise, B0 field map and breast NONSUP / FATSUP series, kept for a
       physicist to view (description contains ``noise``, ``field_map``,
       ``fieldmap``, ``b0_map``, ``b0map``, ``nonsup``, ``nosup``,
       ``non_sup``, ``fatsup``, ``fat_sup``, ``fat sup`` or ``suppress``, or
       ``sup`` on its own as in ``SUP`` and ``NO_SUP``)
   * - unknown
     - Anything else, with a warning naming the series
   * - ignored
     - An older distortion-corrected series of a plane that has a newer one

Other manufacturers have no ``DIS2D`` / ``ND`` marker, so every ACR series of a
plane is a candidate and a warning says the correction status could not be
read. Export only the distortion-corrected series for each plane.

Measurements
""""""""""""
Each plane's distortion-corrected series gets every test:

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Role
     - Coil
     - Tests
   * - ``TRA``
     - head
     - SNR, uniformity, ghosting, slice thickness, slice position,
       geometric accuracy
   * - ``SAG``
     - body
     - as for ``TRA``
   * - ``COR``
     - body
     - as for ``TRA``

SNR uses the single-image method on the distortion-corrected series (there is
no repeat acquisition to subtract), so it has no ``Slice width used`` row.

A plane with no series, or with only an uncorrected series, has its tests
recorded as ``skipped``; the second case also warns that the series should be
reconstructed again with distortion correction. If two distortion-corrected
series match the same plane (a repeat, or a copy rotated on the scanner), the
newest is used (latest ``SeriesDate`` / ``SeriesTime``, then highest
``SeriesNumber``) and the other is listed as ignored, with a warning naming
both. Series from more than one scanner (``DeviceSerialNumber``, else
``StationName``) stop the run: send one scanner's export at a time. A session
spread over several study dates from one scanner is allowed, with a warning.

Outputs
"""""""
As for ``acr_gstt``: ``<session>/hazen_results.xlsx`` (``--result`` and
``--format`` to change), with one column per plane (``TRA``, ``SAG``,
``COR``) and image sheets labelled e.g. ``COR_SlicePosition``, and
``<session>/hazen_report/<Role>/<Task>/`` report images (``--output`` to
change, ``--no-report`` to disable), and the
``<session>/hazen_report/montage.png`` visual check. The images are confirmed
first, as described in `Confirming the Images`_. There is no ``--vendor`` option.

Web interface
^^^^^^^^^^^^^
Please refer to the *hazen web app* GitHub repository `here <https://github.com/GSTT-CSC/hazen-web-app>`_ for more information.

Contributing
------------

Developers should use the **Development install** method above with ``uv sync --group dev``.

Key points for contributors:

* Create a Git feature-branch for your ticket
* Ensure all tests pass: ``uv run pytest tests/``
* Dependencies are managed via ``pyproject.toml``; the ``uv.lock`` file is automatically maintained by ``uv`` and should be committed to the repository
* The code is properly formatted by either running ``uv run ruff format`` or ``make format``

The ``Makefile`` provides a lot of convenience for testing, formatting, building documentation and more. Run: ``make help`` for more information.

If you would like to contribute to the development of *hazen*, please take a look at the `Contributing`_ page.

Releasing
---------

The Release Manager should ensure:
* Dependencies are managed using ``uv`` and specified in ``pyproject.toml``
* The ``uv.lock`` file is committed to the repository (automatically maintained by ``uv``)
* All outstanding issues for the current release have been closed, or, transferred to future release.
* All tests are passing on GitHub Actions.
* The version number has been updated in ``pyproject.toml``:
* The ``release`` branch has been merged into ``main`` branch
* A new release has been created with a new version tag (tag = version number)
* RMs of other branches should update their release from the latest release as soon as possible and deal with any merge conflicts.
* RMs: Ryan Satnarine, Daniel West

Users
-----
Please `raise an Issue <https://github.com/GSTT-CSC/hazen/issues>`_ if you have any problems installing or running *hazen*.

We have used *hazen* with MRI data from a handful of different MRI scanners, including multiple different vendors. If your MRI data doesn't work with *hazen*, or the results are unexpected, please submit an Issue and we will investigate.

