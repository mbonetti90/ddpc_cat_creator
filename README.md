# Gravitational Wave Source Catalog Standardizer

This project provides a standardized framework to convert heterogeneous gravitational-wave source data into homogeneous HDF5 catalogues. It accommodates multiple types of sources (e.g., MBHB, EMRI, stellar binaries), supports unit enforcement, metadata structuring, and optional visualization.

---

## Project Structure

- **`catalog_maker.py`**: Main script to execute the full pipeline — loading, validating, completing, saving the data, and reading/updating existing HDF5 catalogs.  
- **`func.py`**: Core utilities to validate, standardize, complete, export, read, and update data.  
- **`define.py`**: Centralized configuration for required/optional columns and units for each supported source type.
- **`update_readme_schema.py`**: regenerates the column specification at the end of this README from `define.py`.
- **`tests/`**: regression tests (`python -m pytest tests`).

---

## Supported Source Types

The following source types are supported and controlled through the `--sourcetype` argument:

- MBHB  
- EMRI  
- StellarBinaryBHBH  
- StellarBinaryWDWD  
- StellarBinaryNSNS  
- StellarBinaryBHNS  
- StellarBinaryNSWD  

Each type has a specific set of required and optional columns, validated against `define.py`.

---

## Usage Instructions

### 1. **Install Required Libraries**

Simple installation using pip:

```bash
pip3 install scipy pandas numpy h5py matplotlib astropy seaborn lisaconstants
```

Using a virtual environment is recommended.

# Using conda
- Create the environment from the YAML file (python 3.11 is required)

```bash
conda env create -f environment_ddpc_cat_creator.yml
```
- Activate the environment

```bash
conda activate env_ddpc_cat_creator
```

# Using pip
Or if you want to use pip only, first create and activate a virtual environment with python 3.11, then run:

```bash
conda create -n env_ddpc_cat_creator python=3.11
conda activate env_ddpc_cat_creator
pip3 install -r requirements_ddpc_cat_creator.txt
```

### 2. Prepare Your Input Data

You can provide input data either as **files** (for command-line usage) or as **in-memory Python objects** (for Jupyter notebook usage, temporary files are automatically created).

#### **File-based Input (Command-line)**
You are expected to provide at least two files: dataset and metadata. Your dataset will be read into an `astropy.table.QTable` format.
If column labelling do not comply with the one enforced here (see end of this file), you need to provide an additional third file with header info. 
Listed below are the various possibilities:

1) Each column in data includes units in brackets, e.g., `PrimaryMassSourceFrame[Msun]` and naming sticks to the convention reported at the end of this file.
In this case only two files are needed: dataset and metadata.
The function `extract_units` will automatically extract and assign units producing astropy quantities.

Example of expected tab-delimited input:

```
PrimaryMassSourceFrame[Msun]    SecondaryMassSourceFrame[Msun]    OrbitalFrequencySourceFrame[Hz]
10.0                 8.0                    1e-3
```

2) Each column in data includes units in brackets, e.g., `m1[Msun]`, but the naming does not comply with the one at the end of this file or
the input file is a binary file, e.g. hdf5, where dataset names do not contain units and are different from the expected ones.
In this case you need to provide three files: dataset, metadata and header (i.e. a file that logically connects names of column in input file with those enforced here). 

Example of expected tab-delimited data input:

```
m1[Msun]    m2[Msun]    f[Hz]
10.0        8.0         1e-3
```

Example of expected header input (key-value structure, use `:` or `=` to link key to value in each line):
```
PrimaryMassSourceFrame: m1[Msun]	
SecondaryMassSourceFrame: m2[Msun]	
OrbitalFrequencySourceFrame: f[Hz]	
```

3) No header is provided in data.
Also in this case you need to provide three files: dataset, metadata and header. 
You must indicate the units of each column, that will be read using default pandas/astropy naming: col1,col2,col3...

Example of expected header input (key-value structure, use `:` or `=` to link key to value in each line):
```
PrimaryMassSourceFrame: col1[Msun]	
SecondaryMassSourceFrame: col2[Msun]	
OrbitalFrequencySourceFrame: col3[Hz]	
```


Additional information have to be specified into a file to be read as metadata. File has config file format, i.e. key-value structure, use `:` or `=` to link key to value in each line. Lists are separated by `;`; write `\;` for a semicolon that is part of a value (e.g. `References: Smith et al.\; 2020; DOI2`). Example below:
```
CommonDatasetName: mojito-heavy
Version: 0.0
Owners: Person1; Person2
Contributors: Person3; Person4
Emails: Person1@mail.com; Person2@mail.com
References: DOI1; DOI2
Website: www.random.com
Description: """Info about content, please provide information.
It can span multiple lines, contain "quotes", empty lines and markdown."""
Waveform: XXX
SkyCoordinateSystem: Equatorial
# yes: cosmological sources (Redshift > 0); no: local sources, e.g. Milky Way, LMC, Andromeda (Redshift = 0)
HubbleFlow: yes
```

Example files are provided into the `template_files` folder.

Note0: when the metadata are given as a Python dict (`write_temp_inputs`), use Python lists for lists: semicolons inside the values are escaped automatically, and a string stays a string.

Note1: `CommonDatasetName` (e.g. `mojito-light`, `mojito-heavy`) is required: it is stored in the metadata and appended to the output file name.

Note2: the `Description` field can span multiple lines if it is enclosed in triple double quotes `"""..."""` (recommended: inside it, empty lines, lines starting with `#`, quotes and relative indentation are preserved; the indentation common to all lines after the first is removed, so an indented Python string gets no leading spaces).
Enclosing it in single double quotes `"..."` still works, but then the description ends at the first line ending with `"`.

Note3: `SkyCoordinateSystem` must be `Equatorial` or `Ecliptic`. `NumberBinaries`, `SourceType`, `DateCreation`, `LISA_EPOCH_TCB` and the random-sampling entries `RandomSeed`, `NumberChunks`, `RowsPerChunk` / `ChunkIndex` (see [Random sampling and reproducibility](#random-sampling-and-reproducibility)) are filled in by the code.

Note3b: `HubbleFlow` is required. It says whether the sources are carried by the expansion of the Universe:
- `yes` (or `true`): **cosmological sources** (MBHB, EMRI, extragalactic stellar-mass binaries). `Redshift` must be > 0
  (given, or computed from `LuminosityDistance` with Planck15), and source-frame and SSB-frame quantities differ by
  the cosmological redshift: f_SSB = f_src/(1+z), m_SSB = m_src (1+z), t_SSB = t_src (1+z).
- `no` (or `false`): **local sources** (Milky Way, LMC, Andromeda, Local Group). There is no cosmological redshift:
  `Redshift` is 0 (written by the code if not given; any other value is an error), the source frame is the SSB frame,
  and `LuminosityDistance` is the actual distance, never converted from or to a redshift.

The value is case-insensitive (a Python bool also works) and is stored as `yes`/`no`. A warning is given for local
sources farther than `define.LOCAL_DISTANCE_MPC` = 5 Mpc and for cosmological sources closer than that. `HubbleFlow`
cannot be changed by an update (the derived columns depend on it), and files with different values cannot be merged.

Note4: in case of a input csv file, the delimiter is automatically guessed from the context. To avoid issue you might want to stick to common delimiters, like space, tab or comma.

Note5: when a header file is given, only the columns listed in it are read; the other columns of the input data are ignored (with a warning).

Data passed to update an existing HDF5 file uses the same inputs as for creation (dataset, metadata, optional header). The only difference is selecting the update mode via `--update` (append missing columns) or `--update_replace` (append and replace matching columns). See the commands in the next sections.

#### **In-memory Input (Jupyter Notebooks)**
For Jupyter notebook usage, you can provide data as Python objects:

- **Dataset**: A `pandas.DataFrame` with your source parameters
- **Metadata**: A Python `dict` with metadata information
- **Header** (optional): A Python `dict` mapping canonical parameter names to your column names with units (e.g., `{"PrimaryMassSourceFrame": "m1[Msun]", "OrbitalFrequencySourceFrame": "f[Hz]"}`)

The `write_temp_inputs()` helper function will automatically create temporary files from these objects for processing.

### 3. Run the Standardization Pipeline

#### **Command-line Usage**

```bash
usage: catalog_maker.py [-h] --sourcetype
                        {MBHB,EMRI,StellarBinaryBHBH,StellarBinaryWDWD,StellarBinaryNSNS,StellarBinaryBHNS,StellarBinaryNSWD}
                        [--input_data INPUT_DATA] [--input_header INPUT_HEADER] [--input_metadata INPUT_METADATA]
                        [--output OUTPUT] [--plot] [--randomstate RANDOMSTATE] [--chunk CHUNK] [--verbose] [--read READ]
                        [--update] [--update_replace] [--overwrite]
```

Action modes:
- Create: process input data/metadata and create a new HDF5 catalog. `--output X.hdf5` writes `X_<CommonDatasetName>.hdf5` (and its README). If that file already exists the run stops before processing, unless `--overwrite` is given.
- Read-only: load and print/list content of an existing HDF5 without modifying it. `--read` takes the exact file path; `--sourcetype` is optional (taken from the file).
- Update (append): add new columns and metadata entries that are missing in an existing HDF5; existing datasets are preserved. Columns or metadata entries already present with the same values are skipped; with different values the update stops.
- Update (replace): as append, but datasets and metadata entries with the same names are replaced.

For both update modes `--output` is the exact path of the existing file (e.g. `X_<CommonDatasetName>.hdf5`), everything is checked before the file is modified, `DateUpdate` is set, and derived quantities are not recomputed.

Create:
```bash
python catalog_maker.py --sourcetype <SourceType> --input_data <input_file> --input_metadata <input_metadata> --output <output_file> [--input_header <input_header>] [--plot] [--randomstate <int>] [--chunk <int>] [--verbose]
```
Practical example:
```bash
python catalog_maker.py --sourcetype MBHB --input_data test_input.txt --input_metadata test_metadata.txt --output test_output.hdf5
```

Read-only:
```bash
python catalog_maker.py --sourcetype <SourceType> --read <existing_file.hdf5> [--plot] [--verbose]
```
Practical example:
```bash
python catalog_maker.py --read test_output_mojito-heavy.hdf5
```

Update (append missing columns):
```bash
python catalog_maker.py --sourcetype <SourceType> --input_data <input_file> --input_metadata <input_metadata> [--input_header <input_header>] --output <existing_file.hdf5> --update [--plot] [--verbose]
```
Practical example:
```bash
python catalog_maker.py --sourcetype MBHB --input_data extra_columns.txt --input_metadata extra_meta.txt --output test_output_mojito-heavy.hdf5 --update
```

Update-and-replace (overwrite matching columns):
```bash
python catalog_maker.py --sourcetype <SourceType> --input_data <input_file> --input_metadata <input_metadata> [--input_header <input_header>] --output <existing_file.hdf5> --update_replace [--plot] [--verbose]
```
Practical example:
```bash
python catalog_maker.py --sourcetype MBHB --input_data replacement_columns.txt --input_metadata replacement_meta.txt --output test_output_mojito-heavy.hdf5 --update_replace
```

Arguments explanation:

- `--sourcetype`: Type of gravitational wave source (MBHB,EMRI,StellarBinaryBHBH,StellarBinaryWDWD,StellarBinaryNSNS,StellarBinaryBHNS,StellarBinaryNSWD).  
- `--input_data`: (Optional) Path to input file with source parameters (e.g., .txt, .csv, .hdf5).
- `--input_metadata`: (Optional) Path to input file with metadata info (.txt; config file format key-value structure, use : or = to link key to value in each line).  
- `--input_header`: (Optional) Path to input file with header info (.txt; config file format key-value structure, use : or = to link key to value in each line). 
- `--output`: (Optional) Path to output `.hdf5` file. For update modes, this must be an existing file to modify.
- `--plot`: (Optional) Generate plots of datasets in the HDF5.  
- `--randomstate`: (Optional) Seed of the random sampling of missing optional columns (non-negative integer, default: 42); stored in the metadata as `RandomSeed`. Use a different seed for every catalogue. The global numpy random state is not modified.  
- `--chunk`: (Optional) Index (0, 1, ..., K-1) of this chunk when a big catalogue is made in K chunks, all with the same `--randomstate`, to be joined with `merge_hdf5` (see [Random sampling and reproducibility](#random-sampling-and-reproducibility)). Stored as `ChunkIndex`.  
- `--verbose`: (Optional) Increase output verbosity.
- `--read`: (Optional) Read-only mode; supply the HDF5 file path as value.
- `--update`: (Optional) Update by appending missing columns from provided input.
- `--update_replace`: (Optional) Update and replace matching existing columns.
- `--overwrite`: (Optional) Create mode only: replace the output file if it already exists.

Rules:
- `--read` cannot be combined with `--update` or `--update_replace`.
- Provide `--input_data` and `--input_metadata` unless using `--read`.
- When updating, ensure column names and units match the schema (see end of README); supply `--input_header` if needed.

#### **Jupyter Notebook Usage**

```python
from catalog_maker import write_temp_inputs, process_catalog
import pandas as pd

# Prepare your data as a DataFrame
df = pd.DataFrame({
    'PrimaryMassSourceFrame[Msun]': [10.0, 15.0, 20.0],
    'SecondaryMassSourceFrame[Msun]': [8.0, 12.0, 18.0],
    'OrbitalFrequencySourceFrame[Hz]': [1e-3, 2e-3, 1.5e-3]
})

# Prepare metadata as a dictionary
metadata = {
    'Version': '1.0',
    'Owners': 'Your Name',
    'Contributors': 'Contributor Names',
    'Emails': 'your.email@domain.com',
    'References': 'DOI or reference',
    'Website': 'www.yourwebsite.com',
    'Description': """Description of your catalog, use docstring to span multiple lines.
    This can include detailed information about the catalog's contents, structure, and any other relevant details.""",
    'Waveform': 'YourWaveformModel',
    'SkyCoordinateSystem': 'Equatorial',
    'HubbleFlow': 'yes',  # cosmological sources; 'no' for local sources (Milky Way, LMC, Andromeda)
}

# Optional: header mapping if your column names differ from standard
header_mapping = {
    'PrimaryMassSourceFrame': 'm1[Msun]',
    'SecondaryMassSourceFrame': 'm2[Msun]', 
    'OrbitalFrequencySourceFrame': 'f[Hz]'
}

# Create temporary files and run the pipeline (the 4th value is the optional astro-data file)
data_path, meta_path, header_path, astro_path = write_temp_inputs(df, metadata, header_mapping)
data, meta, astro = process_catalog(
    sourcetype="MBHB",
    input_data=data_path,
    input_metadata=meta_path,
    input_header=header_path,  # None if no header mapping needed
    output="my_catalog.hdf5",  # written as my_catalog_<CommonDatasetName>.hdf5
    plot=False,
    verbose=False
)

# read it back
data, meta, astro = process_catalog(sourcetype="MBHB", read="my_catalog_mojito-heavy.hdf5")
```

Big catalogues can be processed in chunks (one `process_catalog` call per chunk, with `randomstate=(seed, chunk)`, chunk = 0, 1, ...,
see [Random sampling and reproducibility](#random-sampling-and-reproducibility)) and merged with
`merge_hdf5(list_of_files, output="catalog.hdf5")`. The files are checked for consistency before merging; by default they are deleted
after a successful merge (`delete_inputs=False` keeps them). Neither `process_catalog` (create mode) nor `merge_hdf5` replaces
an existing file unless called with `overwrite=True`.

Further examples provided in a Jupyter notebook `example_cat_maker.ipynb`.

### 4. Functionality Overview

- **catalog_maker.py**  
    - CLI: parses command-line arguments via `main()` and enforces exclusive action modes (create vs read vs update).  
    - Programmatic API: `process_catalog()` mirrors CLI behaviors for notebooks and scripts.  
    - Notebook helpers:
      - `write_temp_inputs(data_obj, metadata_obj, header_obj=None)`
      - `write_temp_dataframe_to_csv()`
      - `write_temp_metadata_dict()`
      - `write_temp_header_file()`
    - Pipeline steps:
      - Load input files: `load_user_data(input_data, input_metadata, sourcetype)`
      - Standardize labels/units: `standardize_data(qtable, metadata, sourcetype, file_header=None)`
      - Validate and complete optional fields: `validate_and_complete_data(qtable, metadata, sourcetype)`
      - Save to HDF5: `save_to_hdf5(qtable, metadata, output_path, sourcetype)`
      - Visualize: `plot_hdf5_content(hdf5_path)`
      - Read/Update existing catalogs: `read_or_update_hdf5(hdf5_path, sourcetype, new_columns=None, new_metadata=None, overwrite=False)`

- **func.py** (main components)
  - File I/O and parsing
    - `read_data_file(path)` — ASCII/HDF5 reader, with delimiter/header detection.
    - `guess_delimiter(path)`, `has_header(path, delimiter)`
    - `parse_metadata_file(path)` — config-like key/value with multi-line Description support.
    - `parse_header_file(path, sourcetype)` — maps input columns (with units) to canonical names.
    - `extract_units(qtable)` — enforces and applies units from headers like `Var[unit]`.
  - Standardization and completion
    - `standardize_data(qtable, metadata, sourcetype, file_header=None)` — checks headers, applies mapping, normalizes units against `define.py`.
    - `validate_and_complete_data(qtable, metadata, sourcetype)` — fills derivable quantities, samples optional angles, handles coordinate frames, adds mass/ratio, times, etc.
  - HDF5 utilities
    - `save_to_hdf5(qtable, metadata, filename, sourcetype)` — writes Binaries datasets with unit attributes and Metadata group.
    - `read_or_update_hdf5(hdf5_file, sourcetype, new_columns=None, new_metadata=None, overwrite=False)`  
      - Without new columns/metadata: returns the in-file data and metadata (read-only).
      - With `new_columns`: adds per-row datasets to Binaries; lengths must match catalog size; canonical names validated.
      - With `overwrite=True`: replaces existing datasets/attributes that have the same names (update-and-replace mode).
    - `write_hdf5_readme(hdf5_path, output_readme_path=None)` — generates a per-file README with structure, units, and metadata summary.
    - `plot_hdf5_content(hdf5_path)` — quick pair-plot of selected datasets.

- **define.py**  
    Defines standardization schema for each SourceType, including:  
    - Required and Optional Columns  
    - Expected Units  
    - Sampling Instructions for filling missing optional columns:  
      - `uniform`: Sample uniformly within a range.  
      - `cos_uniform`: θ = arccos(x), x uniform: polar angles in [0, π].  
      - `sin_uniform`: θ = arcsin(x), x uniform: latitudes in [-π/2, π/2].  

- **Coalescence time** (`TimeCoalescencePeters*`, Peters 1964), when not given, is computed from the masses and
  `OrbitalFrequencySourceFrame`, `SemiLatusRectum` (EMRI) or, for circular orbits, `GW22FrequencySourceFrame`. Without masses,
  for circular orbits, it uses the chirp mass from `Amplitude`, `GW22FrequencySourceFrame` and `LuminosityDistance`
  (`chirp_mass_from_amplitude`, the inverse of `evaluate_GW_amplitude`); no mass column is added. Otherwise it is NaN.

### Validation and completion rules (`validate_and_complete_data`)

The input is checked before anything is derived; every problem raises a `ValueError` that names the columns
and a row. Nothing is silently corrected.

- **Columns and values**: only columns defined in `define.py` for the source type; numbers (not text) with a
  unit convertible to the `define.py` one (dimensionless columns may have no unit, e.g. `x[]`); finite values;
  values inside the allowed range of each column (see the column specification below: e.g. masses > 0, spin
  magnitudes in [0, 1], spin components in [-1, 1], `Eccentricity` in [0, 1), polar angles and `InclinationAngle`
  in [0, π], azimuthal angles and phases in [0, 2π], `PolarisationAngle` in [0, π], latitudes in [-π/2, π/2]).
  Angles are **not** wrapped. `ID` values must be unique. Values within rounding (1e-12) of a closed bound are clipped.
- **Required columns** may be missing only if they can be derived from the given ones, e.g.
  `LuminosityDistance` from `Redshift` (Planck15) or from `GalactocentricX/Y/Z`; source-frame quantities from
  SSB-frame ones and the redshift; orbital frequency from the GW22 one (circular orbits); component masses from
  `TotalMassSSBFrame` or `ChirpMassSSBFrame` and `MassRatio` (or `MassRatioBig`); spin magnitude from `SpinCompZ`.
- **Redundant inputs must agree** (relative tolerance `define.CONSISTENCY_RTOL` = 1e-5): source vs SSB frame
  (f_src = f_SSB (1+z), fdot_src = fdot_SSB (1+z)², m_SSB = m_src (1+z), t_SSB = t_src (1+z)); for circular orbits
  (`Eccentricity` = 0 or absent) f_GW22 = 2 f_orb and fdot_GW22 = 2 fdot_orb; `ChirpMassSSBFrame`, `TotalMassSSBFrame`,
  `MassRatio` = m2/m1 and `MassRatioBig` = m1/m2 vs the component masses; `LuminosityDistance` vs `Redshift`
  (`HubbleFlow` = yes; Planck15, loose tolerance `COSMOLOGY_RTOL` = 10% to allow other cosmologies); `LuminosityDistance` vs the
  galactocentric distance; sky positions given in several systems (`ANGLE_ATOL` = 1e-5 rad); spins (below).
  `Amplitude` and the frequency derivatives are *not* checked against the masses (e.g. interacting WD-WD).
- **Distances and redshift** follow the metadata `HubbleFlow` (Note3b above):
  - `no` (local sources): `Redshift` = 0, `LuminosityDistance` (or `GalactocentricX/Y/Z`) gives the distance, which
    is required where `define.py` requires it (it cannot come from the redshift);
  - `yes` (cosmological sources): `Redshift` > 0; a missing redshift is obtained from `LuminosityDistance` (Planck15,
    for distances between 4.4e-7 Mpc and 1.3e6 Mpc, i.e. z from 1e-10 to 100; an error outside this range), a missing
    distance from `Redshift`.
- **Spins** can be given as the magnitude `SpinParameter` (with or without `PolarAngle...Spin`,
  `AzimuthalAngle...Spin`), as the three components `SpinCompX/Y/Z`, or as `SpinCompZ` only (aligned spins).
  The output has **both** representations (magnitude + angles, and the components where `define.py` has them):
  - components: magnitude = |S|, polar angle = arccos(Sz/|S|), azimuthal angle = atan2(Sy, Sx);
  - `SpinCompZ` only: aligned spins, magnitude = |Sz|, polar angle 0 (Sz ≥ 0) or π (Sz < 0);
  - magnitude only: polar angle 0 (aligned; EMRI: sampled as in `define.py`);
  - azimuthal angle not given: **0 for (anti-)aligned spins** (Sx = Sy = 0, `SpinCompZ` only, or polar angle 0 or π
    within `ANGLE_ATOL` = 1e-5), where it is not defined and is never sampled; sampled as in `define.py` only for
    tilted spins (e.g. EMRI with a sampled polar angle). X and Y components of aligned spins are exactly 0.
  Given representations must agree within `SPIN_ATOL` = 1e-5. A signed `SpinParameter` is out of range: give
  `SpinCompZ` instead. `SpinCompX`/`SpinCompY` require all three components.
- **Phases**: for circular orbits `MeanAnomaly` and `OrbitalPhase` are the same quantity: if both are given they
  must agree (modulo 2π), if one is given it is copied to the other, if none is given one value is sampled for both.
  For eccentric orbits they are independent (each given or sampled).
- **Sky position**: the system in `SkyCoordinateSystem` is written (converted from the other one, or from
  `GalactocentricX/Y/Z`, astropy default Galactocentric frame); the other system and the galactocentric
  coordinates are not written. Without any sky position, it is sampled isotropically.
- **Primary = heavier body**: rows with `PrimaryMassSourceFrame` < `SecondaryMassSourceFrame` have all
  primary/secondary quantities swapped (masses, spins, spin angles and components), with a warning. For source
  types where only the primary has some quantities (`StellarBinaryBHNS`, `EMRI`), an error is raised instead.
- **Output**: `ChirpMassSSBFrame`, `TotalMassSSBFrame`, `MassRatio` (≤ 1) and `MassRatioBig` are recomputed from the
  masses; every column has the `define.py` unit and is checked against its allowed range.

The stress tests in `tests/test_stress.py` check these rules on thousands of random input combinations built from
consistent reference catalogues (`tests/truth.py`); run `python -m pytest tests` (`RUN_SLOW=1` adds large catalogues,
`STRESS_TRIALS=N` changes the number of random combinations per case).

### Random sampling and reproducibility

Optional columns that are missing from the input and have a **sampling** entry in `define.py` (inclination,
polarisation, phases, spin angles, sky position, ...) are drawn at random. The draws are reproducible:

- **Seed.** `process_catalog(randomstate=...)` (CLI `--randomstate`, default 42) sets the seed. The global numpy random
  state is neither used nor modified.
- **One generator per column.** Each sampled column has its own generator, built with numpy's `SeedSequence` from the
  seed, the chunk index and the column name (`func.column_generator`):
  `SeedSequence(entropy=[seed, chunk], spawn_key=(crc32(column name),))`. The values of a column therefore do not
  depend on which other columns are given or sampled, nor on the order in which they are sampled. Row i of a column
  gets the i-th number of that column's stream, so the values follow the order of the rows.
- **One seed per catalogue.** The source type and the dataset name are not part of the key: two catalogues made
  with the same seed get the same random values row by row (e.g. the same inclination for source 0 of both). Use a
  different seed for every catalogue (population), e.g. 42, 43, 44, ... as in `pipeline.ipynb`.
- **Chunks.** A big catalogue can be made in K chunks, one `process_catalog` call per chunk with
  `randomstate=(seed, chunk)`, chunks numbered from 0: `chunk = 0, 1, ..., K-1` (CLI `--randomstate SEED --chunk k`),
  all with the same seed and the same number of rows except the last chunk (which may have fewer), and then joined
  with `merge_hdf5`. An integer seed is the same as `(seed, 0)`, so chunk 0 equals a single-pass run on the same rows.
  `(seed, chunk)` pairs never collide: chunk 1 of seed 42 is not chunk 0 of seed 43 (passing `seed + i` as the seed
  of the i-th chunk would make them collide).
- **Metadata.** The code records how the random columns were drawn (these entries cannot be given in the metadata
  file with a different value, nor changed by an update):
  - `RandomSeed`: the seed used;
  - `NumberChunks`: 1 for a catalogue made in one pass (`randomstate=seed`), K for K chunks joined by `merge_hdf5`;
  - `RowsPerChunk`: rows of every chunk except the last, which may have fewer (`N_per_chunk` in the notebooks); for a
    catalogue made in one pass, its number of rows;
  - `ChunkIndex`: only in a single chunk made with `randomstate=(seed, chunk)`. `merge_hdf5` checks that the files
    have the same `RandomSeed`, `ChunkIndex` 0, 1, ..., K-1 in the order given and the same number of rows except
    the last, then writes `NumberChunks = K` and `RowsPerChunk` without `ChunkIndex`. Files made before these entries
    existed are merged with a warning, without them.
- **Reproducing a catalogue.** Split the same input rows, in the same order, into chunks of `RowsPerChunk` rows and run
  chunk k = 0, ..., `NumberChunks`-1 with `randomstate=(RandomSeed, k)`, with the same version of the code; with
  `NumberChunks = 1`, `randomstate=RandomSeed` on the whole input.

Example (a catalogue made in chunks):
```python
SEED = 43
files = []
n_chunks = (len(df) - 1) // N_per_chunk + 1
for i in range(n_chunks):   # chunks 0, 1, ..., n_chunks-1
    data_path, meta_path, header_path, _ = write_temp_inputs(df[i * N_per_chunk:(i + 1) * N_per_chunk], meta_dict, header_mapping)
    process_catalog(sourcetype="StellarBinaryWDWD", input_data=data_path, input_metadata=meta_path,
                    input_header=header_path, output=f"chunk{i}.hdf5", randomstate=(SEED, i))
    files.append(f"chunk{i}_mojito-heavy.hdf5")
merge_hdf5(files, output="catalog_mojito-heavy.hdf5")   # RandomSeed = 43, NumberChunks = n_chunks, RowsPerChunk = N_per_chunk
```

### 5. HDF5 Output Structure

Each generated `.hdf5` file has the following structure with two groups:

|-- Binaries

    - A dataset per column (e.g., PrimaryMassSourceFrame, LuminosityDistance).  
    - Attributes on each dataset indicating its unit (Astropy format, '' for dimensionless; string columns such as `ID` or `PopulationFlag` have no unit). Every column has the unit given in `define.py`.  

|-- Metadata

    - Metadata dict with fields such as Version, Date, Owners, Description, Waveform, etc., and the random-sampling
      entries `RandomSeed`, `NumberChunks` and `RowsPerChunk` (`ChunkIndex` in a single chunk).

A README file is also generated alongside the HDF5 file, summarizing its contents and metadata.

### 6. Notes

- Ensure that each column has units in square brackets next to the variable name (e.g. PrimaryMassSourceFrame[Msun]) either: 
    - in the column headers (if input file is csv)
    - in the input_header file (in all the cases where the variable names are different from those prescribed here or there is no header or the input file has hdf5 format) 
- Detail the metadata fields in input metadata file to reflect your catalog's information. The `Description` field can span multiple lines and must be delimited by double quotes "".

------------------------------------------------------------------------------------
------------------------------------------------------------------------------------
------------------------------------------------------------------------------------
# Dataset Columns Specification

<!-- This section is generated from define.py by update_readme_schema.py: do not edit it by hand. -->

Below you can find the required and optional columns for different source types in the dataset.
Each column is associated with a physical **unit**, and can be a required column or an optional column.
In this second case, if a dataset for a certain quantity is not provided and a **sampling method** and a **range** are defined, the values are drawn randomly:
- `uniform`: value drawn uniformly in the range;
- `cos_uniform`: value = arccos(x), x uniform in the range: polar angles in [0, π] of an isotropic orientation (e.g. `InclinationAngle`);
- `sin_uniform`: value = arcsin(x), x uniform in the range: latitudes in [-π/2, π/2] of an isotropic sky position (e.g. `Declination`).

`allowed` is the range of valid values (`define.BOUNDS`): input values outside it (in the unit of the column, after unit conversion) raise an error. Angles are not wrapped: e.g. longitudes in [-π, π] must be converted to [0, 2π] before.

Note on sky coordinates: both Ecliptic (Mean) and Equatorial coordinates are supported. You can provide either one of them, and the missing one will be computed automatically from the one provided. Ecliptic coordinates (unless otherwise specified) are referred to the Mean Ecliptic of J2000.0 by default (see https://docs.astropy.org/en/stable/api/astropy.coordinates.BarycentricMeanEcliptic.html#astropy.coordinates.BarycentricMeanEcliptic).

## MBHB (Massive Black Hole Binary)

**Required Columns**
- `PrimaryMassSourceFrame` (unit: Msun, allowed: (0, ∞))  
- `SecondaryMassSourceFrame` (unit: Msun, allowed: (0, ∞))  
- `PrimarySpinParameter` (unit: –, allowed: [0, 1])  
- `SecondarySpinParameter` (unit: –, allowed: [0, 1])  
- `OrbitalFrequencySourceFrame` (unit: Hz, allowed: (0, ∞))  
- `LuminosityDistance` (unit: Mpc, allowed: (0, ∞))  

**Optional Columns**
- `ChirpMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `TotalMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `PrimaryMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `SecondaryMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `MassRatio` (unit: –, allowed: (0, ∞))  
- `MassRatioBig` (unit: –, allowed: (0, ∞))  
- `OrbitalFrequencySSBFrame` (unit: Hz, allowed: (0, ∞))  
- `OrbitalFrequencyDerivativeSourceFrame` (unit: Hz²)  
- `GW22FrequencySourceFrame` (unit: Hz, allowed: (0, ∞))  
- `GW22FrequencySSBFrame` (unit: Hz, allowed: (0, ∞))  
- `Redshift` (unit: –, allowed: [0, ∞))  
- `Eccentricity` (unit: –, allowed: [0, 1))  
- `PolarAnglePrimarySpin` (unit: rad, allowed: [0, π])  
- `PolarAngleSecondarySpin` (unit: rad, allowed: [0, π])  
- `AzimuthalAnglePrimarySpin` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `AzimuthalAngleSecondarySpin` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `PrimarySpinCompX` (unit: –, allowed: [-1, 1])  
- `PrimarySpinCompY` (unit: –, allowed: [-1, 1])  
- `PrimarySpinCompZ` (unit: –, allowed: [-1, 1])  
- `SecondarySpinCompX` (unit: –, allowed: [-1, 1])  
- `SecondarySpinCompY` (unit: –, allowed: [-1, 1])  
- `SecondarySpinCompZ` (unit: –, allowed: [-1, 1])  
- `PhaseReferenceSourceFrame` (unit: rad, allowed: [0, 2π])  
- `EclipticLongitude` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `EclipticLatitude` (unit: rad, allowed: [-π/2, π/2], sampling: sin_uniform, range: [-1, 1])  
- `RightAscension` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `Declination` (unit: rad, allowed: [-π/2, π/2], sampling: sin_uniform, range: [-1, 1])  
- `InclinationAngle` (unit: rad, allowed: [0, π], sampling: cos_uniform, range: [-1, 1])  
- `PolarisationAngle` (unit: rad, allowed: [0, π], sampling: uniform, range: [0, π])  
- `MeanAnomaly` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `OrbitalPhase` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `TimeCoalescenceSSBFrame` (unit: s)  
- `TimeCoalescenceSourceFrame` (unit: s)  
- `TimeCoalescencePetersSSBFrame` (unit: s, allowed: (0, ∞))  
- `TimeCoalescencePetersSourceFrame` (unit: s, allowed: (0, ∞))  
- `TimeCoalescencePhenomTPHMSSBFrame` (unit: s)  
- `TimeCoalescenceSEOBNRv5PHMSSBFrame` (unit: s)  
- `EstimatedSNR` (unit: –, allowed: [0, ∞))  
- `TimeReferenceSSBFrame` (unit: s)  
- `ID` (unit: –)  
- `PopulationFlag` (unit: –)  

---

## EMRI (Extreme mass-ratio inspirals)

**Required Columns**
- `PrimaryMassSourceFrame` (unit: Msun, allowed: (0, ∞))  
- `SecondaryMassSourceFrame` (unit: Msun, allowed: (0, ∞))  
- `PrimarySpinParameter` (unit: –, allowed: [0, 1])  
- `InclinationAngle` (unit: rad, allowed: [0, π])  
- `SemiLatusRectum` (unit: –, allowed: (0, ∞))  
- `LuminosityDistance` (unit: Mpc, allowed: (0, ∞))  
- `Eccentricity` (unit: –, allowed: [0, 1))  

**Optional Columns**
- `ChirpMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `TotalMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `PrimaryMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `SecondaryMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `MassRatio` (unit: –, allowed: (0, ∞))  
- `MassRatioBig` (unit: –, allowed: (0, ∞))  
- `Redshift` (unit: –, allowed: [0, ∞))  
- `RadialPhase` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `AzimuthalPhase` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `PolarPhase` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `PolarAnglePrimarySpin` (unit: rad, allowed: [0, π], sampling: cos_uniform, range: [-1, 1])  
- `AzimuthalAnglePrimarySpin` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `EclipticLongitude` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `EclipticLatitude` (unit: rad, allowed: [-π/2, π/2], sampling: sin_uniform, range: [-1, 1])  
- `RightAscension` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `Declination` (unit: rad, allowed: [-π/2, π/2], sampling: sin_uniform, range: [-1, 1])  
- `TimeCoalescenceSSBFrame` (unit: s)  
- `TimeCoalescenceSourceFrame` (unit: s)  
- `TimeCoalescencePetersSSBFrame` (unit: s, allowed: (0, ∞))  
- `TimeCoalescencePetersSourceFrame` (unit: s, allowed: (0, ∞))  
- `EstimatedSNR` (unit: –, allowed: [0, ∞))  
- `TimeReferenceSSBFrame` (unit: s)  
- `ID` (unit: –)  
- `PopulationFlag` (unit: –)  

---

## StellarBinaryBHBH

**Required Columns**
- `PrimaryMassSourceFrame` (unit: Msun, allowed: (0, ∞))  
- `SecondaryMassSourceFrame` (unit: Msun, allowed: (0, ∞))  
- `PrimarySpinParameter` (unit: –, allowed: [0, 1])  
- `SecondarySpinParameter` (unit: –, allowed: [0, 1])  
- `OrbitalFrequencySourceFrame` (unit: Hz, allowed: (0, ∞))  
- `LuminosityDistance` (unit: Mpc, allowed: (0, ∞))  

**Optional Columns**
- `ChirpMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `TotalMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `PrimaryMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `SecondaryMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `MassRatio` (unit: –, allowed: (0, ∞))  
- `MassRatioBig` (unit: –, allowed: (0, ∞))  
- `GW22FrequencySourceFrame` (unit: Hz, allowed: (0, ∞))  
- `GW22FrequencySSBFrame` (unit: Hz, allowed: (0, ∞))  
- `OrbitalFrequencySSBFrame` (unit: Hz, allowed: (0, ∞))  
- `Redshift` (unit: –, allowed: [0, ∞))  
- `Eccentricity` (unit: –, allowed: [0, 1))  
- `PolarAnglePrimarySpin` (unit: rad, allowed: [0, π])  
- `PolarAngleSecondarySpin` (unit: rad, allowed: [0, π])  
- `AzimuthalAnglePrimarySpin` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `AzimuthalAngleSecondarySpin` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `PrimarySpinCompX` (unit: –, allowed: [-1, 1])  
- `PrimarySpinCompY` (unit: –, allowed: [-1, 1])  
- `PrimarySpinCompZ` (unit: –, allowed: [-1, 1])  
- `SecondarySpinCompX` (unit: –, allowed: [-1, 1])  
- `SecondarySpinCompY` (unit: –, allowed: [-1, 1])  
- `SecondarySpinCompZ` (unit: –, allowed: [-1, 1])  
- `EclipticLongitude` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `EclipticLatitude` (unit: rad, allowed: [-π/2, π/2], sampling: sin_uniform, range: [-1, 1])  
- `RightAscension` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `Declination` (unit: rad, allowed: [-π/2, π/2], sampling: sin_uniform, range: [-1, 1])  
- `GalactocentricX` (unit: kpc)  
- `GalactocentricY` (unit: kpc)  
- `GalactocentricZ` (unit: kpc)  
- `InclinationAngle` (unit: rad, allowed: [0, π], sampling: cos_uniform, range: [-1, 1])  
- `PolarisationAngle` (unit: rad, allowed: [0, π], sampling: uniform, range: [0, π])  
- `MeanAnomaly` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `OrbitalPhase` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `TimeCoalescenceSSBFrame` (unit: s)  
- `TimeCoalescenceSourceFrame` (unit: s)  
- `TimeCoalescencePetersSSBFrame` (unit: s, allowed: (0, ∞))  
- `TimeCoalescencePetersSourceFrame` (unit: s, allowed: (0, ∞))  
- `EstimatedSNR` (unit: –, allowed: [0, ∞))  
- `TimeReferenceSSBFrame` (unit: s)  
- `ID` (unit: –)  
- `PopulationFlag` (unit: –)  

---

## StellarBinaryBHNS

**Required Columns**
- `PrimaryMassSourceFrame` (unit: Msun, allowed: (0, ∞))  
- `SecondaryMassSourceFrame` (unit: Msun, allowed: (0, ∞))  
- `PrimarySpinParameter` (unit: –, allowed: [0, 1])  
- `OrbitalFrequencySourceFrame` (unit: Hz, allowed: (0, ∞))  
- `LuminosityDistance` (unit: Mpc, allowed: (0, ∞))  

**Optional Columns**
- `ChirpMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `TotalMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `PrimaryMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `SecondaryMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `MassRatio` (unit: –, allowed: (0, ∞))  
- `MassRatioBig` (unit: –, allowed: (0, ∞))  
- `GW22FrequencySourceFrame` (unit: Hz, allowed: (0, ∞))  
- `GW22FrequencySSBFrame` (unit: Hz, allowed: (0, ∞))  
- `OrbitalFrequencySSBFrame` (unit: Hz, allowed: (0, ∞))  
- `Redshift` (unit: –, allowed: [0, ∞))  
- `Eccentricity` (unit: –, allowed: [0, 1))  
- `PolarAnglePrimarySpin` (unit: rad, allowed: [0, π])  
- `AzimuthalAnglePrimarySpin` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `PrimarySpinCompX` (unit: –, allowed: [-1, 1])  
- `PrimarySpinCompY` (unit: –, allowed: [-1, 1])  
- `PrimarySpinCompZ` (unit: –, allowed: [-1, 1])  
- `EclipticLongitude` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `EclipticLatitude` (unit: rad, allowed: [-π/2, π/2], sampling: sin_uniform, range: [-1, 1])  
- `RightAscension` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `Declination` (unit: rad, allowed: [-π/2, π/2], sampling: sin_uniform, range: [-1, 1])  
- `GalactocentricX` (unit: kpc)  
- `GalactocentricY` (unit: kpc)  
- `GalactocentricZ` (unit: kpc)  
- `InclinationAngle` (unit: rad, allowed: [0, π], sampling: cos_uniform, range: [-1, 1])  
- `PolarisationAngle` (unit: rad, allowed: [0, π], sampling: uniform, range: [0, π])  
- `MeanAnomaly` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `OrbitalPhase` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `TimeCoalescenceSSBFrame` (unit: s)  
- `TimeCoalescenceSourceFrame` (unit: s)  
- `TimeCoalescencePetersSSBFrame` (unit: s, allowed: (0, ∞))  
- `TimeCoalescencePetersSourceFrame` (unit: s, allowed: (0, ∞))  
- `EstimatedSNR` (unit: –, allowed: [0, ∞))  
- `TimeReferenceSSBFrame` (unit: s)  
- `ID` (unit: –)  
- `PopulationFlag` (unit: –)  

---

## StellarBinaryNSWD

**Required Columns**
- `PrimaryMassSourceFrame` (unit: Msun, allowed: (0, ∞))  
- `SecondaryMassSourceFrame` (unit: Msun, allowed: (0, ∞))  
- `OrbitalFrequencySourceFrame` (unit: Hz, allowed: (0, ∞))  
- `LuminosityDistance` (unit: Mpc, allowed: (0, ∞))  

**Optional Columns**
- `ChirpMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `TotalMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `PrimaryMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `SecondaryMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `MassRatio` (unit: –, allowed: (0, ∞))  
- `MassRatioBig` (unit: –, allowed: (0, ∞))  
- `GW22FrequencySourceFrame` (unit: Hz, allowed: (0, ∞))  
- `GW22FrequencySSBFrame` (unit: Hz, allowed: (0, ∞))  
- `OrbitalFrequencySSBFrame` (unit: Hz, allowed: (0, ∞))  
- `Redshift` (unit: –, allowed: [0, ∞))  
- `Eccentricity` (unit: –, allowed: [0, 1))  
- `EclipticLongitude` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `EclipticLatitude` (unit: rad, allowed: [-π/2, π/2], sampling: sin_uniform, range: [-1, 1])  
- `RightAscension` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `Declination` (unit: rad, allowed: [-π/2, π/2], sampling: sin_uniform, range: [-1, 1])  
- `GalactocentricX` (unit: kpc)  
- `GalactocentricY` (unit: kpc)  
- `GalactocentricZ` (unit: kpc)  
- `InclinationAngle` (unit: rad, allowed: [0, π], sampling: cos_uniform, range: [-1, 1])  
- `PolarisationAngle` (unit: rad, allowed: [0, π], sampling: uniform, range: [0, π])  
- `MeanAnomaly` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `OrbitalPhase` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `TimeCoalescenceSSBFrame` (unit: s)  
- `TimeCoalescenceSourceFrame` (unit: s)  
- `TimeCoalescencePetersSSBFrame` (unit: s, allowed: (0, ∞))  
- `TimeCoalescencePetersSourceFrame` (unit: s, allowed: (0, ∞))  
- `EstimatedSNR` (unit: –, allowed: [0, ∞))  
- `TimeReferenceSSBFrame` (unit: s)  
- `ID` (unit: –)  
- `PopulationFlag` (unit: –)  

---

## StellarBinaryNSNS

**Required Columns**
- `PrimaryMassSourceFrame` (unit: Msun, allowed: (0, ∞))  
- `SecondaryMassSourceFrame` (unit: Msun, allowed: (0, ∞))  
- `OrbitalFrequencySourceFrame` (unit: Hz, allowed: (0, ∞))  
- `LuminosityDistance` (unit: Mpc, allowed: (0, ∞))  

**Optional Columns**
- `ChirpMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `TotalMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `PrimaryMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `SecondaryMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `MassRatio` (unit: –, allowed: (0, ∞))  
- `MassRatioBig` (unit: –, allowed: (0, ∞))  
- `GW22FrequencySourceFrame` (unit: Hz, allowed: (0, ∞))  
- `GW22FrequencySSBFrame` (unit: Hz, allowed: (0, ∞))  
- `OrbitalFrequencySSBFrame` (unit: Hz, allowed: (0, ∞))  
- `Redshift` (unit: –, allowed: [0, ∞))  
- `Eccentricity` (unit: –, allowed: [0, 1))  
- `EclipticLongitude` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `EclipticLatitude` (unit: rad, allowed: [-π/2, π/2], sampling: sin_uniform, range: [-1, 1])  
- `RightAscension` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `Declination` (unit: rad, allowed: [-π/2, π/2], sampling: sin_uniform, range: [-1, 1])  
- `GalactocentricX` (unit: kpc)  
- `GalactocentricY` (unit: kpc)  
- `GalactocentricZ` (unit: kpc)  
- `InclinationAngle` (unit: rad, allowed: [0, π], sampling: cos_uniform, range: [-1, 1])  
- `PolarisationAngle` (unit: rad, allowed: [0, π], sampling: uniform, range: [0, π])  
- `MeanAnomaly` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `OrbitalPhase` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `TimeCoalescenceSSBFrame` (unit: s)  
- `TimeCoalescenceSourceFrame` (unit: s)  
- `TimeCoalescencePetersSSBFrame` (unit: s, allowed: (0, ∞))  
- `TimeCoalescencePetersSourceFrame` (unit: s, allowed: (0, ∞))  
- `EstimatedSNR` (unit: –, allowed: [0, ∞))  
- `TimeReferenceSSBFrame` (unit: s)  
- `ID` (unit: –)  
- `PopulationFlag` (unit: –)  

---

## StellarBinaryWDWD

**Required Columns**
- `GW22FrequencySourceFrame` (unit: Hz, allowed: (0, ∞))  
- `GW22FrequencyDerivativeSourceFrame` (unit: Hz²)  

**Optional Columns**
- `Amplitude` (unit: –, allowed: (0, ∞))  
- `ChirpMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `TotalMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `MassRatio` (unit: –, allowed: (0, ∞))  
- `MassRatioBig` (unit: –, allowed: (0, ∞))  
- `GW22FrequencySSBFrame` (unit: Hz, allowed: (0, ∞))  
- `OrbitalFrequencySourceFrame` (unit: Hz, allowed: (0, ∞))  
- `OrbitalFrequencyDerivativeSourceFrame` (unit: Hz²)  
- `OrbitalFrequencySSBFrame` (unit: Hz, allowed: (0, ∞))  
- `OrbitalFrequencyDerivativeSSBFrame` (unit: Hz²)  
- `PrimaryMassSourceFrame` (unit: Msun, allowed: (0, ∞))  
- `SecondaryMassSourceFrame` (unit: Msun, allowed: (0, ∞))  
- `PrimaryMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `SecondaryMassSSBFrame` (unit: Msun, allowed: (0, ∞))  
- `LuminosityDistance` (unit: Mpc, allowed: (0, ∞))  
- `Redshift` (unit: –, allowed: [0, ∞))  
- `Eccentricity` (unit: –, allowed: [0, 1))  
- `EclipticLongitude` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `EclipticLatitude` (unit: rad, allowed: [-π/2, π/2], sampling: sin_uniform, range: [-1, 1])  
- `RightAscension` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `Declination` (unit: rad, allowed: [-π/2, π/2], sampling: sin_uniform, range: [-1, 1])  
- `GalactocentricX` (unit: kpc)  
- `GalactocentricY` (unit: kpc)  
- `GalactocentricZ` (unit: kpc)  
- `InclinationAngle` (unit: rad, allowed: [0, π], sampling: cos_uniform, range: [-1, 1])  
- `PolarisationAngle` (unit: rad, allowed: [0, π], sampling: uniform, range: [0, π])  
- `MeanAnomaly` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `OrbitalPhase` (unit: rad, allowed: [0, 2π], sampling: uniform, range: [0, 2π])  
- `TimeCoalescenceSSBFrame` (unit: s)  
- `TimeCoalescenceSourceFrame` (unit: s)  
- `TimeCoalescencePetersSSBFrame` (unit: s, allowed: (0, ∞))  
- `TimeCoalescencePetersSourceFrame` (unit: s, allowed: (0, ∞))  
- `EstimatedSNR` (unit: –, allowed: [0, ∞))  
- `TimeReferenceSSBFrame` (unit: s)  
- `ID` (unit: –)  
- `PopulationFlag` (unit: –)
