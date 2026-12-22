import warnings
import pandas as pd
import seaborn as sns
import h5py
import matplotlib.pyplot as plt
import numpy as np
import math
import re
import textwrap
import numbers
import zlib
import csv
import os
import io
import json
import sys

from datetime import datetime, timezone

from astropy.io import ascii
from astropy import constants as const
from astropy.table import QTable
from astropy import units as u
from astropy.cosmology import Planck15
from astropy.coordinates import SkyCoord, BarycentricMeanEcliptic, GeocentricTrueEcliptic, Galactocentric
from astropy.coordinates import galactocentric_frame_defaults
_ = galactocentric_frame_defaults.set('v4.0') # use latest definition of Galactocentric frame, specifically the Sun distance of 8.122 kpc from GC

from scipy.integrate import quad
from scipy.interpolate import UnivariateSpline as sp # sp(x,y,s=0,k=3,ext=2)

from lisaconstants import LISA_EPOCH_TCB
from lisaconstants import GM_SUN as GM_SUN_SI
from lisaconstants import C as C_SI

import define as d

########################################################################################################
# Global verbosity flag
VERBOSE = False
# Function to set VERBOSE to True
def set_verbose_true() -> None:
    set_verbose(True)

def set_verbose(flag: bool) -> None:
    """Set the verbosity of the module (process_catalog calls it with its `verbose` argument)."""
    global VERBOSE
    VERBOSE = bool(flag)

# Global constants flag
USE_ASTROPY_CONSTANTS = False
########################################################################################################
# fast inversion of dL-z relation
z_grid = np.concatenate( (np.logspace(-10, -2, 20001,endpoint=False),np.linspace(0.01,100,50001)) )  # Adjust max z based on your needs
dL_grid = Planck15.luminosity_distance(z_grid).to(u.Mpc).value  # d_L in Mpc

dL_to_z_interp = sp(dL_grid, z_grid, s=0, k=3, ext=2)

########################################################################################################
def load_user_data(
    file_path: str, 
    file_metadata: str, 
    source_type: str,
    file_path_astro: str = None,
) -> tuple[QTable, dict, QTable | None]:
    """
    Load user data and extract units and metadata.

    Args:
        file_path (str): Path to the input data file.
        file_metadata (str): Path to the metadata file.
        source_type (str): Type of the source.
        file_path_astro (str, optional): Path to an additional astrophysical data file.
            If provided, it is loaded as-is (no unit/column validation) and returned
            as a third element. The file must have the same number of rows as file_path.

    Returns:
        QTable: Loaded data as an astropy QTable.
        dict: Metadata dictionary.
        QTable or None: Raw astro data (if file_path_astro was provided), else None.
    """
    ##########################################################################################
    # read the data file
    table = read_data_file(file_path)
    # check if data is empty
    if not table:
        raise ValueError(f"Input data is empty. Please check the file {file_path}.")

    ##########################################################################################
    # Create dictionary with metadata
    metadata = parse_metadata_file(file_metadata)

    ##########################################################################################
    # Optionally read the astro data file (no validation applied)
    astro_table = None
    if file_path_astro is not None:
        astro_table = read_data_file(file_path_astro)
        if not astro_table:
            raise ValueError(f"Astro input data is empty. Please check the file {file_path_astro}.")
        print("Setting units for additional astro columns using info in the column names...")
        extract_units(astro_table)  # Extract units but do not validate or standardize

    return table, metadata, astro_table

########################################################################################################
def standardize_data(
    data: QTable, 
    user_metadata: dict, 
    source_type: str, 
    file_header: str = None
) -> tuple[QTable, dict]:
    """
    Standardizes input data in QTable format to ensure it matches the required format.
    
    Args:
        data (QTable): Input data to be standardized
        user_metadata (dict): metadata for the HDF5 file with info about catalog content
        source_type (str): Type of the source
        file_header (str, optional): Path to the header file if needed

    Returns:
        QTable: Standardized data with required columns and proper units
        dict: metadata for the HDF5 file with info about catalog content.
    """

    ##########################################################################################
    P1 = d.COLUMNS[source_type]["REQUIRED_COLUMNS"]
    P2 = d.COLUMNS[source_type]["OPTIONAL_COLUMNS"]

    ################################################################
    # check if column headers exist and are valid
    headers_expected_keys = list(P1.keys()) + list(P2.keys())

    default_header = len(data.colnames) > 0 and all(re.fullmatch(r"col\d+", c) for c in data.colnames)  # no header line in the file

    # --- Case 1: no header file, column names already "CanonicalName[unit]" ---
    if not file_header:
        problems = []
        for col in data.colnames:
            match = re.match(r"^(\w+)\[(.*)\]$", col)
            if not match:
                problems.append(f"'{col}' does not follow the format 'Key[unit]'")
            elif match.group(1) not in headers_expected_keys:
                problems.append(f"'{match.group(1)}' is not a {source_type} column in define.py")
        if default_header or problems:
            raise ValueError(
                "Column names in the input data are not 'CanonicalName[unit]' "
                + ("(the file has no header line)" if default_header else "; ".join(problems))
                + ". Please provide a header file mapping canonical names to input columns, e.g. "
                "'PrimaryMassSourceFrame: m1[Msun]'."
            )

    # --- Case 2/3: header file maps canonical names to input columns (with units) ---
    else:
        if not os.path.isfile(file_header):
            raise ValueError(f"Header file {file_header} not found.")
        header = parse_header_file(file_header, source_type)  # validates the canonical keys

        mapped = QTable()
        used = set()
        for key, val in header.items():
            match = re.match(r"^(.+?)\s*\[(.*)\]$", val)
            if not match:
                raise ValueError(f"Header file entry '{key}: {val}' does not follow the format 'column[unit]'")
            src, unit = match.group(1).strip(), match.group(2)
            # the input column can be named 'src' or already 'src[unit]'
            for candidate in (val, f"{src}[{unit}]", src):
                if candidate in data.colnames:
                    break
            else:
                raise ValueError(
                    f"Header file maps '{key}' to column '{src}', which is not in the input data. "
                    f"Available columns: {data.colnames}"
                )
            if VERBOSE:
                print(f"Header mapping: '{candidate}' -> '{key}[{unit}]'")
            mapped[f"{key}[{unit}]"] = data[candidate].copy()
            used.add(candidate)

        unused = [c for c in data.colnames if c not in used]
        if unused:
            warnings.warn(f"Columns of the input data not in the header file are ignored: {unused}")
        data = mapped

    ################################################################
    # Extract units from column headers, expected format "Key[unit]"
    extract_units(data)

    ##################################################################
    # Standardize units
    standardized_data = _standardize_data_units(data, source_type)

    return standardized_data, user_metadata

#################################
def _standardize_data_units(
    data: QTable, 
    source_type: str, 
) -> QTable:
    """
    Standardizes input data in QTable format to ensure it matches the required format for units.
    Args:
        data (QTable): Input data table to standardize
        source_type (str): The type of source for the data
    Returns:
        QTable: The standardized data table
    """

    # create a new QTable to store standardized data
    standardized_data = QTable()

    P = d.COLUMNS[source_type]
    for column_type in P.keys():
        for column in P[column_type].keys():
            if column not in data.colnames:
                continue

            if VERBOSE:
                print(f"Processing units of {column_type} column '{column}'")

            expected_unit = P[column_type][column]["unit"]

            is_text = getattr(data[column], "dtype", np.asarray(data[column]).dtype).kind in ("U", "S", "O")
            if is_text and column not in d.TEXT_COLUMNS:
                raise ValueError(f"Column '{column}' contains text, but it must contain numbers "
                                 f"(unit '{P[column_type][column]['unit']}'). Check the input file.")
            if not isinstance(data[column], u.Quantity) and not is_text:
                raise ValueError(f"Column '{column}' must be a Quantity with units or a string.")

            actual_unit = data[column].unit    
            if actual_unit is None and is_text:
                actual_unit = u.Unit("")  # dimensionless for string columns
            if actual_unit != expected_unit:
                if VERBOSE:
                    print(f"Column '{column}' has units '{actual_unit}', expected '{expected_unit}'. Attempting conversion...")
                try:
                    data[column] = data[column].to(expected_unit)
                    print(f"Column '{column}' has {actual_unit} units. Converted to '{expected_unit}'.")
                except ValueError:
                    raise ValueError(f"Column '{column}' has incorrect units. "
                                f"Expected: '{expected_unit}', Got: '{actual_unit}'")
            else:
                if VERBOSE:
                    print(f"Column '{column}' already has the expected units '{expected_unit}'.")

            col_data = data[column].filled(np.nan) if hasattr(data[column], 'filled') else data[column]
            standardized_data[column] = col_data

            if VERBOSE:
                print(f"Column '{column}' -> '{standardized_data[column]}'.")

    return standardized_data


########################################################################################################
# Validation and completion of the catalogue
#
# validate_and_complete_data runs in stages:
#   1. metadata checks
#   2. input checks: numeric columns with units, finite values, allowed ranges (define.BOUNDS), unique IDs
#   3. required columns (or the inputs they can be derived from)
#   4. redundant inputs must agree (frames, GW22 = 2 x orbital frequency for circular orbits, masses, ...)
#   5. completion: frequencies, masses, sky position, spins, sampled angles, phases, times, mass ratios
#   6. output checks: required columns, units, allowed ranges
########################################################################################################
def _schema(source_type: str) -> dict:
    return {**d.COLUMNS[source_type]["REQUIRED_COLUMNS"], **d.COLUMNS[source_type]["OPTIONAL_COLUMNS"]}


def _eccentricity_is_zero_or_absent(data):
    """Checks if 'Eccentricity' is absent or all its values are 0."""
    if "Eccentricity" not in data.colnames:
        return True
    return bool(np.all(np.asarray(data["Eccentricity"]) == 0))


def _values(data: QTable, col: str, source_type: str) -> np.ndarray:
    """Values of a column as floats in its define.py unit."""
    return np.asarray(data[col].to_value(u.Unit(_schema(source_type)[col]["unit"])), dtype=float)


def _interval(bounds) -> str:
    lo, hi, lo_open, hi_open = bounds
    fmt = lambda x: "inf" if np.isinf(x) else f"{x:.6g}"
    return f"{'(' if lo_open else '['}{fmt(lo)}, {fmt(hi)}{')' if hi_open else ']'}"


def _check_bounds(col: str, values: np.ndarray, unit, what: str = "Column") -> np.ndarray:
    """Raise if values are outside define.BOUNDS[col]; values within rounding of a closed bound are clipped."""
    lo, hi, lo_open, hi_open = d.BOUNDS[col]
    tol = 1e-12 * max([1.0] + [abs(x) for x in (lo, hi) if np.isfinite(x)])
    below = values <= lo if lo_open else values < lo - tol
    above = values >= hi if hi_open else values > hi + tol
    bad = below | above
    if bad.any():
        rows = np.flatnonzero(bad)
        raise ValueError(
            f"{what} '{col}' has {bad.sum()} values outside the allowed range {_interval(d.BOUNDS[col])} {unit} "
            f"(e.g. row {rows[0]}: {values[rows[0]]:.10g})."
            + (" Angles are not wrapped: convert them to this range." if str(unit) == "rad" else "")
        )
    lo_c = -np.inf if lo_open else lo
    hi_c = np.inf if hi_open else hi
    return np.clip(values, lo_c, hi_c)


def _check_input_values(data: QTable, source_type: str) -> None:
    """Columns defined for the source type, numeric with compatible units, finite, in range; unique IDs."""
    spec = _schema(source_type)
    if len(data) == 0:
        raise ValueError("The input data has no rows.")
    unknown = [c for c in data.colnames if c not in spec]
    if unknown:
        raise ValueError(f"Columns not defined for {source_type} in define.py: {unknown}")

    for col in data.colnames:
        values = data[col]
        dtype = getattr(values, "dtype", np.asarray(values).dtype)
        expected = u.Unit(spec[col]["unit"])
        if dtype.kind in ("U", "S", "O"):
            if col not in d.TEXT_COLUMNS:
                raise ValueError(f"Column '{col}' contains text, but it must contain numbers (unit '{expected}').")
            continue
        if not isinstance(values, u.Quantity):
            if expected != u.dimensionless_unscaled:
                raise ValueError(f"Column '{col}' has no unit, expected '{expected}'.")
            values = u.Quantity(np.asarray(values), u.dimensionless_unscaled, dtype=np.asarray(values).dtype)
            data[col] = values
        try:
            v = values.to_value(expected)
        except u.UnitConversionError:
            raise ValueError(f"Column '{col}' has unit '{values.unit}', which cannot be converted to '{expected}'.")
        if str(values.unit) != str(expected):
            data[col] = values.to(expected)
        bad = ~np.isfinite(v)
        if bad.any():
            raise ValueError(f"Column '{col}' has {bad.sum()} missing or non-finite values "
                             f"(rows {np.flatnonzero(bad)[:5].tolist()}{'...' if bad.sum() > 5 else ''}).")
        if col in d.TEXT_COLUMNS:
            continue
        clipped = _check_bounds(col, np.asarray(v, dtype=float), expected)
        if np.any(clipped != v):
            data[col] = clipped * expected

    if "ID" in data.colnames:
        ids = np.asarray(data["ID"])
        uniq, counts = np.unique(ids, return_counts=True)
        if np.any(counts > 1):
            raise ValueError(f"Column 'ID' must identify each binary: {np.sum(counts > 1)} repeated values "
                             f"(e.g. {uniq[counts > 1][:5].tolist()}).")

    # spin components: all three, or only Z (aligned spins); |S| <= 1
    for body in ("Primary", "Secondary"):
        comps = [f"{body}SpinComp{x}" for x in "XYZ"]
        present = [c in data.colnames for c in comps]
        if (present[0] or present[1]) and not all(present):
            raise ValueError(f"Spin components of the {body.lower()}: give {comps} or only {comps[2]} "
                             f"(aligned spins), got {[c for c, p in zip(comps, present) if p]}.")
        if all(present):
            mag = np.sqrt(sum(_values(data, c, source_type) ** 2 for c in comps))
            if np.any(mag > 1 + d.SPIN_ATOL):
                i = int(np.argmax(mag))
                raise ValueError(f"Spin of the {body.lower()} has magnitude > 1 (row {i}: |S| = {mag[i]:.10g}).")


def _agree(label_a, a, label_b, b, rows, what, rtol=None, atol=0.0):
    """Raise if a and b differ (relative tolerance rtol, absolute atol) on the selected rows."""
    rtol = d.CONSISTENCY_RTOL if rtol is None else rtol
    rows = np.asarray(rows, dtype=bool)
    if not rows.any():
        return
    diff = np.abs(a - b) > rtol * np.maximum(np.abs(a), np.abs(b)) + atol
    diff &= rows
    if diff.any():
        i = int(np.flatnonzero(diff)[0])
        raise ValueError(
            f"Inconsistent input ({what}): {label_a} and {label_b} disagree in {diff.sum()} rows "
            f"(e.g. row {i}: {a[i]:.10g} vs {b[i]:.10g}; tolerance rtol={rtol:g}, atol={atol:g}). "
            "Give only one of them, or make them consistent."
        )


def _angle_difference(a, b):
    """Absolute difference of two angles modulo 2 pi, in [0, pi]."""
    diff = np.mod(a - b, 2 * np.pi)
    return np.minimum(diff, 2 * np.pi - diff)


def _sky_separation(lon1, lat1, lon2, lat2):
    """Angular separation (haversine), all in rad."""
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def _check_sky_agree(label_a, lon_a, lat_a, label_b, lon_b, lat_b, note=""):
    sep = _sky_separation(lon_a, lat_a, lon_b, lat_b)
    bad = sep > d.ANGLE_ATOL
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"Inconsistent input (sky position): {label_a} and {label_b} differ by up to {sep.max():.3g} rad "
            f"in {bad.sum()} rows (e.g. row {i}; tolerance {d.ANGLE_ATOL:g} rad). {note}"
            "Give only one of them, or make them consistent."
        )


def _z_from_dL(dL_Mpc: np.ndarray) -> np.ndarray:
    """Redshift from the luminosity distance (Planck15), with a clear error outside the tabulated range."""
    lo, hi = dL_grid[0], dL_grid[-1]
    bad = (dL_Mpc < lo) | (dL_Mpc > hi)
    if np.any(bad):
        raise ValueError(f"LuminosityDistance outside the range supported for the redshift conversion "
                         f"[{lo:.3g}, {hi:.3g}] Mpc (e.g. {dL_Mpc[bad][0]:.6g} Mpc).")
    return dL_to_z_interp(dL_Mpc)


##############################################################################################
# Random sampling of missing optional columns
#
# Every sampled column has its own random generator, derived from the seed, the chunk index and the
# column name (numpy SeedSequence: entropy = [seed, chunk], spawn_key = (crc32(column name),)):
# - the values of a column do not depend on which other columns are sampled, or in which order;
# - chunks are numbered from 0: K chunks are 0, 1, ..., K-1;
# - an integer seed is the same as (seed, 0): a catalogue made in one pass equals its chunk 0;
# - (seed, chunk) pairs never collide: chunk 1 of seed 42 is not chunk 0 of seed 43;
# - row i of a column gets the i-th number of that column's stream, so the values follow the row order
#   (and, for a catalogue made in chunks, the chunk size).
# Catalogues of different populations should use different seeds: the source type and the dataset
# name are not part of the key, so two catalogues with the same seed share the same streams.
# The seed and the chunks are stored in the metadata (RandomSeed, NumberChunks, RowsPerChunk, ChunkIndex).
RANDOMSTATE_HELP = (
    "randomstate must be a non-negative integer seed, or a pair (seed, chunk) with chunk = 0, 1, ..., K-1 "
    "the index of the chunk when a big catalogue is made in K chunks (an integer seed is the same as (seed, 0))."
)


RANDOM_METADATA = ('RandomSeed', 'NumberChunks', 'RowsPerChunk', 'ChunkIndex')


def parse_randomstate(randomstate) -> tuple[int, int | None]:
    """Return (seed, chunk) from an integer seed or a (seed, chunk) pair; chunk is None for an integer seed."""
    def is_int(x):
        return isinstance(x, numbers.Integral) and not isinstance(x, (bool, np.bool_))
    if isinstance(randomstate, (tuple, list, np.ndarray)):
        if len(randomstate) != 2:
            raise ValueError(f"{RANDOMSTATE_HELP} Got {randomstate!r}.")
        seed, chunk = randomstate
        if not is_int(chunk) or chunk < 0:
            raise ValueError(f"{RANDOMSTATE_HELP} Got chunk {chunk!r} (chunks are numbered from 0).")
        chunk = int(chunk)
    else:
        seed, chunk = randomstate, None
    if not is_int(seed) or seed < 0:
        raise ValueError(f"{RANDOMSTATE_HELP} Got seed {seed!r}.")
    return int(seed), chunk


def column_generator(randomstate, column: str) -> np.random.Generator:
    """Random generator of one column, from the seed, the chunk index (0 for an integer seed) and the column name."""
    seed, chunk = parse_randomstate(randomstate)
    key = zlib.crc32(column.encode("utf-8"))  # stable on every machine (Python's hash() is not)
    return np.random.default_rng(np.random.SeedSequence(entropy=[seed, chunk or 0], spawn_key=(key,)))


def _sample_column(column: str, spec_col: dict, n: int, randomstate) -> u.Quantity:
    """Draw n values according to the 'sampling' entry of a define.py column, with the column's own generator."""
    col_range = spec_col["range"]
    samples = column_generator(randomstate, column).uniform(col_range[0], col_range[1], size=n)
    sampling = spec_col["sampling"]
    if sampling == "uniform":
        values = samples
    elif sampling == "cos_uniform":  # polar angles in [0, pi]
        values = np.arccos(samples)
    elif sampling == "sin_uniform":  # latitudes in [-pi/2, pi/2]
        values = np.arcsin(samples)
    else:
        raise ValueError(f"Unknown sampling option '{sampling}' in define.py.")
    return values * u.Unit(spec_col["unit"])


def _masses_derivable(cols) -> bool:
    """Component masses given, or derivable from a total/chirp mass and a mass ratio."""
    has_q = "MassRatio" in cols or "MassRatioBig" in cols
    has_m = "ChirpMassSSBFrame" in cols or "TotalMassSSBFrame" in cols
    both = all(f"{b}MassSourceFrame" in cols or f"{b}MassSSBFrame" in cols for b in ("Primary", "Secondary"))
    return both or (has_q and has_m)


def _spin_bodies(source_type: str) -> list:
    return [b for b in ("Primary", "Secondary") if f"{b}SpinParameter" in _schema(source_type)]


def hubble_flow(value) -> bool:
    """
    Value of the metadata 'HubbleFlow' as a bool: 'yes'/'true' (any case) or True -> True (cosmological sources),
    'no'/'false' or False -> False (local sources, Redshift = 0). Anything else raises a ValueError.
    """
    if isinstance(value, np.ndarray) and value.size == 1:
        value = value.item()
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode("utf-8")
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in d.HUBBLE_FLOW_VALUES:
        return d.HUBBLE_FLOW_VALUES[value.strip().lower()]
    raise ValueError(f"Metadata 'HubbleFlow' must be yes/true or no/false, got {value!r}.")


HUBBLE_FLOW_HELP = (
    "Add 'HubbleFlow' to the metadata: 'yes' for cosmological sources (Redshift > 0, source and SSB frames differ "
    "by the cosmological redshift), 'no' for local sources such as the Milky Way, LMC or Andromeda (Redshift = 0)."
)


def _check_required(data: QTable, source_type: str, in_hubble_flow: bool = True) -> None:
    """Raise if a required column is missing and cannot be derived from the given ones."""
    cols = set(data.colnames)
    circular = _eccentricity_is_zero_or_absent(data)
    galacto = all(f"Galactocentric{x}" in cols for x in "XYZ")
    # the redshift is known (SSB-frame quantities can be converted): given, derivable from a distance, or 0 (local)
    has_redshift = "Redshift" in cols or "LuminosityDistance" in cols or galacto or not in_hubble_flow
    missing = []
    for col in d.COLUMNS[source_type]["REQUIRED_COLUMNS"]:
        if col in cols:
            continue
        derivable = False
        if col == "LuminosityDistance":  # from the redshift only for cosmological sources
            derivable = ("Redshift" in cols and in_hubble_flow) or galacto
        elif col == "OrbitalFrequencySourceFrame":
            derivable = (has_redshift and "OrbitalFrequencySSBFrame" in cols) or (circular and (
                "GW22FrequencySourceFrame" in cols or (has_redshift and "GW22FrequencySSBFrame" in cols)))
        elif col == "GW22FrequencySourceFrame":
            derivable = (has_redshift and "GW22FrequencySSBFrame" in cols) or (circular and (
                "OrbitalFrequencySourceFrame" in cols or (has_redshift and "OrbitalFrequencySSBFrame" in cols)))
        elif col in ("PrimaryMassSourceFrame", "SecondaryMassSourceFrame"):
            derivable = col.replace("Source", "SSB") in cols or _masses_derivable(cols)
        elif col.endswith("SpinParameter"):
            derivable = f"{col[:-len('SpinParameter')]}SpinCompZ" in cols
        elif col == "GW22FrequencyDerivativeSourceFrame":
            derivable = _masses_derivable(cols) or (circular and (
                "OrbitalFrequencyDerivativeSourceFrame" in cols
                or (has_redshift and "OrbitalFrequencyDerivativeSSBFrame" in cols)))
        if derivable:
            warnings.warn(f"{col} will be derived from the other columns.")
        else:
            missing.append(col)
    if missing:
        raise ValueError(f"Missing required columns (they cannot be derived from the input): {missing}")


def _check_redundant_inputs(data: QTable, given: set, source_type: str, circ: np.ndarray) -> None:
    """Redundant input columns must agree. Called once the redshift is known."""
    v = lambda c: _values(data, c, source_type)
    zp1 = 1 + v("Redshift") if "Redshift" in data.colnames else None
    all_rows = np.ones(len(data), dtype=bool)
    if "Redshift" in given or zp1 is None:
        z_note = ""
    elif np.all(zp1 == 1):
        z_note = " (Redshift = 0: HubbleFlow = no)"
    else:
        z_note = " (Redshift from LuminosityDistance with Planck15)"

    def check_group(what, entries):
        entries = [e for e in entries if e is not None]
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                (la, a, ra), (lb, b, rb) = entries[i], entries[j]
                _agree(la, a, lb, b, ra & rb, what)

    def entry(col, label, fn, rows=all_rows, needs_z=False):
        if col not in given or (needs_z and zp1 is None):
            return None
        return (label + (z_note if needs_z else ""), fn(v(col)), rows)

    # orbital / GW22 frequencies (GW22 = 2 x orbital only for circular orbits)
    check_group("orbital frequency in the source frame", [
        entry("OrbitalFrequencySourceFrame", "OrbitalFrequencySourceFrame", lambda x: x),
        entry("OrbitalFrequencySSBFrame", "OrbitalFrequencySSBFrame*(1+Redshift)", lambda x: x * zp1, needs_z=True),
        entry("GW22FrequencySourceFrame", "GW22FrequencySourceFrame/2 (circular)", lambda x: x / 2, rows=circ),
        entry("GW22FrequencySSBFrame", "GW22FrequencySSBFrame*(1+Redshift)/2 (circular)", lambda x: x * zp1 / 2,
              rows=circ, needs_z=True),
    ])
    # eccentric orbits: GW22 frames among themselves
    check_group("GW22 frequency in the source frame", [
        entry("GW22FrequencySourceFrame", "GW22FrequencySourceFrame", lambda x: x),
        entry("GW22FrequencySSBFrame", "GW22FrequencySSBFrame*(1+Redshift)", lambda x: x * zp1, needs_z=True),
    ])
    check_group("orbital frequency derivative in the source frame", [
        entry("OrbitalFrequencyDerivativeSourceFrame", "OrbitalFrequencyDerivativeSourceFrame", lambda x: x),
        entry("OrbitalFrequencyDerivativeSSBFrame", "OrbitalFrequencyDerivativeSSBFrame*(1+Redshift)^2",
              lambda x: x * zp1 ** 2, needs_z=True),
        entry("GW22FrequencyDerivativeSourceFrame", "GW22FrequencyDerivativeSourceFrame/2 (circular)",
              lambda x: x / 2, rows=circ),
    ])
    for body in ("Primary", "Secondary"):
        check_group(f"{body.lower()} mass in the source frame", [
            entry(f"{body}MassSourceFrame", f"{body}MassSourceFrame", lambda x: x),
            entry(f"{body}MassSSBFrame", f"{body}MassSSBFrame/(1+Redshift)", lambda x: x / zp1, needs_z=True),
        ])
    for kind in ("", "Peters"):
        check_group(f"time to coalescence{' (Peters)' if kind else ''} in the source frame", [
            entry(f"TimeCoalescence{kind}SourceFrame", f"TimeCoalescence{kind}SourceFrame", lambda x: x),
            entry(f"TimeCoalescence{kind}SSBFrame", f"TimeCoalescence{kind}SSBFrame/(1+Redshift)",
                  lambda x: x / zp1, needs_z=True),
        ])
    if "MassRatio" in given and "MassRatioBig" in given:
        _agree("MassRatio", v("MassRatio"), "1/MassRatioBig", 1 / v("MassRatioBig"), all_rows, "mass ratio")


def _check_mass_combinations(data: QTable, given: set, source_type: str) -> None:
    """Given chirp/total mass and mass ratios must agree with the component masses (before any swap)."""
    if not all(f"{b}MassSourceFrame" in data.colnames for b in ("Primary", "Secondary")):
        return
    v = lambda c: _values(data, c, source_type)
    m1, m2 = v("PrimaryMassSourceFrame"), v("SecondaryMassSourceFrame")
    zp1 = 1 + v("Redshift") if "Redshift" in data.colnames else np.ones(len(data))
    rows = np.ones(len(data), dtype=bool)
    expected = {
        "ChirpMassSSBFrame": ((m1 * m2) ** 0.6 / (m1 + m2) ** 0.2 * zp1, "chirp mass from the masses and Redshift"),
        "TotalMassSSBFrame": ((m1 + m2) * zp1, "total mass from the masses and Redshift"),
        "MassRatio": (m2 / m1, "SecondaryMass/PrimaryMass"),
        "MassRatioBig": (m1 / m2, "PrimaryMass/SecondaryMass"),
    }
    for col, (value, label) in expected.items():
        if col in given:
            _agree(col, v(col), label, value, rows, col)


def _masses_from_combinations(data: QTable, source_type: str) -> None:
    """Component masses from (ChirpMassSSBFrame or TotalMassSSBFrame) and a mass ratio, if missing."""
    cols = data.colnames
    if any(f"{b}MassSourceFrame" in cols or f"{b}MassSSBFrame" in cols for b in ("Primary", "Secondary")):
        return
    if not _masses_derivable(cols) or "Redshift" not in cols:
        return
    v = lambda c: _values(data, c, source_type)
    q = v("MassRatio") if "MassRatio" in cols else 1 / v("MassRatioBig")
    if "TotalMassSSBFrame" in cols:
        m_tot = v("TotalMassSSBFrame")
    else:
        m_tot = v("ChirpMassSSBFrame") / (q / (1 + q) ** 2) ** 0.6
    zp1 = 1 + v("Redshift")
    warnings.warn("Component masses derived from the total/chirp mass and the mass ratio.")
    data["PrimaryMassSourceFrame"] = m_tot / (1 + q) / zp1 * u.Msun
    data["SecondaryMassSourceFrame"] = q * m_tot / (1 + q) / zp1 * u.Msun


def _complete_spins(data: QTable, given: set, source_type: str, randomstate) -> None:
    """
    Spins can be given as magnitude (+ polar/azimuthal angles), as the three components, or as the Z
    component only (aligned spins). The output has magnitude, angles and (where defined) components.
    - components given: magnitude = |S|, polar angle = arccos(Sz/|S|), azimuthal angle = atan2(Sy, Sx)
      (0 where Sx = Sy = 0);
    - only Z given: aligned spins, magnitude = |Sz|, polar angle 0 (Sz >= 0) or pi (Sz < 0), azimuthal angle 0;
    - magnitude given: polar angle given, else aligned (0) or sampled as in define.py; azimuthal angle given,
      else 0 for (anti-)aligned spins (polar angle 0 or pi within ANGLE_ATOL) and sampled as in define.py
      for tilted ones.
    The azimuthal angle of an (anti-)aligned spin is not defined: it is set to 0, never sampled.
    Every given quantity must agree with the others (SPIN_ATOL on the components).
    """
    spec = _schema(source_type)
    n = len(data)
    v = lambda c: _values(data, c, source_type)
    for body in _spin_bodies(source_type):
        chi_c, th_c, ph_c = f"{body}SpinParameter", f"PolarAngle{body}Spin", f"AzimuthalAngle{body}Spin"
        comp_c = [f"{body}SpinComp{x}" for x in "XYZ"]
        g = lambda c: c in given
        with_components = all(c in spec for c in comp_c)

        if all(g(c) for c in comp_c):
            sx, sy, sz = (v(c) for c in comp_c)
            mag = np.sqrt(sx ** 2 + sy ** 2 + sz ** 2)
            chi = v(chi_c) if g(chi_c) else mag
            th = v(th_c) if g(th_c) else np.where(mag > 0, np.arccos(np.clip(sz / np.where(mag > 0, mag, 1), -1, 1)), 0.0)
            if g(ph_c):
                ph = v(ph_c)
            else:
                # aligned spins (Sx = Sy = 0): azimuthal angle not defined, set to 0
                ph = np.where((sx == 0) & (sy == 0), 0.0, np.mod(np.arctan2(sy, sx), 2 * np.pi))
            given_vals = {"x": sx, "y": sy, "z": sz}
        elif g(chi_c) or g(comp_c[2]):
            sz = v(comp_c[2]) if g(comp_c[2]) else None
            chi = v(chi_c) if g(chi_c) else np.abs(sz)
            if g(th_c):
                th = v(th_c)
            elif sz is not None:
                th = np.where(sz < 0, np.pi, 0.0)  # aligned / anti-aligned
            elif "sampling" in spec.get(th_c, {}):
                th = _sample_column(th_c, spec[th_c], n, randomstate).to_value(u.rad)
            else:
                th = np.zeros(n)  # aligned spins
            if g(ph_c):
                ph = v(ph_c)
            else:
                # (anti-)aligned spins: azimuthal angle not defined, set to 0; tilted spins: sampled if define.py says so
                aligned = (np.abs(th) <= d.ANGLE_ATOL) | (np.abs(th - np.pi) <= d.ANGLE_ATOL)
                ph = np.zeros(n)
                if not aligned.all() and "sampling" in spec.get(ph_c, {}):
                    ph = np.where(aligned, 0.0, _sample_column(ph_c, spec[ph_c], n, randomstate).to_value(u.rad))
            given_vals = {"z": sz} if sz is not None else {}
        else:
            continue  # no spin information (the required check has already run)

        # consistency of every given representation
        rows = np.ones(n, dtype=bool)
        if "x" not in given_vals and "z" in given_vals and not g(chi_c) and g(th_c):
            # only Sz and the polar angle: the spin must be (anti-)aligned for Sz alone to describe it
            bad = np.abs(np.sin(th)) > d.SPIN_ATOL
            if bad.any():
                raise ValueError(
                    f"Only {comp_c[2]} and {th_c} are given for the {body.lower()} spin: {comp_c[2]} alone "
                    f"describes aligned spins ({th_c} 0 or pi), but {th_c} is {th[bad][0]:.6g} rad in {bad.sum()} "
                    f"rows. Give {chi_c} (or all the components) for tilted spins."
                )
        if "x" in given_vals:
            _agree(chi_c, chi, f"|{body}SpinComp|", np.sqrt(sum(x ** 2 for x in given_vals.values())), rows,
                   f"{body.lower()} spin magnitude", rtol=0, atol=d.SPIN_ATOL)
        # sin(pi) is 1.2e-16 in floating point: use exactly 0 for (anti-)aligned spins, so that their X and Y
        # components are 0 and do not depend on the (then undefined, possibly sampled) azimuthal angle
        sin_th = np.where((th == 0) | (th == np.pi), 0.0, np.sin(th))
        from_angles = {"x": chi * sin_th * np.cos(ph), "y": chi * sin_th * np.sin(ph), "z": chi * np.cos(th)}
        for axis, value in given_vals.items():
            label = f"{chi_c}, {th_c}" + (f", {ph_c}" if axis != "z" else "")
            _agree(f"{body}SpinComp{axis.upper()}", value, f"the value from {label}", from_angles[axis], rows,
                   f"{body.lower()} spin", rtol=0, atol=d.SPIN_ATOL)

        if not g(chi_c):
            data[chi_c] = np.clip(chi, 0, 1) * u.dimensionless_unscaled
        if not g(th_c):
            data[th_c] = th * u.rad
        if ph_c in spec and not g(ph_c):
            data[ph_c] = ph * u.rad
        if with_components:
            for axis, col in zip("xyz", comp_c):
                if not g(col):
                    data[col] = from_angles[axis] * u.dimensionless_unscaled


def _complete_phases(data: QTable, given: set, source_type: str, circ: np.ndarray) -> None:
    """For circular orbits MeanAnomaly and OrbitalPhase are the same quantity; for eccentric ones independent."""
    spec = _schema(source_type)
    if not ("MeanAnomaly" in spec and "OrbitalPhase" in spec and circ.any()):
        return
    ma, op = _values(data, "MeanAnomaly", source_type), _values(data, "OrbitalPhase", source_type)
    if "MeanAnomaly" in given and "OrbitalPhase" in given:
        diff = _angle_difference(ma, op)
        bad = (diff > d.ANGLE_ATOL) & circ
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            raise ValueError(
                f"Inconsistent input: for circular orbits MeanAnomaly and OrbitalPhase must be equal; they differ in "
                f"{bad.sum()} rows (e.g. row {i}: {ma[i]:.10g} vs {op[i]:.10g} rad). Give only one of them."
            )
    elif "OrbitalPhase" in given:
        data["MeanAnomaly"] = np.where(circ, op, ma) * u.rad
    else:
        data["OrbitalPhase"] = np.where(circ, ma, op) * u.rad


def _complete_sky(data: QTable, given: set, user_metadata: dict, source_type: str) -> None:
    """Check sky positions given in several systems and express them in SkyCoordinateSystem."""
    v = lambda c: _values(data, c, source_type)
    pairs = {"Equatorial": ("RightAscension", "Declination"), "Ecliptic": ("EclipticLongitude", "EclipticLatitude")}
    for system, (lon, lat) in pairs.items():
        if (lon in given) != (lat in given):
            raise ValueError(f"Sky position: give both {lon} and {lat}, or neither.")
    gal = [f"Galactocentric{x}" for x in "XYZ"]
    if any(c in given for c in gal) and not all(c in given for c in gal):
        raise ValueError(f"Galactocentric position: give all of {gal}, or none.")
    has = {s: p[0] in given for s, p in pairs.items()}
    dist = _distance_or_none(data)

    if has["Equatorial"] and has["Ecliptic"]:
        ra, dec = EclipticSSB_to_EquatorialSSB(data["EclipticLongitude"], data["EclipticLatitude"], dist)
        _check_sky_agree("RightAscension/Declination", v("RightAscension"), v("Declination"),
                         "EclipticLongitude/EclipticLatitude", ra.to_value(u.rad), dec.to_value(u.rad))
    if all(c in given for c in gal):
        ra, dec, _ = GalactocentricCartesian_to_EquatorialSSB(*(data[c] for c in gal))
        note = "(Galactocentric coordinates use the astropy default Galactocentric frame.) "
        if has["Equatorial"]:
            _check_sky_agree("RightAscension/Declination", v("RightAscension"), v("Declination"),
                             "Galactocentric X/Y/Z", ra.to_value(u.rad), dec.to_value(u.rad), note)
        elif has["Ecliptic"]:
            ra_e, dec_e = EclipticSSB_to_EquatorialSSB(data["EclipticLongitude"], data["EclipticLatitude"], dist)
            _check_sky_agree("EclipticLongitude/EclipticLatitude", ra_e.to_value(u.rad), dec_e.to_value(u.rad),
                             "Galactocentric X/Y/Z", ra.to_value(u.rad), dec.to_value(u.rad), note)
        if not has["Equatorial"]:
            data["RightAscension"], data["Declination"] = ra.to(u.rad), dec.to(u.rad)
            has["Equatorial"] = True

    system = user_metadata["SkyCoordinateSystem"]
    if system == "Equatorial" and not has["Equatorial"] and has["Ecliptic"]:
        print("Converting ecliptic to equatorial coordinates...")
        ra, dec = EclipticSSB_to_EquatorialSSB(data["EclipticLongitude"], data["EclipticLatitude"], dist)
        data["RightAscension"], data["Declination"] = ra, dec
    if system == "Ecliptic" and not has["Ecliptic"] and has["Equatorial"]:
        print("Converting equatorial to ecliptic coordinates...")
        lam, beta = EquatorialSSB_to_EclipticSSB(data["RightAscension"], data["Declination"], dist)
        data["EclipticLongitude"], data["EclipticLatitude"] = lam, beta
    # keep only the selected system
    drop = gal + list(pairs["Ecliptic" if system == "Equatorial" else "Equatorial"])
    for col in drop:
        if col in data.colnames:
            del data[col]


def validate_and_complete_data(
    data: QTable,
    user_metadata: dict,
    source_type: str,
    randomstate=42,
) -> tuple[QTable, dict]:
    """
    Validates the input catalogue and completes the optional quantities that can be derived or sampled.
    The table is modified in place (and returned).

    Args:
        data (QTable): Input QTable with existing data (canonical column names, any compatible units)
        user_metadata (dict): metadata of the catalogue
        source_type (str): The type of source to guide optional column completion
        randomstate (int or (int, int), optional): seed of the random sampling of missing optional
            columns, or (seed, chunk) with chunk = 0, 1, ..., K-1 for a catalogue made in K chunks (an
            integer seed is the same as (seed, 0)). Each column has its own generator (see column_generator).
            Stored in the metadata: RandomSeed, and NumberChunks = 1 and RowsPerChunk = number of rows
            (integer seed) or ChunkIndex = chunk (a single chunk; merge_hdf5 writes NumberChunks and RowsPerChunk).

    Returns:
        QTable: The completed data table
        dict: The completed metadata

    Raises:
        ValueError: for unsupported source types, wrong metadata, missing required columns, columns with
            wrong units, non-finite values or values outside the allowed ranges (define.BOUNDS), repeated IDs,
            and redundant input columns that disagree.
    """

    ##########################################################################################
    # 1. metadata
    if source_type not in d.SOURCE_TYPE:
        raise ValueError(f"Selected source type {source_type} is not supported. Choose among: {d.SOURCE_TYPE}")
    if 'CommonDatasetName' not in user_metadata:
        raise ValueError(f"Entry 'CommonDatasetName' is required in metadata (e.g., 'mojito-light', 'mojito-heavy').")

    if 'NumberBinaries' in user_metadata and str(user_metadata['NumberBinaries']) != str(len(data)):
        warnings.warn(f"NumberBinaries={user_metadata['NumberBinaries']} in metadata, but the data has {len(data)} rows: using {len(data)}.")
    user_metadata['NumberBinaries'] = len(data)
    # random sampling: seed and chunk, filled in by the code (see the RANDOMSTATE_HELP comment block)
    seed, chunk = parse_randomstate(randomstate)
    random_meta = ({'RandomSeed': seed, 'NumberChunks': 1, 'RowsPerChunk': len(data)} if chunk is None
                   else {'RandomSeed': seed, 'ChunkIndex': chunk})
    for key in RANDOM_METADATA:
        if key in user_metadata and str(user_metadata[key]) != str(random_meta.get(key)):
            raise ValueError(f"Metadata '{key}' = {user_metadata[key]!r} is filled in by the code from randomstate "
                             f"({randomstate!r}): remove it from the metadata, or pass the matching randomstate.")
    user_metadata.update(random_meta)
    if 'SourceType' in user_metadata and user_metadata['SourceType'] != source_type:
        raise ValueError(f"SourceType '{user_metadata['SourceType']}' in metadata differs from the selected source type '{source_type}'.")
    user_metadata['SourceType'] = source_type

    sky = str(user_metadata.get('SkyCoordinateSystem', '')).strip()
    allowed_sky = {'equatorial': 'Equatorial', 'ecliptic': 'Ecliptic'}
    if sky.lower() not in allowed_sky:
        raise ValueError(f"SkyCoordinateSystem must be one of {list(allowed_sky.values())} in metadata, got '{sky}'.")
    user_metadata['SkyCoordinateSystem'] = allowed_sky[sky.lower()]
    if 'HubbleFlow' not in user_metadata:
        raise ValueError(f"Entry 'HubbleFlow' is required in metadata. {HUBBLE_FLOW_HELP}")
    in_hubble_flow = hubble_flow(user_metadata['HubbleFlow'])
    user_metadata['HubbleFlow'] = "yes" if in_hubble_flow else "no"
    if 'LISA_EPOCH_TCB' not in user_metadata:
        user_metadata['LISA_EPOCH_TCB'] = LISA_EPOCH_TCB  # Add epoch info
    if 'DateCreation' not in user_metadata:
        user_metadata['DateCreation'] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S %Z")

    for usr_head in user_metadata.keys():
        if usr_head not in d.METADATA:
            raise ValueError(f"Wrong entry:'{usr_head}' in metadata.")

    ##########################################################################################
    # 2-3. input values and required columns
    _check_input_values(data, source_type)
    given = set(data.colnames)
    spec = _schema(source_type)
    P2 = d.COLUMNS[source_type]["OPTIONAL_COLUMNS"]
    v = lambda c: _values(data, c, source_type)
    _check_required(data, source_type, in_hubble_flow)
    missing_columns_op = [col for col in P2 if col not in data.colnames]
    if missing_columns_op:
        warnings.warn(f"Optional columns not provided: {missing_columns_op}")

    is_circular = _eccentricity_is_zero_or_absent(data)
    if "Eccentricity" not in data.colnames:
        data["Eccentricity"] = np.zeros(len(data)) * u.dimensionless_unscaled
    circ = v("Eccentricity") == 0

    ##########################################################################################
    # distance and redshift
    gal = [f"Galactocentric{x}" for x in "XYZ"]
    if all(c in given for c in gal):
        _, _, dist = GalactocentricCartesian_to_EquatorialSSB(*(data[c] for c in gal))
        if "LuminosityDistance" in given:
            _agree("LuminosityDistance", v("LuminosityDistance"), "the distance from Galactocentric X/Y/Z",
                   dist.to_value(u.Mpc), np.ones(len(data), dtype=bool), "distance")
        elif "LuminosityDistance" in spec:
            data["LuminosityDistance"] = dist.to(u.Mpc)

    rows_all = np.ones(len(data), dtype=bool)
    local_mpc = d.LOCAL_DISTANCE_MPC
    if not in_hubble_flow:
        # local sources: no cosmological redshift; the distance is the actual distance (no cosmology involved)
        if "Redshift" in given and np.any(v("Redshift") != 0):
            bad = np.flatnonzero(v("Redshift") != 0)
            raise ValueError(f"HubbleFlow = no (local sources), but Redshift is not 0 in {bad.size} rows (e.g. row "
                             f"{bad[0]}: {v('Redshift')[bad[0]]:.6g}). Give Redshift = 0 (or no Redshift column), "
                             "or set HubbleFlow = yes for cosmological sources.")
        if "Redshift" not in given:
            data["Redshift"] = np.zeros(len(data)) * u.dimensionless_unscaled
        if "LuminosityDistance" in data.colnames and np.any(v("LuminosityDistance") > local_mpc):
            far = v("LuminosityDistance") > local_mpc
            warnings.warn(f"HubbleFlow = no (local sources, Redshift = 0), but {far.sum()} sources are farther than "
                          f"{local_mpc:g} Mpc (up to {v('LuminosityDistance').max():.4g} Mpc): check the HubbleFlow flag.")
    else:
        # cosmological sources: Redshift > 0, related to the distance by the Planck15 cosmology
        if "Redshift" in given and np.any(v("Redshift") == 0):
            bad = np.flatnonzero(v("Redshift") == 0)
            raise ValueError(f"HubbleFlow = yes (cosmological sources), but Redshift = 0 in {bad.size} rows (e.g. row "
                             f"{bad[0]}). For local sources (e.g. Milky Way, LMC, Andromeda) set HubbleFlow = no.")
        if "Redshift" in given and "LuminosityDistance" in data.colnames:
            dL_from_z = Planck15.luminosity_distance(v("Redshift")).to_value(u.Mpc)
            _agree("LuminosityDistance", v("LuminosityDistance"), "the Planck15 distance of Redshift", dL_from_z,
                   rows_all, "distance and redshift", rtol=d.COSMOLOGY_RTOL)
        if "Redshift" not in given and "LuminosityDistance" in data.colnames:
            data["Redshift"] = _z_from_dL(v("LuminosityDistance")) * u.dimensionless_unscaled
        if "LuminosityDistance" not in data.colnames and "Redshift" in given and "LuminosityDistance" in spec:
            data["LuminosityDistance"] = Planck15.luminosity_distance(v("Redshift")).to(u.Mpc)
        if "LuminosityDistance" in data.colnames and np.any(v("LuminosityDistance") < local_mpc):
            near = v("LuminosityDistance") < local_mpc
            warnings.warn(f"HubbleFlow = yes (cosmological sources), but {near.sum()} sources are closer than "
                          f"{local_mpc:g} Mpc (redshift from Planck15 down to {v('Redshift').min():.3g}): for local "
                          "sources (Milky Way, LMC, Andromeda) set HubbleFlow = no.")

    ##########################################################################################
    # 4. redundant inputs (frames, circular orbits, masses)
    _masses_from_combinations(data, source_type)
    _check_redundant_inputs(data, given, source_type, circ)

    ##########################################################################################
    # 5. completion: frequencies and their derivatives (only columns defined for the source type)
    zp1 = 1 + v("Redshift")
    rules = [  # (target, source, factor) target = source * factor
        ("OrbitalFrequencySourceFrame", "GW22FrequencySourceFrame", 0.5, True),
        ("OrbitalFrequencySSBFrame", "GW22FrequencySSBFrame", 0.5, True),
        ("GW22FrequencySourceFrame", "OrbitalFrequencySourceFrame", 2.0, True),
        ("GW22FrequencySSBFrame", "OrbitalFrequencySSBFrame", 2.0, True),
        ("OrbitalFrequencySourceFrame", "OrbitalFrequencySSBFrame", zp1, False),
        ("GW22FrequencySourceFrame", "GW22FrequencySSBFrame", zp1, False),
        ("OrbitalFrequencySSBFrame", "OrbitalFrequencySourceFrame", 1 / zp1, False),
        ("GW22FrequencySSBFrame", "GW22FrequencySourceFrame", 1 / zp1, False),
        ("OrbitalFrequencyDerivativeSourceFrame", "GW22FrequencyDerivativeSourceFrame", 0.5, True),
        ("GW22FrequencyDerivativeSourceFrame", "OrbitalFrequencyDerivativeSourceFrame", 2.0, True),
        ("OrbitalFrequencyDerivativeSourceFrame", "OrbitalFrequencyDerivativeSSBFrame", zp1 ** 2, False),
        ("OrbitalFrequencyDerivativeSSBFrame", "OrbitalFrequencyDerivativeSourceFrame", zp1 ** -2, False),
    ]
    added = True
    while added:
        added = False
        for target, source, factor, needs_circular in rules:
            if target in spec and target not in data.colnames and source in data.colnames \
                    and (is_circular or not needs_circular):
                if VERBOSE:
                    print(f"Deriving {target} from {source}...")
                data[target] = data[source] * factor
                added = True

    # masses in the source and SSB frames
    for body in ("Primary", "Secondary"):
        src, ssb = f"{body}MassSourceFrame", f"{body}MassSSBFrame"
        if src not in data.colnames and ssb in data.colnames:
            data[src] = data[ssb] / zp1
        if ssb in spec and ssb not in data.colnames and src in data.colnames:
            data[ssb] = data[src] * zp1
    _check_mass_combinations(data, given, source_type)

    ##########################################################################################
    # sky position, spins, sampled angles, phases
    _complete_sky(data, given, user_metadata, source_type)
    _complete_spins(data, given, source_type, randomstate)

    for column in P2:
        if column not in data.colnames and "sampling" in P2[column]:
            if user_metadata["SkyCoordinateSystem"] == "Equatorial" and column in ["EclipticLongitude","EclipticLatitude"]:
                continue
            if user_metadata["SkyCoordinateSystem"] == "Ecliptic" and column in ["RightAscension","Declination"]:
                continue
            data[column] = _sample_column(column, P2[column], len(data), randomstate)

    _complete_phases(data, given, source_type, circ)

    ##########################################################################################
    # WD-WD: amplitude and frequency derivative from the masses (GR, circular orbit)
    has_masses = "PrimaryMassSourceFrame" in data.colnames and "SecondaryMassSourceFrame" in data.colnames
    if source_type == "StellarBinaryWDWD":
        if "Amplitude" not in data.colnames and has_masses and "GW22FrequencySourceFrame" in data.colnames \
                and "LuminosityDistance" in data.colnames:
            data["Amplitude"] = evaluate_GW_amplitude(data)
        if "GW22FrequencyDerivativeSourceFrame" not in data.colnames and has_masses \
                and "GW22FrequencySourceFrame" in data.colnames:
            warnings.warn("GW22FrequencyDerivativeSourceFrame derived from the masses (GR, circular orbit).")
            data["GW22FrequencyDerivativeSourceFrame"] = GW_frequency_derivative(data)
            for target, source, factor, needs_circular in rules[-4:]:
                if target in spec and target not in data.colnames and source in data.colnames \
                        and (is_circular or not needs_circular):
                    data[target] = data[source] * factor

    ##########################################################################################
    # times to coalescence
    if "TimeCoalescencePetersSourceFrame" not in data.colnames:
        if "TimeCoalescencePetersSSBFrame" in data.colnames:
            data["TimeCoalescencePetersSourceFrame"] = data["TimeCoalescencePetersSSBFrame"] / zp1
        else:
            if VERBOSE:
                print("Computing coalescence time using Peters approximation...")
            data["TimeCoalescencePetersSourceFrame"] = merger_time(data)
    if "TimeCoalescencePetersSSBFrame" not in data.colnames:
        data["TimeCoalescencePetersSSBFrame"] = data["TimeCoalescencePetersSourceFrame"] * zp1
    if "TimeCoalescenceSourceFrame" not in data.colnames and "TimeCoalescenceSSBFrame" in data.colnames:
        data["TimeCoalescenceSourceFrame"] = data["TimeCoalescenceSSBFrame"] / zp1
    if "TimeCoalescenceSSBFrame" not in data.colnames and "TimeCoalescenceSourceFrame" in data.colnames:
        data["TimeCoalescenceSSBFrame"] = data["TimeCoalescenceSourceFrame"] * zp1
    if "TimeReferenceSSBFrame" not in data.colnames:
        data["TimeReferenceSSBFrame"] = np.zeros(len(data)) * u.Unit("s")

    ##########################################################################################
    # primary = heavier body: swap ALL primary/secondary quantities (masses, spins, spin angles, components)
    if has_masses:
        swapped = np.asarray(data["PrimaryMassSourceFrame"] < data["SecondaryMassSourceFrame"])
        if np.any(swapped):
            pairs = [(c, c.replace("Primary", "Secondary")) for c in data.colnames
                     if "Primary" in c and c.replace("Primary", "Secondary") in data.colnames]
            unpaired = [c for c in data.colnames if "Primary" in c and c.replace("Primary", "Secondary") not in spec]
            if unpaired:
                raise ValueError(
                    f"{swapped.sum()} entries have PrimaryMassSourceFrame < SecondaryMassSourceFrame, but for "
                    f"{source_type} the primary has quantities the secondary does not ({unpaired}): the primary "
                    f"must be the heavier body (e.g. row {int(np.flatnonzero(swapped)[0])})."
                )
            warnings.warn(f"{swapped.sum()} entries have PrimaryMassSourceFrame < SecondaryMassSourceFrame. "
                          f"Swapping primary and secondary quantities: {[p for p, _ in pairs]}.")
            for prim, sec in pairs:
                temp = data[prim][swapped].copy()
                data[prim][swapped] = data[sec][swapped]
                data[sec][swapped] = temp

    # chirp mass, total mass and mass ratios (given ones were checked against the masses)
    if has_masses:
        m1, m2 = data["PrimaryMassSourceFrame"], data["SecondaryMassSourceFrame"]
        if "ChirpMassSSBFrame" in spec:
            data["ChirpMassSSBFrame"] = (m1 * m2) ** (3 / 5) / (m1 + m2) ** (1 / 5) * zp1
        if "TotalMassSSBFrame" in spec:
            data["TotalMassSSBFrame"] = (m1 + m2) * zp1
        data["MassRatio"] = (m2 / m1).to(u.dimensionless_unscaled)
    elif "MassRatio" in data.colnames or "MassRatioBig" in data.colnames:
        q = v("MassRatio") if "MassRatio" in data.colnames else 1 / v("MassRatioBig")
        if np.any(q > 1):
            warnings.warn("Inverting the mass ratio to ensure MassRatio <= 1.")
        data["MassRatio"] = np.minimum(q, 1 / q) * u.dimensionless_unscaled
    if "MassRatio" in data.colnames:
        data["MassRatioBig"] = 1 / data["MassRatio"]

    ##########################################################################################
    # 6. output: units of define.py, required columns, allowed ranges
    data = _enforce_schema_units(data, source_type)
    _check_output(data, source_type)

    return data, user_metadata


def _check_output(data: QTable, source_type: str) -> None:
    """Every required column present; every numeric column finite (Peters times may be NaN) and in range."""
    missing = [c for c in d.COLUMNS[source_type]["REQUIRED_COLUMNS"] if c not in data.colnames]
    if missing:
        raise ValueError(f"Missing required columns (they cannot be derived from the input): {missing}")
    for col in data.colnames:
        values = data[col]
        if getattr(values, "dtype", None) is not None and values.dtype.kind in ("U", "S", "O"):
            continue
        if col in d.TEXT_COLUMNS:
            continue
        x = np.asarray(_values(data, col, source_type))
        nan_allowed = col.startswith("TimeCoalescencePeters")
        bad = ~np.isfinite(x) & ~(nan_allowed & np.isnan(x))
        if bad.any():
            raise ValueError(f"Derived column '{col}' has {bad.sum()} non-finite values "
                             f"(e.g. row {int(np.flatnonzero(bad)[0])}). Please check the input.")
        finite = np.isfinite(x)
        clipped = x.copy()
        clipped[finite] = _check_bounds(col, x[finite], u.Unit(_schema(source_type)[col]["unit"]), what="Derived column")
        if np.any(clipped[finite] != x[finite]):
            data[col] = clipped * u.Unit(_schema(source_type)[col]["unit"])


def _distance_or_none(data: QTable):
    """LuminosityDistance in Mpc if available (sky conversions only need the direction)."""
    return data["LuminosityDistance"].to(u.Mpc) if "LuminosityDistance" in data.colnames else None


def _enforce_schema_units(data: QTable, source_type: str) -> QTable:
    """Convert every column to its define.py unit; warn about columns that are not in define.py."""
    spec = {**d.COLUMNS[source_type]["REQUIRED_COLUMNS"], **d.COLUMNS[source_type]["OPTIONAL_COLUMNS"]}
    for col in data.colnames:
        if col not in spec:
            warnings.warn(f"Column '{col}' is not defined for {source_type} in define.py.")
            continue
        values = data[col]
        if getattr(values, "dtype", None) is not None and values.dtype.kind in ("U", "S", "O"):
            continue
        expected = u.Unit(spec[col]["unit"])
        if not isinstance(values, u.Quantity):
            if getattr(values, "unit", None) is None and expected == u.dimensionless_unscaled:
                data[col] = u.Quantity(np.asarray(values), u.dimensionless_unscaled, dtype=np.asarray(values).dtype)
                continue
            raise ValueError(f"Column '{col}' has no unit, expected '{expected}'.")
        if str(values.unit) != str(expected):
            data[col] = values.to(expected)
    return data

########################################################################################################
def _G_c() -> tuple[float, float]:
    """G*Msun in m^3/s^2 (so that masses are in Msun) and c in m/s, from astropy or lisaconstants."""
    if USE_ASTROPY_CONSTANTS:
        return const.G.to("m^3/(s^2 * M_sun)").value, const.c.to("m/s").value
    return GM_SUN_SI, C_SI


def _peters_time(m1, m2, sma, ecc) -> np.ndarray:
    """
    Peters (1964) coalescence time in seconds.
    m1, m2 in Msun, sma (semi-major axis) in m, ecc eccentricity; all arrays of the same length.
    """
    G, c = _G_c()
    m1, m2, sma, ecc = (np.asarray(x, dtype=float) for x in (m1, m2, sma, ecc))
    beta = 64./5.*G**3/c**5*m1*m2*(m1+m2)

    # circular orbits: closed form
    Tmerger = sma**4/(4.*beta)

    # eccentric orbits: integral of Peters' equations
    integrand = lambda x: (x**(29./19.)*(1.+121./304.*x**2)**(1181./2299.)/(1.-x**2)**1.5)
    for i in np.flatnonzero(ecc != 0):
        a_in, e_in = sma[i], ecc[i]
        c0 = a_in*e_in**(-12./19.)*(1.-e_in**2)*(1.+121./304.*e_in**2)**(-870./2299.)
        result = quad(integrand, 0, e_in, epsabs=1e-15, epsrel=1e-16, limit=1000)
        Tmerger[i] = result[0]*12./19.*c0**4/beta[i]
    return Tmerger


def merger_time(
    data: QTable
) -> u.Quantity:
    """
    Computes the coalescence time (source frame) with the Peters approximation.

    The first applicable option is used:
      1. masses + OrbitalFrequencySourceFrame (+ Eccentricity, 0 if absent);
      2. masses + SemiLatusRectum (in units of G M/c^2) + Eccentricity;
      3. masses + GW22FrequencySourceFrame, circular orbits (f_orb = f_22/2);
      4. no masses, circular orbits: chirp mass from Amplitude, GW22FrequencySourceFrame and
         LuminosityDistance (see chirp_mass_from_amplitude). No mass is added to the catalogue.
    Otherwise the time cannot be computed and NaN is returned (with a warning).

    Args:
        data (QTable):  Input QTable with existing data

    Returns:
        Quantity: The merger time in seconds (NaN where it cannot be computed)
    """
    G, c = _G_c()
    cols = data.colnames
    n = len(data)
    ecc = data["Eccentricity"].to_value(u.dimensionless_unscaled) if "Eccentricity" in cols else np.zeros(n)
    circular = bool(np.all(ecc == 0))

    if "PrimaryMassSourceFrame" in cols and "SecondaryMassSourceFrame" in cols:
        m1 = data["PrimaryMassSourceFrame"].to_value(u.Msun)
        m2 = data["SecondaryMassSourceFrame"].to_value(u.Msun)
        if "OrbitalFrequencySourceFrame" in cols:
            f_orb = data["OrbitalFrequencySourceFrame"].to_value(u.Hz)
            sma = (G*(m1+m2)/(2*np.pi*f_orb)**2)**(1/3)
        elif "SemiLatusRectum" in cols:
            p = data["SemiLatusRectum"].to_value(u.dimensionless_unscaled) * G*(m1+m2)/c**2
            sma = p/(1-ecc**2)
        elif "GW22FrequencySourceFrame" in cols and circular:
            f_orb = data["GW22FrequencySourceFrame"].to_value(u.Hz)/2
            sma = (G*(m1+m2)/(2*np.pi*f_orb)**2)**(1/3)
        else:
            warnings.warn("Cannot compute coalescence time: OrbitalFrequencySourceFrame or SemiLatusRectum "
                          "missing (GW22FrequencySourceFrame is enough only for circular orbits). Set it to NaN.")
            return np.full(n, np.nan)*u.Unit("s")
        return _peters_time(m1, m2, sma, ecc)*u.Unit("s")

    if circular and all(col in cols for col in ("Amplitude", "GW22FrequencySourceFrame", "LuminosityDistance")):
        if VERBOSE:
            print("Masses missing: coalescence time from the chirp mass estimated from Amplitude.")
        m_c = chirp_mass_from_amplitude(data).to_value(u.Msun)
        f_gw = data["GW22FrequencySourceFrame"].to_value(u.Hz)
        # circular orbit: T = 5/256 (G Mc/c^3)^(-5/3) (pi f_gw)^(-8/3)
        Tmerger = 5./256.*(G*m_c/c**3)**(-5/3)*(np.pi*f_gw)**(-8/3)
        return Tmerger*u.Unit("s")

    warnings.warn("Cannot compute coalescence time (masses or orbital frequency missing). Set it to NaN.")
    return np.full(n, np.nan)*u.Unit("s")

########################################################################################################
def chirp_mass_from_amplitude(
    data: QTable,
    distance: u.Quantity = None
) -> u.Quantity:
    """
    Chirp mass from the GW amplitude, inverting evaluate_GW_amplitude (same convention):
        h = 2 (G Mc)^(5/3) (pi f_gw)^(2/3) / (c^4 d)

    Parameters:
        data (QTable): needs Amplitude and GW22FrequencySourceFrame, and LuminosityDistance unless
                       distance is given
        distance (Quantity): distance to use instead of the LuminosityDistance column (optional)

    Returns:
        Quantity: chirp mass in solar masses
    """
    G, c = _G_c()
    if distance is None:
        if "LuminosityDistance" not in data.colnames:
            raise ValueError("LuminosityDistance column missing: provide the distance.")
        distance = data["LuminosityDistance"]
    if not isinstance(distance, u.Quantity):
        raise ValueError("distance must have astropy units (e.g., u.kpc)")

    h = data["Amplitude"].to_value(u.dimensionless_unscaled)
    f_gw = data["GW22FrequencySourceFrame"].to_value(u.Hz)
    dist = distance.to_value(u.m)

    prefactor = 2 * np.pi**(2/3) * G**(5/3) / c**4
    m_c = (h * dist / (prefactor * f_gw**(2/3)))**(3/5)
    return m_c*u.Msun


def estimate_totalmass_from_strain(
    data: QTable, 
    distance=8*u.kpc
) -> tuple[u.Quantity, u.Quantity]:
    """
    Estimate the masses of a binary from the GW amplitude and frequency, assuming EQUAL masses
    (the amplitude only constrains the chirp mass). Uses the LuminosityDistance column if present,
    otherwise the given distance (default 8 kpc). Not used by the pipeline: masses are never invented.

    Parameters:
        data (QTable):  Input QTable with existing data
        distance (Quantity): distance used when the LuminosityDistance column is missing

    Returns:
        Quantity: primary and secondary masses in solar masses
    """
    if "LuminosityDistance" in data.colnames:
        distance = None
    m_c = chirp_mass_from_amplitude(data, distance)

    # q = 1: Mc = m / 2^(1/5)
    m1 = m_c*2**(1/5)
    return m1, m1.copy()

########################################################################################################
def evaluate_GW_amplitude(
    data: QTable
        
) -> u.Quantity:
    """
    Evaluate the GW amplitude for a binary system using the quadrupole formula.
    The convention for the amplitude h is such that the strain in the two polarizations is given by:
    h_+ =     h * (1 + cos^2(inc))
    h_x = 2 * h * cos(inc)

    Parameters:
        data (QTable):  Input QTable with existing data
    Returns:
        Quantity: GW amplitude as an Astropy quantity
    """
    G, c = _G_c()

    m1 = data["PrimaryMassSourceFrame"].to(u.Msun).value
    m2 = data["SecondaryMassSourceFrame"].to(u.Msun).value
    f_gw = data["GW22FrequencySourceFrame"].to("Hz").value
    distance = data["LuminosityDistance"].to("m").value

    prefactor = (2 * np.pi**(2/3) * G**(5/3) / c**4)

    # Compute chirp mass and amplitude
    m_c = (m1*m2)**(3/5)/(m1+m2)**(1/5)
    h = prefactor * m_c**(5/3) * f_gw**(2/3) / distance

    return h*u.Unit("")

def GW_frequency_derivative(
    data: QTable    
) -> u.Quantity:
    """Evaluate the time derivative of the GW frequency for a binary system using the quadrupole formula.
    Parameters:
        data (QTable):  Input QTable with existing data
    Returns:
        Quantity: Time derivative of the GW frequency as an Astropy quantity
    """
    G, c = _G_c()

    m1 = data["PrimaryMassSourceFrame"].to(u.Msun).value
    m2 = data["SecondaryMassSourceFrame"].to(u.Msun).value
    f_gw = data["GW22FrequencySourceFrame"].to("Hz").value

    prefactor = (96/5 * np.pi**(8/3) * G**(5/3) / c**5)

    # Compute chirp mass and frequency derivative
    m_c = (m1*m2)**(3/5)/(m1+m2)**(1/5)
    dfdt = prefactor * m_c**(5/3) * f_gw**(11/3)

    return dfdt*u.Unit("Hz/s")

########################################################################################################
def _is_missing(x) -> bool:
    """Return True if x is None or NaN (float('nan'))."""
    if x is None:
        return True
    # Faster NaN check without importing pandas
    try:
        return isinstance(x, float) and math.isnan(x)
    except Exception:
        return False

def output_path(output_file: str, common_dataset_name: str) -> str:
    """Path actually written by save_to_hdf5: '<output without .hdf5>_<CommonDatasetName>.hdf5'."""
    suffix = f"_{common_dataset_name}.hdf5"
    if output_file.endswith(suffix):
        return output_file
    if output_file.endswith(".hdf5"):
        return output_file[: -len(".hdf5")] + suffix
    return output_file + suffix


def save_to_hdf5(
    data: QTable, 
    user_metadata: dict, 
    output_file: str, 
    source_type: str,
    astro_data: QTable | None = None,
) -> str:
    """
    Saves standardized QTable data to an HDF5 file.

    The file is written to '<output_file without .hdf5>_<CommonDatasetName>.hdf5'
    (unless output_file already ends with that suffix).

    Args:
        data (QTable): Standardized data to be saved
        user_metadata (dict): metadata for the HDF5 file with info about catalog content
        output_file (str): Path to the output HDF5 file
        source_type (str): Type of the source
        astro_data (QTable, optional): Additional astrophysical data to be saved in a
            separate "Astro" group. Must have the same number of rows as data. No
            unit or column validation is applied. Units are preserved if present.

    Returns:
        str: path of the written file.
    """

    out_file = output_path(output_file, user_metadata["CommonDatasetName"])

    # Validate astro_data length before opening the file
    if astro_data is not None:
        if len(astro_data) != len(data):
            raise ValueError(
                f"Length mismatch: astro_data has {len(astro_data)} rows but "
                f"Binaries data has {len(data)} rows. They must be equal."
            )

    out_dir = os.path.dirname(os.path.abspath(out_file))
    os.makedirs(out_dir, exist_ok=True)

    with h5py.File(out_file, 'w') as hdf:

        # Write metadata attributes
        print("\nWriting Metadata...")
        metadata = hdf.create_group("Metadata")
        for key, vals in user_metadata.items():
            if VERBOSE:
                print(f"writing metadata -> {key} = {vals}")
            metadata.attrs.create(key, data=vals)

        # Write data columns
        print("\nWriting Binaries...")
        binaries = hdf.create_group("Binaries")
        for column in data.colnames:
            if VERBOSE:
                print(f"writing binaries -> {column} = {data[column]}")
            _write_column(binaries, column, data[column])

        # Write astro data (no validation, no unit checks — raw pass-through)
        if astro_data is not None:
            print("\nWriting Astro data...")
            astro_grp = hdf.create_group("Astro")
            for column in astro_data.colnames:
                if VERBOSE:
                    print(f"writing astro -> {column} = {astro_data[column]}")
                _write_column(astro_grp, column, astro_data[column])

    print(f"HDF5 file saved to {out_file}.")

    # Generate README file
    readme = write_hdf5_readme(out_file, output_readme_path=out_file.replace(".hdf5","_readme.md"))
    print(f"readme file saved to {readme}.")
    return out_file

########################################################################################################

def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S %Z")


def _meta_as_list(v) -> list:
    """Normalize a metadata value (str, list, numpy array, bytes, number) to a list of str for comparisons."""
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if not isinstance(v, (list, tuple)):
        v = [v]
    return [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in v]


def _read_group(group: h5py.Group) -> QTable:
    """Read all datasets of a group into a QTable (units from the 'unit' attribute, strings decoded)."""
    out = QTable()
    for name, obj in group.items():
        if not isinstance(obj, h5py.Dataset):
            continue
        if obj.dtype.kind in ("S", "O"):
            out[name] = np.asarray(obj.asstr()[()], dtype=str)
            continue
        vals = obj[()]
        unit_attr = obj.attrs.get("unit", None)
        if isinstance(unit_attr, (bytes, bytearray, np.bytes_)):
            unit_attr = unit_attr.decode("utf-8", errors="ignore")
        if unit_attr is None or unit_attr == "None":
            out[name] = vals
            continue
        try:
            out[name] = u.Quantity(vals, u.Unit(str(unit_attr)), dtype=vals.dtype)
        except Exception:
            warnings.warn(f"Cannot parse unit '{unit_attr}' of dataset '{name}': stored without unit.")
            out[name] = vals
    return out


def _write_column(group: h5py.Group, name: str, col) -> None:
    """Write one QTable column to a group, with its unit as attribute ('' for dimensionless)."""
    if getattr(col, "dtype", None) is not None and col.dtype.kind == "U":
        data = np.array([("" if _is_missing(x) else str(x)) for x in col], dtype=object)
        group.create_dataset(name, data=data, dtype=h5py.string_dtype(encoding="utf-8"), compression="gzip")
        return
    unit = getattr(col, "unit", None)
    data = col.value if isinstance(col, u.Quantity) else np.asarray(col)
    dset = group.create_dataset(name, data=data, compression="gzip")
    if unit is not None:
        dset.attrs.create("unit", str(unit))


def read_or_update_hdf5(
    hdf5_file: str,
    source_type: str | None = None,
    new_columns: QTable | None = None,
    new_metadata: dict | None = None,
    overwrite: bool = False,
    new_astro_columns: QTable | None = None,
) -> tuple[QTable, dict, QTable | None]:
    """
    Read and optionally update a standardized HDF5 catalog produced by save_to_hdf5.

    - Read: if no updates are provided, returns (data_qtable, metadata_dict, astro_qtable_or_None).
    - Update: add new columns to `Binaries` / `Astro` and new entries to `Metadata`.
      Existing datasets/attributes with *different* content are replaced only if overwrite=True;
      identical ones are skipped. Everything is checked before the file is modified, so a failed
      update leaves the file untouched. `DateUpdate` is always set.

    Limitations: rows cannot be appended; every new column must have NumberBinaries rows.
    Derived quantities are NOT recomputed (e.g. adding Redshift does not update SSB-frame masses).

    Args:
        hdf5_file: exact path of the HDF5 file.
        source_type: expected SourceType; if None it is taken from the file metadata.
        new_columns: QTable with new columns for Binaries (names must be in define.py).
        new_metadata: dict of metadata entries to add/replace.
        overwrite: allow replacing existing datasets/attributes with different content.
        new_astro_columns: QTable with additional columns for the Astro group (no name/unit validation).
    """
    hdf5_path = hdf5_file
    if not os.path.exists(hdf5_path):
        raise FileNotFoundError(
            f"HDF5 file not found: {hdf5_path}. Give the exact path of the catalogue "
            "(create mode writes '<output>_<CommonDatasetName>.hdf5')."
        )

    updating = new_columns is not None or new_metadata is not None or new_astro_columns is not None

    with h5py.File(hdf5_path, "a" if updating else "r") as hdf:
        binaries = hdf.get("Binaries")
        if binaries is None:
            raise ValueError(f"No Binaries group in hdf5 file {hdf5_path}. Check file.")
        metadata_grp = hdf.get("Metadata")
        if metadata_grp is None:
            raise ValueError(f"No Metadata group in hdf5 file {hdf5_path}. Check file.")

        # ---- source type
        file_source_type = metadata_grp.attrs.get("SourceType", None)
        if isinstance(file_source_type, bytes):
            file_source_type = file_source_type.decode("utf-8")
        if source_type is None:
            source_type = file_source_type
        if source_type not in d.SOURCE_TYPE:
            raise ValueError(f"Selected source type {source_type} is not supported. Choose among: {d.SOURCE_TYPE}")
        if file_source_type is not None and file_source_type != source_type:
            raise ValueError(f"{hdf5_path} contains SourceType '{file_source_type}', not '{source_type}'.")
        encoded_columns = set(d.COLUMNS[source_type]["REQUIRED_COLUMNS"]) | set(d.COLUMNS[source_type]["OPTIONAL_COLUMNS"])

        # ---- number of rows
        N = None
        for ds in binaries.values():
            if isinstance(ds, h5py.Dataset) and ds.shape:
                N = ds.shape[0]
                break
        if N != metadata_grp.attrs.get("NumberBinaries", None):
            raise ValueError(
                f"Mismatch in NumberBinaries metadata: datasets have {N} rows, "
                f"metadata says {metadata_grp.attrs.get('NumberBinaries', None)}"
            )

        # ---- validate all updates before writing anything
        def plan_columns(table, group, group_name, check_names):
            """Return the columns of `table` that must be written to `group`."""
            if table is None:
                return []
            if not isinstance(table, QTable):
                raise TypeError(f"new columns for {group_name} must be an astropy.table.QTable")
            to_write = []
            for col in table.colnames:
                if check_names and col not in encoded_columns:
                    raise ValueError(f"Unrecognized column '{col}' for source type '{source_type}'. "
                                     "Please refer to the specification in the README.")
                if len(table[col]) != N:
                    raise ValueError(f"Length mismatch for {group_name} column '{col}': got {len(table[col])}, expected {N}")
                if group is not None and col in group:
                    existing = _read_group_column(group[col])
                    if _same_column(existing, table[col]):
                        print(f"{group_name}/{col} already present with the same values: skipped.")
                        continue
                    if not overwrite:
                        raise ValueError(f"Dataset '{col}' already exists in {group_name} with different values. "
                                         "Use update_replace=True to replace it.")
                to_write.append(col)
            return to_write

        cols_binaries = plan_columns(new_columns, binaries, "Binaries", check_names=True)
        cols_astro = plan_columns(new_astro_columns, hdf.get("Astro"), "Astro", check_names=False)

        meta_to_write = {}
        if new_metadata is not None:
            if not isinstance(new_metadata, dict):
                raise TypeError("new_metadata must be a dict when provided")
            for k, v in new_metadata.items():
                if k == "DateUpdate":
                    continue
                if k not in d.METADATA:
                    raise ValueError(f"Wrong entry:'{k}' in metadata.")
                if k in RANDOM_METADATA:
                    # they describe how the catalogue was made: an update samples nothing
                    if k in metadata_grp.attrs and str(metadata_grp.attrs[k]) == str(v):
                        continue
                    raise ValueError(f"Metadata '{k}' is written when the catalogue is created and cannot be set "
                                     f"or changed by an update (file: {metadata_grp.attrs.get(k)!r}, new: {v!r}).")
                if k == "HubbleFlow":
                    v = "yes" if hubble_flow(v) else "no"
                    if k in metadata_grp.attrs:
                        if hubble_flow(metadata_grp.attrs[k]) == hubble_flow(v):
                            continue
                    elif "Redshift" in binaries:  # adding the flag to an older catalogue: it must describe it
                        z = np.asarray(binaries["Redshift"][()], dtype=float)
                        if (v == "no") != bool(np.all(z == 0)):
                            raise ValueError(f"HubbleFlow = {v} does not describe {hdf5_path}: its Redshift is "
                                             f"{'not ' if v == 'no' else ''}0 (min {z.min():.3g}, max {z.max():.3g}).")
                if k in metadata_grp.attrs:
                    if _meta_as_list(metadata_grp.attrs[k]) == _meta_as_list(v):
                        continue
                    if k in ("NumberBinaries", "SourceType", "HubbleFlow"):
                        raise ValueError(f"Metadata '{k}' cannot be changed by an update "
                                         f"(file: {metadata_grp.attrs[k]!r}, new: {v!r}).")
                    if not overwrite:
                        raise ValueError(f"Metadata attribute '{k}' already exists with a different value "
                                         f"({metadata_grp.attrs[k]!r} vs {v!r}). Use update_replace=True to replace it.")
                meta_to_write[k] = v

        # ---- write
        if updating:
            for col in cols_binaries:
                if col in binaries:
                    del binaries[col]
                _write_column(binaries, col, new_columns[col])
            if cols_astro:
                astro_grp = hdf.require_group("Astro")
                for col in cols_astro:
                    if col in astro_grp:
                        del astro_grp[col]
                    _write_column(astro_grp, col, new_astro_columns[col])
            for k, v in meta_to_write.items():
                try:
                    metadata_grp.attrs[k] = v
                except TypeError:
                    metadata_grp.attrs[k] = str(v)
            metadata_grp.attrs["DateUpdate"] = _now_utc()

        # ---- read back
        out_data = _read_group(binaries)
        out_meta: dict = {}
        for k, v in metadata_grp.attrs.items():
            out_meta[str(k)] = v.decode("utf-8") if isinstance(v, (bytes, bytearray, np.bytes_)) else v
        astro_grp_read = hdf.get("Astro")
        out_astro_data = _read_group(astro_grp_read) if isinstance(astro_grp_read, h5py.Group) else None

    if updating:
        print(f"HDF5 file '{hdf5_path}' updated successfully.")
        readme_path = hdf5_path.replace(".hdf5", "_readme.md")
        write_hdf5_readme(hdf5_path, output_readme_path=readme_path)
        print(f"updated readme file saved to {readme_path}.")

    return out_data, out_meta, out_astro_data


def _read_group_column(ds: h5py.Dataset):
    if ds.dtype.kind in ("S", "O"):
        return np.asarray(ds.asstr()[()], dtype=str)
    unit = ds.attrs.get("unit", None)
    vals = ds[()]
    if unit is None or unit == "None":
        return vals
    return u.Quantity(vals, u.Unit(str(unit)), dtype=vals.dtype)


def _same_column(a, b) -> bool:
    """True if two columns hold the same values (units converted)."""
    try:
        if isinstance(a, u.Quantity) or isinstance(b, u.Quantity):
            a = u.Quantity(a)
            b = u.Quantity(b).to(a.unit)
            return bool(np.array_equal(a.value, b.value, equal_nan=True))
        return bool(np.array_equal(np.asarray(a).astype(str), np.asarray(b).astype(str)))
    except Exception:
        return False

########################################################################################################
def write_hdf5_readme(
    hdf5_path: str, 
    output_readme_path: str = None
) -> str:
    """
    Generate and write a Markdown README describing an HDF5 file produced by
    save_to_hdf5(data: QTable, user_metadata: dict, output_file: str, source_type: str).

    The README includes:
      - Overview and catalog size
      - Structure tree
      - Binaries datasets table (name, dtype, shape, unit attribute)
      - Metadata group attributes and items
        - Special handling: 'Description' attribute is rendered as Markdown text
      - Root (/) attributes
      - Quick-start code snippet and conventions

    Args:
        hdf5_path: Path to the .hdf5 file
        output_readme_path: Optional output README path. Defaults to f"{hdf5_path}_readme.md"

    Returns:
        The path to the written README file.
    """

    def _decode_if_bytes(val):
        if isinstance(val, (bytes, bytearray, np.bytes_)):
            try:
                return val.decode("utf-8")
            except Exception:
                return str(val)
        return val

    def _fmt_scalar(val, max_len=200):
        val = _decode_if_bytes(val)
        try:
            if isinstance(val, (np.bool_, bool)):
                return "true" if bool(val) else "false"
            if isinstance(val, (np.integer, int)):
                return str(int(val))
            if isinstance(val, (np.floating, float)):
                if math.isnan(val):
                    return "NaN"
                return repr(float(val))
            if isinstance(val, (list, tuple, np.ndarray)):
                if isinstance(val, np.ndarray):
                    val = val.tolist()
                s = json.dumps(val)
                return s if len(s) <= max_len else s[: max_len - 1] + "…"
            s = str(val)
            return s if len(s) <= max_len else s[: max_len - 1] + "…"
        except Exception:
            return str(val)

    def _dtype_str(dt):
        try:
            return str(dt)
        except Exception:
            return repr(dt)

    if not os.path.exists(hdf5_path):
        raise FileNotFoundError(f"HDF5 file not found: {hdf5_path}")

    created_with_expected_layout = True
    binaries_info = []
    astro_info = []  # Info about datasets in the optional Astro group
    metadata_kv = []   # List of (key, formatted_value) except 'Description'
    description_md = None  # Special-cased Markdown text for 'Description'
    root_attrs = []
    N = None

    with h5py.File(hdf5_path, "r") as hdf:
        # Root attributes
        for k, v in hdf.attrs.items():
            root_attrs.append((str(k), _fmt_scalar(v)))
        root_attrs.sort(key=lambda kv: kv[0].lower())

        has_binaries = "Binaries" in hdf
        has_metadata = "Metadata" in hdf
        has_astro = "Astro" in hdf
        if not (has_binaries and has_metadata):
            created_with_expected_layout = False

        # Binaries info
        if has_binaries and isinstance(hdf["Binaries"], h5py.Group):
            for name, obj in hdf["Binaries"].items():
                if isinstance(obj, h5py.Dataset):
                    unit_attr = obj.attrs.get("unit", None)
                    unit = _decode_if_bytes(unit_attr) if unit_attr is not None else ""
                    binaries_info.append(
                        {
                            "name": name,
                            "kind": "dataset",
                            "shape": "x".join(map(str, obj.shape)) if obj.shape else "scalar",
                            "dtype": _dtype_str(obj.dtype),
                            "unit": str(unit) if unit is not None else "",
                        }
                    )
                else:
                    binaries_info.append(
                        {"name": name, "kind": "group", "shape": "", "dtype": "", "unit": ""}
                    )
            binaries_info.sort(key=lambda x: (x["kind"] != "dataset", x["name"].lower()))

            # Infer N from first dataset
            for entry in binaries_info:
                if entry["kind"] == "dataset":
                    shape_str = entry["shape"]
                    try:
                        if shape_str and shape_str != "scalar":
                            N = int(shape_str.split("x")[0])
                            break
                    except Exception:
                        pass

        # Astro group info (optional, no unit/column validation applied when writing)
        if has_astro and isinstance(hdf["Astro"], h5py.Group):
            for name, obj in hdf["Astro"].items():
                if isinstance(obj, h5py.Dataset):
                    unit_attr = obj.attrs.get("unit", None)
                    unit = _decode_if_bytes(unit_attr) if unit_attr is not None else ""
                    astro_info.append(
                        {
                            "name": name,
                            "kind": "dataset",
                            "shape": "x".join(map(str, obj.shape)) if obj.shape else "scalar",
                            "dtype": _dtype_str(obj.dtype),
                            "unit": str(unit) if unit is not None else "",
                        }
                    )
                else:
                    astro_info.append(
                        {"name": name, "kind": "group", "shape": "", "dtype": "", "unit": ""}
                    )
            astro_info.sort(key=lambda x: (x["kind"] != "dataset", x["name"].lower()))

        # Metadata group attributes and items
        if has_metadata and isinstance(hdf["Metadata"], h5py.Group):
            meta = hdf["Metadata"]

            # Attributes: special-case 'Description'
            for k, v in meta.attrs.items():
                key = str(k)
                if key == "Description":
                    # Attempt to extract a Markdown string:
                    # Expectation: a 1-element list/array with a string containing markdown and newlines.
                    raw = v
                    try:
                        # Normalize potential numpy arrays/lists
                        if isinstance(raw, np.ndarray):
                            raw = raw.tolist()
                        if isinstance(raw, (list, tuple)):
                            flat = []
                            for el in raw:
                                if isinstance(el, np.ndarray):
                                    el = el.tolist()
                                if isinstance(el, (list, tuple)):
                                    flat.extend(el)
                                else:
                                    flat.append(el)
                            if len(flat) == 1:
                                description_md = str(_decode_if_bytes(flat[0]))
                            else:
                                description_md = "\n".join(str(_decode_if_bytes(x)) for x in flat)
                        else:
                            description_md = str(_decode_if_bytes(raw))
                    except Exception:
                        # Fallback to formatted scalar if anything goes wrong
                        description_md = str(_fmt_scalar(raw))
                else:
                    metadata_kv.append((key, _fmt_scalar(v)))

            # Shallow enumeration of items under Metadata (if any datasets/groups)
            for name, obj in meta.items():
                if isinstance(obj, h5py.Dataset):
                    unit_attr = obj.attrs.get("unit", None)
                    unit = _decode_if_bytes(unit_attr) if unit_attr is not None else ""
                    metadata_kv.append(
                        (
                            f"{name} (dataset)",
                            f"shape={obj.shape} dtype={_dtype_str(obj.dtype)}" + (f" unit={unit}" if unit else ""),
                        )
                    )
                elif isinstance(obj, h5py.Group):
                    metadata_kv.append((f"{name} (group)", "group"))

            #metadata_kv.sort(key=lambda kv: kv[0].lower())
            desired_order = d.METADATA
            order_idx = {k.lower(): i for i, k in enumerate(desired_order)}

            # Sort: known keys in desired_order first (by their rank), then others alphabetically
            metadata_kv.sort(
                key=lambda kv: (order_idx.get(kv[0].lower(), float("inf")), kv[0].lower())
            )

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S %Z")
    fname = os.path.basename(hdf5_path)

    buf = io.StringIO()
    buf.write(f"# {fname} — HDF5 Catalog README\n\n")
    buf.write(f"_Auto-generated from catalog_maker.py on {now}_\n\n")

    buf.write("## Overview\n")
    if created_with_expected_layout:
        groups_str = "Binaries (per-row datasets), Metadata (file/catalog metadata)"
        if astro_info:
            groups_str += ", Astro (additional astrophysical data, per-row, no validation applied)"
        buf.write(f"- Top-level groups: {groups_str}\n")
    else:
        buf.write("- Note: File does not strictly match the expected layout (Binaries + Metadata groups).\n")
    if N is not None:
        buf.write(f"- Number of entries (rows): {N}\n")
    buf.write("- Each dataset in Binaries may carry a 'unit' attribute. Always read it.\n\n")

    buf.write("## Quick start\n")
    buf.write("```python\n")
    buf.write("import h5py\n")
    buf.write("import pandas as pd\n\n")
    buf.write(f"path = '{fname}'\n")
    buf.write("with h5py.File(path, 'r') as f:\n")
    buf.write("    bins = f.get('Binaries')\n")
    buf.write("    if bins is None:\n")
    buf.write("        raise RuntimeError('Binaries group not found')\n")
    buf.write("    units = {}\n")
    buf.write("    for name, ds in bins.items():\n")
    buf.write("        unit = ds.attrs.get('unit')\n")
    buf.write("        if isinstance(unit, (bytes, bytearray)):\n")
    buf.write("            unit = unit.decode('utf-8', errors='ignore')\n")
    buf.write("        units[name] = unit or ''\n")
    buf.write("    data = {name: ds[()] for name, ds in bins.items() if hasattr(ds, '__array__')}\n")
    buf.write("df = pd.DataFrame(data)\n")
    buf.write("print(df.shape)\n")
    buf.write("print('Units:', units)\n")
    buf.write("```\n\n")

    buf.write("## Structure\n")
    buf.write("```\n/\n")
    if binaries_info:
        buf.write("├── Binaries\n")
        for entry in binaries_info:
            if entry["kind"] == "dataset":
                buf.write(f"│   ├── {entry['name']}\n")
        if astro_info:
            buf.write("├── Astro\n")
            for entry in astro_info:
                if entry["kind"] == "dataset":
                    buf.write(f"│   ├── {entry['name']}\n")
        buf.write("└── Metadata\n")
    else:
        buf.write("└── (Groups not enumerated)\n")
    buf.write("```\n\n")

    if binaries_info:
        buf.write("## Binaries datasets\n")
        buf.write("Name | dtype | shape | unit\n")
        buf.write("--- | --- | --- | ---\n")
        for entry in binaries_info:
            if entry["kind"] != "dataset":
                continue
            name = entry["name"]
            dtype = entry["dtype"].replace("|", "\\|")
            shape = entry["shape"]
            unit = (entry["unit"] or "").replace("|", "\\|")
            buf.write(f"{name} | {dtype} | {shape} | {unit}\n")
        buf.write("\n")

    if astro_info:
        buf.write("## Astro datasets\n")
        buf.write("Note: No column-name or unit validation is applied to Astro data.\n\n")
        buf.write("Name | dtype | shape | unit\n")
        buf.write("--- | --- | --- | ---\n")
        for entry in astro_info:
            if entry["kind"] != "dataset":
                continue
            name = entry["name"]
            dtype = entry["dtype"].replace("|", "\\|")
            shape = entry["shape"]
            unit = (entry["unit"] or "").replace("|", "\\|")
            buf.write(f"{name} | {dtype} | {shape} | {unit}\n")
        buf.write("\n")

    # Metadata with special 'Description' handling
    buf.write("## Metadata\n\n")
    if description_md:
        buf.write("### Description\n")
        # Render the markdown description as-is for nice formatting
        buf.write(f"{description_md}\n\n")

    if metadata_kv:
        for k, v in metadata_kv:
            buf.write(f"- {k}: {v}\n")
    else:
        if not description_md:
            buf.write("- (No Metadata attributes found)\n")
    buf.write("\n")

    if root_attrs:
        buf.write("## Root (/) attributes\n")
        for k, v in root_attrs:
            buf.write(f"- {k}: {v}\n")
        buf.write("\n")

    buf.write("## Conventions and notes\n")
    buf.write("- Row alignment: index i across all datasets refers to the same binary/system.\n")
    buf.write("- String columns: missing values may be stored as empty strings ('').\n")
    buf.write("- Frames: 'SourceFrame' indicates rest-frame; 'SSBFrame' indicates observer-frame (Solar System Barycenter).\n")
    buf.write("- Typical redshift relations (verify with your Metadata and units):\n")
    buf.write("  - M_SSB = (1 + z) x M_source\n")
    buf.write("  - f_SSB = f_source / (1 + z)\n")
    buf.write("  - t_SSB = (1 + z) x t_source\n")
    buf.write("- Always use the exact units from each dataset's 'unit' attribute before combining quantities.\n")

    readme_content = buf.getvalue()
    if output_readme_path is None:
        output_readme_path = f"{hdf5_path}_readme.md"

    out_dir = os.path.dirname(os.path.abspath(output_readme_path))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    with open(output_readme_path, "w", encoding="utf-8") as f:
        f.write(readme_content)

    return output_readme_path

########################################################################################################
def plot_hdf5_content(
    hdf5_file: str
) -> str:
    """
    Corner plot of the numeric datasets in the Binaries group of an HDF5 catalogue.
    The figure is saved next to the file, with extension .pdf.

    Args:
        hdf5_file (str): Path to the HDF5 file
    Returns:
        str: path of the saved figure.
    """
    data_dict = {}
    with h5py.File(hdf5_file, 'r') as hdf:
        print(f"Datasets in {hdf5_file}:")
        for dataset in hdf.keys():
            print(f"  - {dataset}")
            if dataset == "Binaries":
                for k, ds in hdf[dataset].items():
                    unit = ds.attrs.get("unit", "")
                    print(f"    - {k} [{unit}]")
                    if ds.dtype.kind not in ("f", "i", "u"):
                        continue  # strings (ID, PopulationFlag) cannot be plotted
                    values = ds[()]
                    if np.all(values == values[0]) if len(values) else True:
                        continue  # constant columns make degenerate histograms
                    data_dict[f"{k}[{unit}]"] = values
            if dataset == "Metadata":
                for k in hdf[dataset].attrs.keys():
                    print(f"    - {k}")

    df = pd.DataFrame(data_dict)

    print("Plotting...")
    pairplot = sns.pairplot(df, kind='hist', corner=True)

    for ax in pairplot.axes.flatten():
        if ax is not None:
            ax.set_xlabel(ax.get_xlabel(), fontsize=20)
            ax.set_ylabel(ax.get_ylabel(), fontsize=20, labelpad=150)
            ax.xaxis.label.set_rotation(45)
            ax.yaxis.label.set_rotation(45)

    plt.tight_layout()

    figname = os.path.splitext(hdf5_file)[0] + ".pdf"
    plt.savefig(figname)
    plt.close("all")
    print(figname, "saved.")
    return figname

########################################################################################################
########################################################################################################
def extract_units(
    data: QTable
) -> None:
    '''
    Extract physical units from column names in an astropy QTable and rename columns.

    Units must be specified in square brackets at the end of each column name, e.g., 'Time[s]'.
    Raises ValueError if any column is missing a unit.
    
    Parameters:
        data (QTable): Input QTable with column names that must include units.
    '''
    # Note on pattern recognition:
    # | Pattern      | Meaning                                                                                                                                                                                                                            |
    # | ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
    # | `\s*`        | Zero or more whitespace characters at the start (allowing spaces before `[`). Example: `"Mass [Msun]"`.                                                                                                                            |
    # | `\[`         | A literal opening square bracket `[`. Since `[` is special in regex, we escape it: `\[`                                                                                                                                            |
    # | `([^\[\]]*)` | **Capturing group**: this captures the text inside the brackets. `[^...]` means: match anything except these characters (`[` or `]`). So: match any character that is *not* `[` or `]`, all char also empty (`*`). |
    # | `\]`         | A literal closing square bracket `]`. Again, escaped as `\]`.                                                                                                                                                                      |
    # | `$`          | End of the string. This ensures that the `[unit]` must be at the end of the column name.             
    #
                                                                                                      
    pattern = re.compile(r"\s*\[([^\[\]]*)\]$")
    units = {}

    for col in data.colnames:
        match = pattern.search(col)
        if not match:
            raise ValueError(f"Missing unit in column header: '{col}'. All columns must specify units, e.g. 'Mass[Msun]'.")
        
        unit_str = match.group(1).strip()  # Extract inside brackets

        if unit_str == '':
            unit = u.dimensionless_unscaled 
        else:
            try:
                unit = u.Unit(unit_str)
            except ValueError as e:
                raise ValueError(f"Invalid unit '{unit_str}' in column '{col}': {e}")
        
        clean_name = pattern.sub("", col).strip()
        units[clean_name] = unit
        data.rename_column(col, clean_name)

    for var in units.keys():
        if VERBOSE:
            print(f"{var}: {type(data[var][0])}")
        if isinstance(data[var][0], str):
            continue
        else:
            if VERBOSE:
                print(f"Applying unit '{units[var]}' to column '{var}'")
            values = np.asarray(data[var])
            if values.dtype.kind in ("i", "u") and units[var] == u.dimensionless_unscaled:
                # keep integer columns (e.g. ID) as integers: a plain multiplication would turn them into floats
                data[var] = u.Quantity(values, units[var], dtype=values.dtype)
            else:
                data[var] *= units[var]

########################################################################################################
def read_data_file(
    file_path: str, 
) -> QTable:
    """
    Read a data file (ASCII or HDF5) and return it as an astropy QTable.

    Args:
        file_path (str): Path to the input data file.

    Returns:
        QTable: Loaded data as an astropy QTable.
    """

    if file_path is None or not os.path.isfile(file_path):
        raise ValueError(f"File {file_path} does not exist.")

    _, ext = os.path.splitext(file_path)
    ext = ext.lower()

    if ext in ['.hdf5', '.h5']:
        try:
            # Try reading HDF5 file with pandas
            df = pd.read_hdf(file_path)
            table = QTable.from_pandas(df)
            return table
        except Exception as e:
            print(f"Pandas read_hdf failed: {e}\nFalling back to h5py...")

            # Fallback: read with h5py
            with h5py.File(file_path, 'r') as f:
                columns = {}
                for key in f.keys():
                    data = f[key][:]
                    if VERBOSE:
                        print(f"Reading dataset '{key}' with shape {data.shape} and dtype {data.dtype}")
                    if isinstance(data, np.ndarray) and data.ndim == 1:
                        columns[key] = data
                    elif np.isscalar(data):
                        print(f"Warning: Scalar dataset '{key}' found. Converting to single-element array.")
                        columns[key] = [data]
                    elif isinstance(data, np.ndarray) and data.ndim == 2:
                        if data.shape[1] == 1:
                            columns[key] = data[:, 0]
                        else:
                            print(f"Warning: 2D dataset '{key}' found. Splitting into multiple columns.")
                            for i in range(data.shape[1]):
                                columns[f"{key}_{i}"] = data[:, i]
                table = QTable(columns)
                return table
    else:
        # ASCII file
        delimiter = guess_delimiter(file_path)

        if has_header(file_path, delimiter):
            # If we detected a regex delimiter (e.g. multiple spaces)
            if delimiter == r'\s+':
                table = ascii.read(file_path, format='basic', delimiter=None, guess=False)
            else:
                table = QTable.read(file_path, format='ascii', delimiter=delimiter, guess=False)
        else:
            # If we detected a regex delimiter (e.g. multiple spaces)
            if delimiter == r'\s+':
                table = ascii.read(file_path, format='no_header', delimiter=None, guess=False)
            else:
                table = QTable.read(file_path, format='ascii.no_header', delimiter=delimiter, guess=False)

    # ensure QTable
    if not isinstance(table, QTable):
        table = QTable(table)

    return table

########################################################################################################
def guess_delimiter(
    file_path: str
) -> str:
    """
    Try to guess the delimiter of an ASCII file using csv.Sniffer and heuristics.
    
    Args:
        file_path (str): Path to file.
        
    Returns:
        str: Detected delimiter.
    """
    with open(file_path, 'r') as f:
        lines = []
        for line in f:
            if line.strip() and not line.startswith('#'):
                lines.append(line)
            if len(lines) >= 5:
                break
        sample = ''.join(lines)
    
    # First try csv.Sniffer
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t| ")
        delimiter = dialect.delimiter
        if delimiter == ' ':
            if re.search(r'  +', sample):
                return r'\s+'
            else:
                return ' '
        return delimiter
    except csv.Error:
        # Sniffer failed, fallback to manual heuristics
        delimiters = [',', '\t', ';', '|', ' ']
        counts = {d: sample.count(d) for d in delimiters}

        if counts['\t'] > 0:
            return '\t'
        elif counts[','] > 0:
            return ','
        elif counts[';'] > 0:
            return ';'
        elif counts['|'] > 0:
            return '|'
        elif re.search(r'  +', sample):
            return r'\s+'
        else:
            return ' '

########################################################################################################
def has_header(
    file_path: str, 
    delimiter: str = r"\s+"
) -> bool:
    """
    Heuristic to determine if an ASCII file has a header line.
    Args:
        file_path (str): Path to the ASCII file.
        delimiter (str): Delimiter used in the file (default: whitespace).
    Returns:
        bool: True if a header is detected, False otherwise.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        first_line = f.readline().strip()

    # 1. Empty line? Then no header
    if not first_line:
        return False

    # 2. If line has non-numeric tokens those are interpreted as header
    tokens = re.split(delimiter, first_line)
    non_numeric = 0
    for tok in tokens:
        try:
            float(tok)
        except ValueError:
            non_numeric += 1
    if non_numeric > 0:
        return True

    # Default: assume no header
    return False

########################################################################################################
def _join_description(lines: list) -> str:
    """Join the lines of a multi-line Description. The first line follows the opening quotes on
    the 'Description:' line; the indentation common to the following lines is removed, keeping
    their relative indentation (e.g. the indentation of a triple-quoted string in a notebook)."""
    if len(lines) <= 1:
        return '\n'.join(lines)
    return lines[0] + '\n' + textwrap.dedent('\n'.join(lines[1:]))


def parse_metadata_file(
    filepath: str
) -> dict:
    """
    Parse a metadata file and return a dictionary of metadata.
    metadata file format:
    Key: Value
    or
    Key = Value
    Lines starting with '#' are treated as comments and ignored (except inside Description).
    Values containing ';' are split into lists (e.g. 'Owners: Person1; Person2'); write '\\;' for a
    semicolon that is part of a value (e.g. 'References: Smith et al.\\; 2020').
    The Description can span multiple lines: enclose it in triple double quotes
    (Description: \"\"\"...\"\"\"), recommended, or in single double quotes (Description: "...", the
    description then ends at the first line ending with a double quote). Inside the Description,
    empty lines and lines starting with '#' are preserved, and so is the indentation of a line
    relative to the others: the indentation common to all lines after the first is removed (as
    textwrap.dedent does), so a Description written as an indented Python string gets no
    leading spaces.
    Parameters:
        filepath (str): Path to the metadata file.
    Returns:
        dict: Parsed metadata.
    """

    metadata_keys = d.METADATA

    metadata = {}
    with open(filepath, 'r', encoding='utf-8') as file:
        closing = None  # closing delimiter of the Description being collected ('"""' or '"')
        description_lines = []
        for raw_line in file:
            if closing is not None:
                line = raw_line.rstrip()
                if line.endswith(closing):
                    description_lines.append(line[: -len(closing)])
                    metadata['Description'] = [_join_description(description_lines)]
                    closing = None
                    description_lines = []
                else:
                    description_lines.append(line)
                continue

            line = raw_line.strip()
            if not line or line.startswith('#'):
                continue  # Skip empty lines and comments

            match = re.match(r'^(\w+)\s*[:=]\s*(.+)$', line)
            if match:
                key, value = match.groups()
                key = key.strip()
                value = value.strip()

                if key not in metadata_keys:
                    warnings.warn(f"Unrecognized key '{key}' in {filepath} file.")
                    continue

                if key == 'Description':
                    for delimiter in ('"""', '"'):
                        if value.startswith(delimiter):
                            break
                    else:
                        delimiter = None
                    if delimiter is not None:
                        body = value[len(delimiter):]
                        if body.endswith(delimiter) and len(body) >= len(delimiter):
                            # Description is all on one line
                            metadata['Description'] = body[: -len(delimiter)]
                        else:
                            description_lines.append(body)
                            closing = delimiter
                        continue

                # ';' separates list items; '\;' is a literal semicolon
                items = [v.strip().replace('\\;', ';') for v in re.split(r'(?<!\\);', value)]
                metadata[key] = items if len(items) > 1 else items[0]
            else:
                warnings.warn(f"Invalid line format: '{line}'")

    if closing is not None:
        raise ValueError(f"Description in {filepath} is not closed: add {closing} at the end of it.")

    return metadata


def parse_header_file(
    filepath: str, 
    source_type: str
) -> dict:
    """
    Parse a header file and return a dictionary of headers.
    header file format:
    Key: Value
    or
    Key = Value
    Lines starting with '#' are treated as comments and ignored.
    Parameters:
        filepath (str): Path to the header file.
        source_type (str): Type of the source to validate keys.
    Returns:
        dict: Parsed headers.
    """

    headers_keys = list(d.COLUMNS[source_type]["REQUIRED_COLUMNS"].keys()) + list(d.COLUMNS[source_type]["OPTIONAL_COLUMNS"].keys())
    headers = {}

    with open(filepath, 'r', encoding='utf-8') as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith('#'):
                continue  # Skip empty lines and comments

            match = re.match(r'^(\w+)\s*[:=]\s*(.+)$', line)
            if match:
                key, value = match.groups()
                key = key.strip()
                value = value.strip()

                if key not in headers_keys:
                    raise ValueError(f"Unrecognized key '{key}' in {filepath} file.")

                # Convert to list if value contains commas
                # if ',' in value:
                #     headers[key] = [v.strip() for v in value.split(',')]
                # else:
                headers[key] = value
            else:
                raise ValueError(f"Invalid line format: '{line}'")

    return headers

########################################################################################################
########################################################################################################
########################################################################################################
########################################################################################################
########################################################################################################
def EquatorialSSB_to_EclipticSSB(
    ra_rad: u.Quantity, 
    dec_rad: u.Quantity, 
    dist: u.Quantity, 
    equinox="J2000"
) -> tuple[u.Quantity, u.Quantity]:
    """
    Convert equatorial (RA, Dec) in radians to ecliptic (lon, lat) in radians.
    
    Parameters
    ----------
    ra_rad : float
        Right Ascension in radians
    dec_rad : float
        Declination in radians
    equinox : str, optional
        Equinox (default "J2000")
    
    Returns
    -------
    lon_rad : float
        Ecliptic longitude in radians
    lat_rad : float
        Ecliptic latitude in radians
    """
    coord_eq = SkyCoord(ra=ra_rad.to(u.rad), dec=dec_rad.to(u.rad), distance=dist, frame="icrs")
    coord_ecl = coord_eq.transform_to(BarycentricMeanEcliptic(equinox=equinox))
    
    return coord_ecl.lon.to(u.rad), coord_ecl.lat.to(u.rad)

def EquatorialSSB_to_EclipticGeocentric(
    ra_rad: u.Quantity, 
    dec_rad: u.Quantity, 
    dist: u.Quantity, 
    equinox="J2000"
) -> tuple[u.Quantity, u.Quantity]:
    """
    Convert equatorial (RA, Dec) in radians to ecliptic (lon, lat) in radians.
    
    Parameters
    ----------
    ra_rad : float
        Right Ascension in radians
    dec_rad : float
        Declination in radians
    equinox : str, optional
        Equinox (default "J2000")
    
    Returns
    -------
    lon_rad : float
        Ecliptic longitude in radians
    lat_rad : float
        Ecliptic latitude in radians
    """
    coord_eq = SkyCoord(ra=ra_rad.to(u.rad), dec=dec_rad.to(u.rad), distance=dist, frame="icrs")
    coord_ecl = coord_eq.transform_to(GeocentricTrueEcliptic(equinox=equinox))
    
    return coord_ecl.lon.to(u.rad), coord_ecl.lat.to(u.rad)

#########################################
def EclipticSSB_to_EquatorialSSB(
    lon_rad: u.Quantity, 
    lat_rad: u.Quantity, 
    dist: u.Quantity, 
    equinox="J2000"
) -> tuple[u.Quantity, u.Quantity]:
    """
    Convert ecliptic (lon, lat) in radians to equatorial (RA, Dec) in radians.
    
    Parameters
    ----------
    lon_rad : float
        Ecliptic longitude in radians
    lat_rad : float
        Ecliptic latitude in radians
    equinox : str, optional
        Equinox (default "J2000")
    
    Returns
    -------
    ra_rad : float
        Right Ascension in radians
    dec_rad : float
        Declination in radians
    """
    coord_ecl = SkyCoord(lon=lon_rad.to(u.rad), lat=lat_rad.to(u.rad), distance=dist, frame=BarycentricMeanEcliptic(equinox=equinox))
    coord_eq = coord_ecl.icrs

    return coord_eq.ra.to(u.rad), coord_eq.dec.to(u.rad)

#########################################
def EclipticGeocentric_to_EquatorialSSB(
    lon_rad: u.Quantity, 
    lat_rad: u.Quantity, 
    dist: u.Quantity, 
    equinox="J2000"
) -> tuple[u.Quantity, u.Quantity]:
    """
    Convert ecliptic (lon, lat) in radians to equatorial (RA, Dec) in radians.
    
    Parameters
    ----------
    lon_rad : float
        Ecliptic longitude in radians
    lat_rad : float
        Ecliptic latitude in radians
    equinox : str, optional
        Equinox (default "J2000")
    
    Returns
    -------
    ra_rad : float
        Right Ascension in radians
    dec_rad : float
        Declination in radians
    """
    coord_ecl = SkyCoord(lon=lon_rad.to(u.rad), lat=lat_rad.to(u.rad), distance=dist, frame=GeocentricTrueEcliptic(equinox=equinox))
    coord_eq = coord_ecl.icrs

    return coord_eq.ra.to(u.rad), coord_eq.dec.to(u.rad)

#########################################
def GalacticSSB_to_EquatorialSSB(
    l_rad: u.Quantity, 
    b_rad: u.Quantity, 
    dist: u.Quantity
) -> tuple[u.Quantity, u.Quantity, u.Quantity]:
    """
    Convert Galactic coordinates (l, b) [radians] to
    Equatorial coordinates (RA, Dec) [radians] in ICRS.

    Parameters
    ----------
    l_rad : float
        Galactic longitude in radians.
    b_rad : float
        Galactic latitude in radians.
    dist : float
        Distance in kpc.


    Returns
    -------
    ra_rad : float
        Right Ascension in radians.
    dec_rad : float
        Declination in radians.
    dist : float
        Distance in Mpc.
    """
    g = SkyCoord(l=l_rad.to(u.rad), b=b_rad.to(u.rad), distance=dist, frame="galactic")
    eq = g.icrs

    ra = eq.ra.to(u.rad).value * u.rad
    dec = eq.dec.to(u.rad).value * u.rad
    D = eq.distance.to(u.Mpc).value * u.Mpc

    return ra, dec, D

#########################################
def GalactocentricCartesian_to_EquatorialSSB(
    x: u.Quantity, 
    y: u.Quantity, 
    z: u.Quantity
) -> tuple[u.Quantity, u.Quantity]:
    """
    Convert a Cartesian position (x,y,z) relative to the Galactic center
    into Equatorial coordinates (RA, Dec) [radians], assuming
    the Solar System barycenter is the observing location.

    Parameters
    ----------
    x, y, z : float
        Position in Galactocentric Cartesian coordinates [kpc].

    Returns
    -------
    ra_rad : float
        Right Ascension in radians.
    dec_rad : float
        Declination in radians.
    distance_kpc : float
        Distance to the object from the Sun in kpc.
    """
    # Define position in Galactocentric frame
    gc = SkyCoord(x=x.to(u.kpc), y=y.to(u.kpc), z=z.to(u.kpc), frame=Galactocentric())

    # Convert to ICRS (RA, Dec)
    icrs = gc.icrs

    return icrs.ra.to(u.rad), icrs.dec.to(u.rad), icrs.distance.to(u.Mpc)

#########################################
def GalactocentricCartesian_to_EclipticSSB(
    x: u.Quantity, 
    y: u.Quantity, 
    z: u.Quantity
) -> tuple[u.Quantity, u.Quantity]:
    """
    Convert a Cartesian position (x,y,z) relative to the Galactic center
    into Ecliptic coordinates (Lon, Lat) [radians], assuming
    the Solar System barycenter is the observing location.

    Parameters
    ----------
    x, y, z : float
        Position in Galactocentric Cartesian coordinates [kpc].

    Returns
    -------
    lon_rad : float
        Ecliptic Longitude in radians.
    lat_rad : float
        Ecliptic Latitude in radians.
    distance_kpc : float
        Distance to the object from the Sun in kpc.
    """
    # Define position in Galactocentric frame
    gc = SkyCoord(x=x.to(u.kpc), y=y.to(u.kpc), z=z.to(u.kpc), frame=Galactocentric())

    # Convert to Ecliptic (Lon, Lat)
    ecl = gc.transform_to(BarycentricMeanEcliptic(equinox="J2000"))

    return ecl.lon.to(u.rad), ecl.lat.to(u.rad), ecl.distance.to(u.Mpc)

#########################################
def EquatorialSSB_to_GalactocentricCartesian(
    ra_rad: u.Quantity, 
    dec_rad: u.Quantity, 
    dist: u.Quantity,
    ) -> tuple[u.Quantity, u.Quantity, u.Quantity]:
    """
    Convert equatorial (ICRS) coordinates to Galactocentric Cartesian coordinates.

    Parameters
    ----------
    ra_deg : float or array-like
        Right ascension in degrees.
    dec_deg : float or array-like
        Declination in degrees.
    distance_kpc : float or array-like
        Distance in kiloparsecs.

    Returns
    -------
    tuple of float or array-like
        (x, y, z) Galactocentric coordinates in kpc.
    """
    icrs_coord = SkyCoord(
        ra=ra_rad.to(u.rad),
        dec=dec_rad.to(u.rad),
        distance=dist.to(u.kpc),
        frame="icrs",
    )

    galcen_frame = Galactocentric()

    galcen = icrs_coord.transform_to(galcen_frame)

    return galcen.x.to(u.kpc), galcen.y.to(u.kpc), galcen.z.to(u.kpc)

