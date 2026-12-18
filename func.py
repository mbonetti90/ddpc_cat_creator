import warnings
import pandas as pd
import seaborn as sns
import h5py
import matplotlib.pyplot as plt
import numpy as np
import math
import re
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

            if not isinstance(data[column], u.Quantity) and not isinstance(data[column][0], str):
                raise ValueError(f"Column '{column}' must be a Quantity with units or a string.")

            actual_unit = data[column].unit    
            if actual_unit is None and isinstance(data[column][0], str):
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
# Helper function for the eccentricity check to keep the code clean
def _eccentricity_is_zero_or_absent(data):
    """Checks if 'Eccentricity' is absent or all its values are 0."""
    if "Eccentricity" not in data.colnames:
        return True
    # Assumes data["Eccentricity"] is a pandas Series or numpy array
    return (data["Eccentricity"] == 0).all()

def validate_and_complete_data(
    data: QTable, 
    user_metadata: dict, 
    source_type: str,
    rng: np.random.RandomState | None = None,
) -> tuple[QTable, dict]:
    """
    Completes missing optional astrophysical quantities in the QTable data
    for a given source type by inferring or generating them.

    Args:
        data (QTable): Input QTable with existing data
        user_metadata (dict): metadata of the catalogue
        source_type (str): The type of source to guide optional column completion
        rng (np.random.RandomState, optional): random generator used to sample missing optional
            columns. If None, the global numpy random state is used.

    Returns:
        QTable: The completed data table

    
    Raises:
        ValueError: If required columns are missing or units are incorrect
    """ 

    ##########################################################################################
    # check for source type
    if source_type not in d.SOURCE_TYPE:
        raise ValueError(f"Selected source type {source_type} is not supported. Choose among: {d.SOURCE_TYPE}")
    
    ##########################################################################################
    # check for CommonDatasetName entry in metadata
    if 'CommonDatasetName' not in user_metadata:
        raise ValueError(f"Entry 'CommonDatasetName' is required in metadata (e.g., 'mojito-light', 'mojito-heavy').")


    ##########################################################################################
    # check for metadata entries

    if 'NumberBinaries' in user_metadata and str(user_metadata['NumberBinaries']) != str(len(data)):
        warnings.warn(f"NumberBinaries={user_metadata['NumberBinaries']} in metadata, but the data has {len(data)} rows: using {len(data)}.")
    user_metadata['NumberBinaries'] = len(data)
    if 'SourceType' in user_metadata and user_metadata['SourceType'] != source_type:
        raise ValueError(f"SourceType '{user_metadata['SourceType']}' in metadata differs from the selected source type '{source_type}'.")
    user_metadata['SourceType'] = source_type

    sky = str(user_metadata.get('SkyCoordinateSystem', '')).strip()
    allowed_sky = {'equatorial': 'Equatorial', 'ecliptic': 'Ecliptic'}
    if sky.lower() not in allowed_sky:
        raise ValueError(f"SkyCoordinateSystem must be one of {list(allowed_sky.values())} in metadata, got '{sky}'.")
    user_metadata['SkyCoordinateSystem'] = allowed_sky[sky.lower()]
    if 'LISA_EPOCH_TCB' not in user_metadata:
        user_metadata['LISA_EPOCH_TCB'] = LISA_EPOCH_TCB  # Add epoch info
    if 'DateCreation' not in user_metadata:
        user_metadata['DateCreation'] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S %Z")

    for usr_head in user_metadata.keys():
        if usr_head not in d.METADATA:
            raise ValueError(f"Wrong entry:'{usr_head}' in metadata.")
    
    ################################################################
    P1 = d.COLUMNS[source_type]["REQUIRED_COLUMNS"]
    P2 = d.COLUMNS[source_type]["OPTIONAL_COLUMNS"]

    # Check for missing required columns, if those can be evaluated from other columns, remove them from the list of missing columns
    missing_columns = [col for col in P1 if col not in data.colnames]

    # Evaluate if binaries are circular and if Redshift is available
    is_circular = _eccentricity_is_zero_or_absent(data)
    has_redshift = "LuminosityDistance" in data.colnames or "Redshift" in data.colnames

    if ("LuminosityDistance" in missing_columns 
        and "Redshift" in data.colnames
    ):
        missing_columns.remove("LuminosityDistance")
        warnings.warn("LuminosityDistance will be evaluated from Redshift.")

    # Check for missing OrbitalFrequencySourceFrame
    if "OrbitalFrequencySourceFrame" in missing_columns:
        # Path 1: From SSB frame (requires Redshift)
        if has_redshift and "OrbitalFrequencySSBFrame" in data.colnames:
            missing_columns.remove("OrbitalFrequencySourceFrame")
            warnings.warn("OrbitalFrequencySourceFrame will be derived from OrbitalFrequencySSBFrame and Redshift.")
        
        # Path 2: From GW frequency in circular orbit (can be from either frame)
        elif is_circular:
            if "GW22FrequencySourceFrame" in data.colnames:
                missing_columns.remove("OrbitalFrequencySourceFrame")
                warnings.warn("OrbitalFrequencySourceFrame will be derived from GW22FrequencySourceFrame (assuming circular orbit).")
            elif has_redshift and "GW22FrequencySSBFrame" in data.colnames:
                missing_columns.remove("OrbitalFrequencySourceFrame")
                warnings.warn("OrbitalFrequencySourceFrame will be derived from GW22FrequencySSBFrame and Redshift (assuming circular orbit).")

    # Check for missing GW22FrequencySourceFrame
    if "GW22FrequencySourceFrame" in missing_columns:
        # Path 1: From SSB frame (requires Redshift)
        if has_redshift and "GW22FrequencySSBFrame" in data.colnames:
            missing_columns.remove("GW22FrequencySourceFrame")
            warnings.warn("GW22FrequencySourceFrame will be derived from GW22FrequencySSBFrame and Redshift.")

        # Path 2: From Orbital frequency in circular orbit
        elif is_circular and "OrbitalFrequencySourceFrame" in data.colnames:
            missing_columns.remove("GW22FrequencySourceFrame")
            warnings.warn("GW22FrequencySourceFrame will be derived from OrbitalFrequencySourceFrame (assuming circular orbit).")
    
    ##################################################################################################################

    if ("PrimaryMassSourceFrame" in missing_columns 
        and "PrimaryMassSSBFrame" in data.colnames
    ):
        missing_columns.remove("PrimaryMassSourceFrame")
        warnings.warn("PrimaryMassSourceFrame not present, will use PrimaryMassSSBFrame.")

    if ("SecondaryMassSourceFrame" in missing_columns 
        and "SecondaryMassSSBFrame" in data.colnames
    ):
        missing_columns.remove("SecondaryMassSourceFrame")
        warnings.warn("SecondaryMassSourceFrame not present, will use SecondaryMassSSBFrame.")

    if ("PrimarySpinParameter" in missing_columns 
        and "PrimarySpinCompZ" in data.colnames
    ):
        missing_columns.remove("PrimarySpinParameter")
        warnings.warn("PrimarySpinCompZ will be used assuming aligned spins.")

    if ("SecondarySpinParameter" in missing_columns 
        and "SecondarySpinCompZ" in data.colnames
    ):
        missing_columns.remove("SecondarySpinParameter")
        warnings.warn("SecondarySpinCompZ will be used assuming aligned spins.")

    ##################################################################################################################
    if source_type in ["StellarBinaryWDWD"]:
        if "GW22FrequencyDerivativeSourceFrame" in missing_columns:
            missing_columns.remove("GW22FrequencyDerivativeSourceFrame")
            warnings.warn("GW22FrequencyDerivativeSourceFrame will be derived from leading order fdot formula assuming circular orbit.")

    ##################################################################################################################
    ##################################################################################################################
    # throw error if we are missing required columns that cannot be derived from other columns, otherwise print warnings for the ones that can be derived

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    missing_columns_op = [col for col in P2 if col not in data.colnames]
    if missing_columns_op:
        warnings.warn(f"Optional columns not provided: {missing_columns_op}")

    ##################################################################################################################
    ##################################################################################################################

    # Add Redshift if missing: zero for (galactic) WD-WD, otherwise from LuminosityDistance
    if "Redshift" not in data.colnames and source_type == "StellarBinaryWDWD":
        data["Redshift"] = np.zeros(len(data)) * u.dimensionless_unscaled
    if ("Redshift" not in data.colnames 
        and "LuminosityDistance" in data.colnames
    ):
        data["Redshift"] = dL_to_z_interp(data["LuminosityDistance"].to_value(u.Mpc)) * u.dimensionless_unscaled

    # Add LuminosityDistance if missing and Redshift is available
    if ("LuminosityDistance" not in data.colnames 
        and "Redshift" in data.colnames
    ):
        data["LuminosityDistance"] = Planck15.luminosity_distance(data["Redshift"]).to("Mpc")

    ##################################################################################################################
    ##################################################################################################################

    # We loop until a full pass over the data makes no new columns.
    columns_added_in_pass = True
    while columns_added_in_pass:
        columns_added_in_pass = False

        # --- Priority 1: Derivations for circular orbits (f_gw = 2 * f_orb) ---
        # Use the pre-calculated 'is_circular' variable.
        if is_circular:
            # Try to derive Orbital from GW frequencies
            if "OrbitalFrequencySourceFrame" not in data.colnames and "GW22FrequencySourceFrame" in data.colnames:
                print("Deriving OrbitalFrequencySourceFrame from GW22FrequencySourceFrame (assuming circular orbit)...")
                data["OrbitalFrequencySourceFrame"] = data["GW22FrequencySourceFrame"] / 2
                columns_added_in_pass = True
                continue # Restart loop to re-evaluate what's available

            if "OrbitalFrequencySSBFrame" not in data.colnames and "GW22FrequencySSBFrame" in data.colnames:
                print("Deriving OrbitalFrequencySSBFrame from GW22FrequencySSBFrame (assuming circular orbit)...")
                data["OrbitalFrequencySSBFrame"] = data["GW22FrequencySSBFrame"] / 2
                columns_added_in_pass = True
                continue

            # Try to derive GW from Orbital frequencies
            if "GW22FrequencySourceFrame" not in data.colnames and "OrbitalFrequencySourceFrame" in data.colnames:
                print("Deriving GW22FrequencySourceFrame from OrbitalFrequencySourceFrame (assuming circular orbit)...")
                data["GW22FrequencySourceFrame"] = data["OrbitalFrequencySourceFrame"] * 2
                columns_added_in_pass = True
                continue

            if "GW22FrequencySSBFrame" not in data.colnames and "OrbitalFrequencySSBFrame" in data.colnames:
                print("Deriving GW22FrequencySSBFrame from OrbitalFrequencySSBFrame (assuming circular orbit)...")
                data["GW22FrequencySSBFrame"] = data["OrbitalFrequencySSBFrame"] * 2
                columns_added_in_pass = True
                continue

        # --- Priority 2: Redshift-based frame transformations (always hold true) ---
        if "Redshift" in data.colnames:
            # Derive Source Frame from SSB Frame
            if "OrbitalFrequencySourceFrame" not in data.colnames and "OrbitalFrequencySSBFrame" in data.colnames:
                print("Deriving OrbitalFrequencySourceFrame from OrbitalFrequencySSBFrame (using redshift)...")
                data["OrbitalFrequencySourceFrame"] = data["OrbitalFrequencySSBFrame"] * (1 + data["Redshift"])
                columns_added_in_pass = True
                continue

            if "GW22FrequencySourceFrame" not in data.colnames and "GW22FrequencySSBFrame" in data.colnames:
                print("Deriving GW22FrequencySourceFrame from GW22FrequencySSBFrame (using redshift)...")
                data["GW22FrequencySourceFrame"] = data["GW22FrequencySSBFrame"] * (1 + data["Redshift"])
                columns_added_in_pass = True
                continue

            # Derive SSB Frame from Source Frame
            if "OrbitalFrequencySSBFrame" not in data.colnames and "OrbitalFrequencySourceFrame" in data.colnames:
                print("Deriving OrbitalFrequencySSBFrame from OrbitalFrequencySourceFrame (using redshift)...")
                data["OrbitalFrequencySSBFrame"] = data["OrbitalFrequencySourceFrame"] / (1 + data["Redshift"])
                columns_added_in_pass = True
                continue
            
            if "GW22FrequencySSBFrame" not in data.colnames and "GW22FrequencySourceFrame" in data.colnames:
                print("Deriving GW22FrequencySSBFrame from GW22FrequencySourceFrame (using redshift)...")
                data["GW22FrequencySSBFrame"] = data["GW22FrequencySourceFrame"] / (1 + data["Redshift"])
                columns_added_in_pass = True
                continue

    # Add PolarAnglePrimarySpin if missing, assume aligned spins
    if ("PolarAnglePrimarySpin" not in data.colnames 
        and source_type in ["MBHB","StellarBinaryBHBH","StellarBinaryBHNS"]
    ):
        data["PolarAnglePrimarySpin"] = np.zeros(len(data)) * u.Unit("rad")

    # Add PolarAngleSecondarySpin if missing, assume aligned spins
    if ("PolarAngleSecondarySpin" not in data.colnames 
        and source_type in ["MBHB","StellarBinaryBHBH"]
    ):
        data["PolarAngleSecondarySpin"] = np.zeros(len(data)) * u.Unit("rad")

    # Add Eccentricity if missing
    if "Eccentricity" not in data.colnames:
        data["Eccentricity"] = np.zeros(len(data)) * u.Unit("")

    # Add masses in source frame if missing
    if ("PrimaryMassSourceFrame" not in data.colnames 
        and "PrimaryMassSSBFrame" in data.colnames 
        and "Redshift" in data.colnames
    ):
        data["PrimaryMassSourceFrame"] = data["PrimaryMassSSBFrame"]/(1+data["Redshift"])

    if ("SecondaryMassSourceFrame" not in data.colnames 
        and "SecondaryMassSSBFrame" in data.colnames 
        and "Redshift" in data.colnames
    ):
        data["SecondaryMassSourceFrame"] = data["SecondaryMassSSBFrame"]/(1+data["Redshift"])

    # Add masses in SSB frame if missing
    if ("PrimaryMassSSBFrame" not in data.colnames 
        and "PrimaryMassSourceFrame" in data.colnames 
        and "Redshift" in data.colnames
    ):
        data["PrimaryMassSSBFrame"] = data["PrimaryMassSourceFrame"]*(1+data["Redshift"])

    if ("SecondaryMassSSBFrame" not in data.colnames 
        and "SecondaryMassSourceFrame" in data.colnames 
        and "Redshift" in data.colnames
    ):
        data["SecondaryMassSSBFrame"] = data["SecondaryMassSourceFrame"]*(1+data["Redshift"])

    ##### Check Sky coordinates if those were already provided
    if user_metadata["SkyCoordinateSystem"] == "Equatorial":
        # convert ecliptic to equatorial
        if ("RightAscension" not in data.colnames or "Declination" not in data.colnames) and ("EclipticLongitude" in data.colnames and "EclipticLatitude" in data.colnames):
            print("Converting ecliptic to equatorial coordinates...")

            ra, dec = EclipticSSB_to_EquatorialSSB(data["EclipticLongitude"], data["EclipticLatitude"], _distance_or_none(data))
            data["RightAscension"] = ra
            data["Declination"] = dec

        # convert galactocentric to equatorial
        if ("RightAscension" not in data.colnames or "Declination" not in data.colnames) and ("GalactocentricX" in data.colnames and "GalactocentricY" in data.colnames and "GalactocentricZ" in data.colnames):
            print("Converting galactocentric to equatorial coordinates...")
            ra, dec, dist = GalactocentricCartesian_to_EquatorialSSB(data["GalactocentricX"], data["GalactocentricY"], data["GalactocentricZ"])
            data["RightAscension"] = ra
            data["Declination"] = dec
            data["LuminosityDistance"] = dist.to("Mpc")

        # cleaning, if multiple coordinate systems were provided, keep only the equatorial one
        for col in ["EclipticLongitude", "EclipticLatitude", "GalactocentricX", "GalactocentricY", "GalactocentricZ"]:
            if col in data.colnames:
                del data[col]

    if user_metadata["SkyCoordinateSystem"] == "Ecliptic":
        # convert equatorial to ecliptic
        if ("EclipticLongitude" not in data.colnames or "EclipticLatitude" not in data.colnames) and ("RightAscension" in data.colnames and "Declination" in data.colnames):
            print("Converting equatorial to ecliptic coordinates...")

            lam, beta = EquatorialSSB_to_EclipticSSB(data["RightAscension"], data["Declination"], _distance_or_none(data))
            data["EclipticLongitude"] = lam
            data["EclipticLatitude"] = beta

        # convert galactocentric to ecliptic
        if ("EclipticLongitude" not in data.colnames or "EclipticLatitude" not in data.colnames) and ("GalactocentricX" in data.colnames and "GalactocentricY" in data.colnames and "GalactocentricZ" in data.colnames):
            print("Converting galactocentric to ecliptic coordinates...")
            lam, beta, dist = GalactocentricCartesian_to_EclipticSSB(data["GalactocentricX"], data["GalactocentricY"], data["GalactocentricZ"])
            data["EclipticLongitude"] = lam
            data["EclipticLatitude"] = beta
            data["LuminosityDistance"] = dist.to("Mpc")

        # cleaning, if multiple coordinate systems were provided, keep only the equatorial one
        for col in ["RightAscension", "Declination", "GalactocentricX", "GalactocentricY", "GalactocentricZ"]:
            if col in data.colnames:
                del data[col]
    
    ##################################################################################################################
    ##################################################################################################################
    ##### Populate other optional fields based on spec
    for column in P2:
        if column not in data.colnames and "sampling" in P2[column]:

            if user_metadata["SkyCoordinateSystem"] == "Equatorial" and column in ["EclipticLongitude","EclipticLatitude"]:
                continue

            if user_metadata["SkyCoordinateSystem"] == "Ecliptic" and column in ["RightAscension","Declination"]:
                continue

            col_range = P2[column]["range"]
            samples = (rng if rng is not None else np.random).uniform(col_range[0], col_range[1], size=len(data))

            if P2[column]["sampling"] == "uniform":
                values = samples
            elif P2[column]["sampling"] == "cos_uniform":  # polar angles in [0, pi]
                values = np.arccos(samples)
            elif P2[column]["sampling"] == "sin_uniform":  # latitudes in [-pi/2, pi/2]
                values = np.arcsin(samples)
            else:
                raise ValueError(f"Provide correct sampling option for {column}!")

            data[column] = values * u.Unit(P2[column]["unit"])

    # if we have MeanAnomaly and we are in circular case, as those would be redundant, 
    # we can populate OrbitalPhase with MeanAnomaly values (as they would be the same)
    if "MeanAnomaly" in data.colnames and "OrbitalPhase" in data.colnames and is_circular:
        data["OrbitalPhase"] = data["MeanAnomaly"]  

    ##################################################################################################################
    ##################################################################################################################
    ##### Add source specific columns
    # Add spin components projected over axes such that the orbital angular momentum is along z

    if source_type == "MBHB":

        if "PrimarySpinCompX" in data.colnames and "PrimarySpinCompY" in data.colnames and "PrimarySpinCompZ" in data.colnames \
        and "SecondarySpinCompX" in data.colnames and "SecondarySpinCompY" in data.colnames and "SecondarySpinCompZ" in data.colnames:
            pass  # all spin components are already provided, no need to compute them
        elif "PrimarySpinParameter" in data.colnames and "PolarAnglePrimarySpin" in data.colnames and "AzimuthalAnglePrimarySpin" in data.colnames:
            data["PrimarySpinCompX"]   = data["PrimarySpinParameter"]  *np.sin(data["PolarAnglePrimarySpin"])  *np.cos(data["AzimuthalAnglePrimarySpin"])
            data["PrimarySpinCompY"]   = data["PrimarySpinParameter"]  *np.sin(data["PolarAnglePrimarySpin"])  *np.sin(data["AzimuthalAnglePrimarySpin"])
            data["PrimarySpinCompZ"]   = data["PrimarySpinParameter"]  *np.cos(data["PolarAnglePrimarySpin"])
            data["SecondarySpinCompX"] = data["SecondarySpinParameter"]*np.sin(data["PolarAngleSecondarySpin"])*np.cos(data["AzimuthalAngleSecondarySpin"])
            data["SecondarySpinCompY"] = data["SecondarySpinParameter"]*np.sin(data["PolarAngleSecondarySpin"])*np.sin(data["AzimuthalAngleSecondarySpin"])
            data["SecondarySpinCompZ"] = data["SecondarySpinParameter"]*np.cos(data["PolarAngleSecondarySpin"])
        elif "PrimarySpinCompZ" in data.colnames and "SecondarySpinCompZ" in data.colnames:
            pass  # assume aligned spins
        else:
            raise ValueError("For MBHB sources, either provide PrimarySpinParameter and SecondarySpinParameter along with their angles, or provide PrimarySpinCompZ and SecondarySpinCompZ assuming aligned spins.") 

        # cleaning
        for col in ["PrimarySpinParameter", "SecondarySpinParameter", "PolarAnglePrimarySpin", "PolarAngleSecondarySpin", "AzimuthalAnglePrimarySpin", "AzimuthalAngleSecondarySpin"]:
            if col in data.colnames:
                del data[col]

    if source_type in ["StellarBinaryWDWD"]:
        # Add Amplitude if missing
        if "Amplitude" not in data.colnames \
        and "OrbitalFrequencySourceFrame" in data.colnames \
        and "PrimaryMassSourceFrame" in data.colnames \
        and "SecondaryMassSourceFrame" in data.colnames and "LuminosityDistance" in data.colnames:
            data["Amplitude"] = evaluate_GW_amplitude(data)

        # add GW22FrequencyDerivativeSourceFrame if missing
        if "GW22FrequencyDerivativeSourceFrame" not in data.colnames \
        and "GW22FrequencySourceFrame" in data.colnames \
        and "PrimaryMassSourceFrame" in data.colnames \
        and "SecondaryMassSourceFrame" in data.colnames:
            data["GW22FrequencyDerivativeSourceFrame"] = GW_frequency_derivative(data)

    ##################################################################################################################
    ##################################################################################################################
    # Add coalescence time estimate if missing (Peters approximation)
    if "TimeCoalescencePetersSourceFrame" not in data.colnames:
        if "TimeCoalescencePetersSSBFrame" in data.colnames:
            # given in the SSB frame: keep it and convert
            data["TimeCoalescencePetersSourceFrame"] = data["TimeCoalescencePetersSSBFrame"]/(1+data["Redshift"])
        else:
            if VERBOSE:
                print("Computing coalescence time using Peters approximation...")
            data["TimeCoalescencePetersSourceFrame"] = merger_time(data)
            data["TimeCoalescencePetersSSBFrame"] = data["TimeCoalescencePetersSourceFrame"]*(1+data["Redshift"])
    elif "TimeCoalescencePetersSSBFrame" not in data.colnames:
        data["TimeCoalescencePetersSSBFrame"] = data["TimeCoalescencePetersSourceFrame"]*(1+data["Redshift"])

    if "TimeCoalescenceSourceFrame" not in data.colnames and "TimeCoalescenceSSBFrame" in data.colnames:
        data["TimeCoalescenceSourceFrame"] = data["TimeCoalescenceSSBFrame"]/(1+data["Redshift"])

    ##################################################################################################################
    ##################################################################################################################
    # Add reference time if missing
    if "TimeReferenceSSBFrame" not in data.colnames:
        data["TimeReferenceSSBFrame"] = np.zeros(len(data)) * u.Unit("s")

    # check if primary mass is larger than secondary mass; if not, swap ALL primary/secondary quantities
    # (masses, spins, spin angles and components) so that each spin stays with its body
    if "PrimaryMassSourceFrame" in data.colnames and "SecondaryMassSourceFrame" in data.colnames:
        swapped_indices = np.asarray(data["PrimaryMassSourceFrame"] < data["SecondaryMassSourceFrame"])
        if np.any(swapped_indices):
            pairs = [(c, "Secondary" + c[len("Primary"):]) for c in data.colnames
                     if c.startswith("Primary") and "Secondary" + c[len("Primary"):] in data.colnames]
            warnings.warn(f"{swapped_indices.sum()} entries have PrimaryMassSourceFrame < SecondaryMassSourceFrame. "
                          f"Swapping primary and secondary quantities: {[p for p, _ in pairs]}.")
            for prim, sec in pairs:
                temp = data[prim][swapped_indices].copy()
                data[prim][swapped_indices] = data[sec][swapped_indices]
                data[sec][swapped_indices] = temp

    # Add chirp mass SSB frame, total mass SSB frame and mass-ratio
    has_masses = "PrimaryMassSourceFrame" in data.colnames and "SecondaryMassSourceFrame" in data.colnames
    if "ChirpMassSSBFrame" not in data.colnames and has_masses:
        data["ChirpMassSSBFrame"] = ((data["PrimaryMassSourceFrame"]*data["SecondaryMassSourceFrame"])**(3/5)/(data["PrimaryMassSourceFrame"]+data["SecondaryMassSourceFrame"])**(1/5))*(1+data["Redshift"])
    if "TotalMassSSBFrame" not in data.colnames and has_masses:
        data["TotalMassSSBFrame"] = (data["PrimaryMassSourceFrame"]+data["SecondaryMassSourceFrame"])*(1+data["Redshift"])
    if "MassRatio" not in data.colnames and has_masses:
        data["MassRatio"] = data["SecondaryMassSourceFrame"]/data["PrimaryMassSourceFrame"]
    if "MassRatio" in data.colnames and "MassRatioBig" not in data.colnames:
        larger_than_one_indices = data["MassRatio"] > 1
        # if len( larger_than_one_indices ) > 0 and len(larger_than_one_indices[larger_than_one_indices]) != len(data):
        #     raise ValueError("MassRatio column has mixed q < 1  and q > 1.")
        if np.any(larger_than_one_indices):
            warnings.warn("Inverting the mass ratio to ensure MassRatio <= 1.")
            data["MassRatio"][larger_than_one_indices] = 1/data["MassRatio"][larger_than_one_indices]

    if "MassRatio" not in data.colnames and "MassRatioBig" in data.colnames:
        data["MassRatio"] = 1/data["MassRatioBig"]

    if "MassRatioBig" not in data.colnames and "MassRatio" in data.colnames:
        data["MassRatioBig"] = 1/data["MassRatio"]

    # Final pass: express every column in the unit prescribed by define.py
    data = _enforce_schema_units(data, source_type)

    return data, user_metadata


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
                if k in metadata_grp.attrs:
                    if _meta_as_list(metadata_grp.attrs[k]) == _meta_as_list(v):
                        continue
                    if k in ("NumberBinaries", "SourceType"):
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
    empty lines, lines starting with '#' and indentation are preserved.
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
                    metadata['Description'] = ['\n'.join(description_lines)]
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

