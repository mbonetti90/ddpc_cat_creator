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
    global VERBOSE
    VERBOSE = True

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

    get_header_from_file = False
    add_unit_to_existing_header = False

    default_header = all("col" in c for c in data.colnames)  # assuming default col1, col2,... names if no headers
    
    # --- Case 1: headers already present and are complying with expected format ---
    if data.colnames and not default_header:  # an existing header is present

        header = {col: col for col in data.colnames}
        
        # Validate each header against expected keys
        rename_map = {}
        for col in header.values():
            # Expecting format "Key[unit]"
            match = re.match(r"^(\w+)\[(.*)\]$", col)
            if not match:
                #raise ValueError(f"Column '{col}' does not follow expected format 'Key[unit]'")
                warnings.warn(f"Column '{col}' does not follow expected format 'Key[unit]'. Looking for a header file...")
                get_header_from_file = True
                add_unit_to_existing_header = True
                break
            key, unit = match.groups()
            if key not in headers_expected_keys:
                warnings.warn(f"Unrecognized key '{key}' in data file for {source_type}. Looking for a header file...")
                get_header_from_file = True
                break
        
    # --- Case 2: no headers in data or, if present, it needs to be relabelled with keys retrieved from header file ---
    if default_header or get_header_from_file:
        
        warnings.warn("Column headers are missing in the input data file or they do not match the expected format. Looking for a header file...")
        
        if not file_header or not os.path.isfile(file_header):
            raise ValueError("Header file is required when data file lacks headers or do not match expected format. Please provide a valid header file.")
        
        # get the header info from the header file
        header = parse_header_file(file_header, source_type)

        # Validate keys
        for key in header.keys():
            if key not in headers_expected_keys:
                raise ValueError(f"Unrecognized key '{key}' in header file for {source_type}")

        if default_header: # no headers in data, default are col1, col2,...
            # Build column rename mapping: use col1, col2,... -> key[unit]
            rename_map = {}
            for key, val in header.items():
                match = re.match(r"^(\w+)\[(.*)\]$", val)
                if not match:
                    raise ValueError(f"Column '{val}' does not follow expected format 'Key[unit]'")
                key2, unit = match.groups()
                unit = f"[{unit}]"
                if not unit.startswith("[") or not unit.endswith("]"):
                    raise ValueError(f"Unit for key '{key}' must be in '[unit]' format, got {unit}")
                rename_map[key2] = f"{key}{unit}"

        else:  # headers present in data
            # Build column rename mapping: use existing col name -> key[unit]
            rename_map = {}
            columns_to_remove = set(data.colnames)
            for key, val in header.items():
                if VERBOSE:
                    print(f"Processing header mapping: '{key}' -> '{val}'")
                match = re.match(r"^(\w+)\[(.*)\]$", val)
                if not match:
                    raise ValueError(f"Column '{val}' does not follow expected format 'Key[unit]'")
                key2, unit = match.groups()
                unit = f"[{unit}]"

                columns_to_remove.discard(key2)

                if add_unit_to_existing_header:
                    data.rename_column(key2, f"{key2}{unit}")

                if not unit.startswith("[") or not unit.endswith("]"):
                    raise ValueError(f"Unit for key '{key2}' must be in '[unit]' format, got {unit}")
                rename_map[val] = f"{key}{unit}"
       

        # Remove any columns not in the header mapping
        for col in columns_to_remove:
            if VERBOSE:
                print(f"Removing unrecognized column '{col}'")  
            del data[col]

        if VERBOSE:
            print("Column rename mapping:", rename_map)
            print("Data columns before renaming:", data.colnames)

        # Rename columns in data
        for col in data.colnames:
            if VERBOSE:
                print(f"Renaming column '{col}' to '{rename_map[col]}'")
            data.rename_column(col, rename_map[col])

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
    source_type: str
) -> QTable:
    """
    Completes missing optional astrophysical quantities in the QTable data
    for a given source type by inferring or generating them.

    Args:
        data (QTable): Input QTable with existing data
        source_type (str): The type of source to guide optional column completion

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

    d.COMMON_DATASET_NAME = user_metadata['CommonDatasetName']

    ##########################################################################################
    # check for metadata entries

    if 'NumberBinaries' not in user_metadata:
        user_metadata['NumberBinaries'] = len(data)
    if 'SourceType' not in user_metadata:
        user_metadata['SourceType'] = source_type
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

    # Add Redshift if missing and LuminosityDistance is available
    if ("Redshift" not in data.colnames 
        and "LuminosityDistance" in data.colnames
    ):
        if source_type == "StellarBinaryWDWD":
            data["Redshift"] = np.zeros(len(data))
        else:
            data["Redshift"] = dL_to_z_interp(data["LuminosityDistance"])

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

            ra, dec = EclipticSSB_to_EquatorialSSB(data["EclipticLongitude"], data["EclipticLatitude"], data["LuminosityDistance"].to("Mpc"))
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

            lam, beta = EquatorialSSB_to_EclipticSSB(data["RightAscension"], data["Declination"], data["LuminosityDistance"])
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
            samples = np.random.uniform(col_range[0], col_range[1], size=len(data))

            if P2[column]["sampling"] == "uniform":
                values = samples
            elif P2[column]["sampling"] == "cos_uniform":  # e.g., cosine sampling
                values = np.arccos(samples)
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
        if VERBOSE:
            print("Computing coalescence time using Peters approximation...")

        data["TimeCoalescencePetersSourceFrame"] = merger_time(data)
        data["TimeCoalescencePetersSSBFrame"] = data["TimeCoalescencePetersSourceFrame"]*(1+data["Redshift"])

    if "TimeCoalescenceSourceFrame" not in data.colnames and "TimeCoalescenceSSBFrame" in data.colnames:
        data["TimeCoalescenceSourceFrame"] = data["TimeCoalescenceSSBFrame"]/(1+data["Redshift"])

    ##################################################################################################################
    ##################################################################################################################
    # Add reference time if missing
    if "TimeReferenceSSBFrame" not in data.colnames:
        data["TimeReferenceSSBFrame"] = np.zeros(len(data)) * u.Unit("s")

    # check if primary mass is larger than secondary mass
    if ("PrimaryMassSourceFrame" in data.colnames 
    and "SecondaryMassSourceFrame" in data.colnames
    and "PrimaryMassSSBFrame" in data.colnames
    and "SecondaryMassSSBFrame" in data.colnames
    ):
        swapped_indices = data["PrimaryMassSourceFrame"] < data["SecondaryMassSourceFrame"]
        if np.any(swapped_indices):
            warnings.warn("Some entries have PrimaryMassSourceFrame < SecondaryMassSourceFrame. Swapping the masses to ensure PrimaryMassSourceFrame >= SecondaryMassSourceFrame.")
            temp = data["PrimaryMassSourceFrame"][swapped_indices].copy()
            data["PrimaryMassSourceFrame"][swapped_indices] = data["SecondaryMassSourceFrame"][swapped_indices]
            data["SecondaryMassSourceFrame"][swapped_indices] = temp

            temp = data["PrimaryMassSSBFrame"][swapped_indices].copy()
            data["PrimaryMassSSBFrame"][swapped_indices] = data["SecondaryMassSSBFrame"][swapped_indices]
            data["SecondaryMassSSBFrame"][swapped_indices] = temp

    # Add chirp mass SSB frame, total mass SSB frame and mass-ratio
    if "ChirpMassSSBFrame" not in data.colnames:
        data["ChirpMassSSBFrame"] = ((data["PrimaryMassSourceFrame"]*data["SecondaryMassSourceFrame"])**(3/5)/(data["PrimaryMassSourceFrame"]+data["SecondaryMassSourceFrame"])**(1/5))*(1+data["Redshift"])
    if "TotalMassSSBFrame" not in data.colnames:
        data["TotalMassSSBFrame"] = (data["PrimaryMassSourceFrame"]+data["SecondaryMassSourceFrame"])*(1+data["Redshift"])
    if "MassRatio" not in data.colnames:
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

    return data, user_metadata

########################################################################################################
def merger_time(
    data: QTable
) -> u.Quantity:
    """
    Computes the coalescence time for a binary with Peters approximation.

    Args:
        data (QTable):  Input QTable with existing data

    Returns:
        Quantity: The merger time as an Astropy quantity
    """

    if USE_ASTROPY_CONSTANTS:
        # astropy constants
        G = const.G.to("m^3/(s^2 * "+str(data["PrimaryMassSourceFrame"].unit)+")").value
        c = const.c.to("m/s").value
    else:
        # lisaconstants constants
        G = GM_SUN_SI
        c = C_SI

    if "PrimaryMassSourceFrame" in data.colnames and data["PrimaryMassSourceFrame"].unit != u.Unit("Msun"):
        raise ValueError("PrimaryMassSourceFrame must be in solar masses to compute merger time.")
    if "SecondaryMassSourceFrame" in data.colnames and data["SecondaryMassSourceFrame"].unit != u.Unit("Msun"):
        raise ValueError("SecondaryMassSourceFrame must be in solar masses to compute merger time.")

    if ("PrimaryMassSourceFrame" in data.colnames 
        and "SecondaryMassSourceFrame" in data.colnames
        and "OrbitalFrequencySourceFrame" in data.colnames
        ):

        m1 = data["PrimaryMassSourceFrame"].value
        m2 = data["SecondaryMassSourceFrame"].value
        if "Eccentricity" in data.colnames:
            ecc = data["Eccentricity"].value
        else:
            ecc = np.zeros(len(m1))
        sma = (G*(m1+m2)/(2*np.pi*data["OrbitalFrequencySourceFrame"].value)**2)**(1/3)
    elif ("PrimaryMassSourceFrame" in data.colnames 
          and "GW22FrequencySourceFrame" in data.colnames 
          and "OrbitalFrequencySourceFrame" not in data.colnames
          and "Eccentricity" not in data.colnames
          ):
        m1 = data["PrimaryMassSourceFrame"].value
        m2 = data["SecondaryMassSourceFrame"].value
        ecc = np.zeros(len(m1))
        sma = (G*(m1+m2)/(2*np.pi*data["GW22FrequencySourceFrame"].value/2)**2)**(1/3)
    elif ("PrimaryMassSourceFrame" in data.colnames 
          and "SemiLatusRectum" in data.colnames 
          and "Eccentricity" in data.colnames
          ):
        m1 = data["PrimaryMassSourceFrame"].value
        m2 = data["SecondaryMassSourceFrame"].value
        p = data["SemiLatusRectum"].value * G*(m1+m2)/c**2
        ecc = data["Eccentricity"].value
        sma = p/(1-ecc**2)
    elif( "Amplitude" in data.colnames 
         and "InclinationAngle" in data.colnames 
         and "GW22FrequencySourceFrame" in data.colnames 
         and "PrimaryMassSourceFrame" not in data.colnames 
         and "SecondaryMassSourceFrame" not in data.colnames
         and "Eccentricity" not in data.colnames
         ):
        m1,m2 = estimate_totalmass_from_strain(data)
        data["PrimaryMassSourceFrame"] = m1
        data["SecondaryMassSourceFrame"] = m2
        sma = (G*(m1+m2)/(2*np.pi*data["GW22FrequencySourceFrame"].value/2)**2)**(1/3)
        ecc = np.zeros(len(m1))
    else:
        warnings.warn("Cannot compute coalescence time. Set it to zero.")
        return np.zeros(len(data))*u.Unit("s")

    Tmerger = np.zeros(len(m1))
    for i,(m1_in,m2_in,a_in,e_in) in enumerate(zip(m1,m2,sma,ecc)):
        beta = 64./5.*G**3/c**5*m1_in*m2_in*(m1_in+m2_in)
        
        if e_in == 0:
            Tmerger[i] = a_in**4/(4.*beta)
        else:
            c0 = a_in*e_in**(-12./19.)*(1.-e_in**2)*(1.+121./304.*e_in**2)**(-870./2299.)
            integrand = lambda x: ( x**(29./19.)*(1.+121./304.*x**2)**(1181./2299.)/(1.-x**2)**1.5 )
            result = quad(integrand, 0, e_in, epsabs=1e-15, epsrel=1e-16, limit=1000)

            Tmerger[i] = result[0]*12./19.*c0**4/beta

    return Tmerger*u.Unit("s")

########################################################################################################
def estimate_totalmass_from_strain(
    data: QTable, 
    distance=8*u.kpc
) -> tuple[u.Quantity, u.Quantity]:
    """
    Estimate the masses (assuming equal masses) of a binary system from GW strain amplitude and frequency,
    assuming a fixed distance (default 8 kpc). Used for non-chirping sources like WD binaries.

    Parameters:
        data (QTable):  Input QTable with existing data
        distance (Quantity): Assumed distance to the source (default: 8 kpc)

    Returns:
        Quantity: primary and secondary masses in solar masses
    """

    if USE_ASTROPY_CONSTANTS:
        # astropy constants
        G = const.G.to("m^3/(s^2 * M_sun)").value
        c = const.c.to("m/s").value
    else:
        # lisaconstants constants
        G = GM_SUN_SI
        c = C_SI

    # Check units
    if not isinstance(distance, u.Quantity):
        raise ValueError("distance must have astropy units (e.g., u.kpc)")

    f_gw = data["GW22FrequencySourceFrame"].to("Hz").value
    h = data["Amplitude"].to("1").value
    inc = data["InclinationAngle"].to("rad").value
    distance = data["LuminosityDistance"].to("m").value

    # Pre-factor
    p_inc = ((1+np.cos(inc)**2)/2)**2 + np.cos(inc)**2
    const = (2**0.5*np.pi**(1/6) * G**(5/3) * f_gw**(2/3) * p_inc**0.5 / c**4)

    # Solve for chirp mass
    m_c = ((h * distance) / const)**(3/5)

    # assuming q = 1
    m1 = m_c*2**(1/5)
    m2 = m1

    return m1.to(u.Msun), m2.to(u.Msun)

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
    if USE_ASTROPY_CONSTANTS:
        # astropy constants
        G = const.G.to("m^3/(s^2 * M_sun)").value
        c = const.c.to("m/s").value
    else:
        # lisaconstants constants
        G = GM_SUN_SI
        c = C_SI

    m1 = data["PrimaryMassSourceFrame"].to(u.Msun).value
    m2 = data["SecondaryMassSourceFrame"].to(u.Msun).value
    f_gw = data["GW22FrequencySourceFrame"].to("Hz").value
    distance = data["LuminosityDistance"].to("m").value

    # Pre-factor
    #p_inc = ((1+np.cos(inc)**2)/2)**2 + np.cos(inc)**2
    const = (2 * np.pi**(2/3) * G**(5/3) / c**4)

    # Compute chirp mass and amplitude
    m_c = (m1*m2)**(3/5)/(m1+m2)**(1/5)
    h = const * m_c**(5/3) * f_gw**(2/3) / distance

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
    if USE_ASTROPY_CONSTANTS:
        # astropy constants
        G = const.G.to("m^3/(s^2 * M_sun)").value
        c = const.c.to("m/s").value
    else:
        # lisaconstants constants
        G = GM_SUN_SI
        c = C_SI

    m1 = data["PrimaryMassSourceFrame"].to(u.Msun).value
    m2 = data["SecondaryMassSourceFrame"].to(u.Msun).value
    f_gw = data["GW22FrequencySourceFrame"].to("Hz").value

    # Pre-factor
    const = (96/5 * np.pi**(8/3) * G**(5/3) / c**5)

    # Compute chirp mass and frequency derivative
    m_c = (m1*m2)**(3/5)/(m1+m2)**(1/5)
    dfdt = const * m_c**(5/3) * f_gw**(11/3)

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

def save_to_hdf5(
    data: QTable, 
    user_metadata: dict, 
    output_file: str, 
    source_type: str,
    astro_data: QTable | None = None,
) -> None:
    """
    Saves standardized QTable data to an HDF5 file.

    Args:
        data (QTable): Standardized data to be saved
        user_metadata (dict): metadata for the HDF5 file with info about catalog content
        output_file (str): Path to the output HDF5 file
        source_type (str): Type of the source
        astro_data (QTable, optional): Additional astrophysical data to be saved in a
            separate "Astro" group. Must have the same number of rows as data. No
            unit or column validation is applied. Units are preserved if present.
    """

    if not output_file.endswith(".hdf5"):
        out_file = output_file + f"_{d.COMMON_DATASET_NAME}.hdf5"
    else:
        out_file = output_file.replace(".hdf5", f"_{d.COMMON_DATASET_NAME}.hdf5")

    # Validate astro_data length before opening the file
    if astro_data is not None:
        if len(astro_data) != len(data):
            raise ValueError(
                f"Length mismatch: astro_data has {len(astro_data)} rows but "
                f"Binaries data has {len(data)} rows. They must be equal."
            )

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
            if data[column].dtype.kind == "U":
                column_data = np.array([("" if _is_missing(x) else str(x)) for x in data[column]],dtype=object,)
                if VERBOSE:
                    print(f"writing binaries -> {column} = {column_data}")
                dset = binaries.create_dataset(column, data=column_data, compression="gzip")
            else:
                column_data = data[column].value if hasattr(data[column], 'unit') else data[column]
                if VERBOSE:
                    print(f"writing binaries -> {column} = {column_data}")
                dset = binaries.create_dataset(column, data=column_data, compression="gzip")

                # Attach unit if available
                if hasattr(data[column], 'unit'):
                    dset.attrs.create("unit", str(data[column].unit))

        # Write astro data (no validation, no unit checks — raw pass-through)
        print("\nWriting Astro data...")
        if astro_data is not None:
            astro_grp = hdf.create_group("Astro")
            for column in astro_data.colnames:
                col = astro_data[column]
                if hasattr(col, 'dtype') and col.dtype.kind == "U":
                    col_data = np.array([("" if _is_missing(x) else str(x)) for x in col], dtype=object)
                    if VERBOSE:
                        print(f"writing astro -> {column} = {col_data}")
                    astro_grp.create_dataset(column, data=col_data, compression="gzip")
                else:
                    col_data = col.value if hasattr(col, 'unit') else np.array(col)
                    if VERBOSE:
                        print(f"writing astro -> {column} = {col_data}")
                    dset = astro_grp.create_dataset(column, data=col_data, compression="gzip")
                    if hasattr(col, 'unit'):
                        dset.attrs.create("unit", str(col.unit))

    print(f"HDF5 file saved to {out_file}.")

    # Generate README file
    write_hdf5_readme(out_file, output_readme_path=out_file.replace(".hdf5","_readme.md"))
    print(f"readme file saved to {out_file.replace('.hdf5','_readme.md')}.")

########################################################################################################

def read_or_update_hdf5(
    hdf5_file: str,
    source_type: str,
    new_columns: QTable | None = None,
    new_metadata: dict | None = None,
    overwrite: bool = False,
    new_astro_columns: QTable | None = None,
) -> tuple[QTable, dict, QTable | None]:
    """
    Read and optionally update a standardized HDF5 catalog produced by save_to_hdf5.

    This utility supports two operations:
    - Read: If no updates are provided, returns (data_qtable, metadata_dict, astro_qtable_or_None).
    - Update: Add new columns (and/or metadata attributes). Existing datasets/attributes
      are protected unless overwrite=True.

    Limitations:
    - Column updates: This function adds new per-row datasets under the `Binaries` group,
      or overwrites existing ones if overwrite=True. It does not append rows. All
      provided columns must match the existing catalog length.
    - Metadata updates: Attributes are added/updated on the `Metadata` group. If a key
      already exists and overwrite=False, a ValueError is raised.
    - Astro updates: new_astro_columns are written to (or merged into) the `Astro` group
      without any column-name or unit validation.

    Args:
        hdf5_file: Path to HDF5 file. If it doesn't end with .hdf5, ".hdf5" is appended.
        new_columns: Optional QTable containing new columns to add/overwrite in Binaries.
                     Each column may be an astropy Quantity (preferred) or strings.
        new_metadata: Optional dict of metadata entries to add/overwrite in Metadata attrs.
        overwrite: If True, allow overwriting existing datasets/attributes.
        new_astro_columns: Optional QTable with additional astrophysical data to add/overwrite
                           in the Astro group. No column-name validation is applied. Must have
                           the same number of rows as the existing Binaries data.

    Returns:
        (data_qtable, metadata_dict, astro_qtable_or_None): The in-file data and metadata
        after any updates. The third element is a QTable with the Astro group contents, or
        None if the Astro group does not exist.
    """
    # Validate source type
    if source_type not in d.SOURCE_TYPE:
        raise ValueError(f"Selected source type {source_type} is not supported. Choose among: {d.SOURCE_TYPE}")
    
    encoded_columns = list(d.COLUMNS[source_type]["REQUIRED_COLUMNS"].keys()) + list(d.COLUMNS[source_type]["OPTIONAL_COLUMNS"].keys())

    # Normalize filename
    if not hdf5_file.endswith(".hdf5"):
        hdf5_path = hdf5_file + f"_{d.COMMON_DATASET_NAME}.hdf5"
    else:
        hdf5_path = hdf5_file.replace(".hdf5", f"_{d.COMMON_DATASET_NAME}.hdf5")

    if not os.path.exists(hdf5_path):
        raise FileNotFoundError(f"HDF5 file not found: {hdf5_path}")

    # Open in append mode (read/write)
    with h5py.File(hdf5_path, "a") as hdf:
        # Ensure groups exist
        binaries = hdf.get("Binaries")
        if binaries is None:
            #binaries = hdf.create_group("Binaries")
            raise ValueError(f"No Binaries group in hdf5 file {hdf5_path}. Check file.")
        metadata_grp = hdf.get("Metadata")
        if metadata_grp is None:
            #metadata_grp = hdf.create_group("Metadata")
            raise ValueError(f"No Metadata group in hdf5 file {hdf5_path}. Check file.")

        # Determine expected row count (N) from existing datasets, if any
        N = None
        for name, ds in binaries.items():
            if isinstance(ds, h5py.Dataset):
                if ds.shape and ds.shape[0] is not None:
                    N = ds.shape[0]
                    break
        # If Binaries is empty, N remains None and will be inferred from new_columns
        if N != metadata_grp.attrs.get("NumberBinaries", None):
            raise ValueError(
                f"Mismatch in NumberBinaries metadata: expected {N}, found {metadata_grp.attrs.get('NumberBinaries', None)}"
            )

        # Handle column updates
        if new_columns is not None:
            if not isinstance(new_columns, QTable):
                raise TypeError("new_columns must be an astropy.table.QTable when provided")

            # Infer N if not already set
            if N is None:
                # Use first column length
                for col in new_columns.colnames:
                    N = len(new_columns[col])
                    break

            # Validate all incoming columns length
            for col in new_columns.colnames:
                if len(new_columns[col]) != N:
                    raise ValueError(
                        f"Length mismatch for column '{col}': got {len(new_columns[col])}, expected {N}"
                    )

            # Create/overwrite datasets
            for col in new_columns.colnames:

                if col not in encoded_columns:
                    raise ValueError(f"Unrecognized column '{col}' for source type '{source_type}'. Please refer to the specification in the README.")

                arr = new_columns[col]

                # Determine if string-like column
                is_str_col = False
                try:
                    # QTable column dtype.kind may be 'U' for unicode
                    is_str_col = getattr(arr, 'dtype', None) is not None and arr.dtype.kind == 'U'
                except Exception:
                    is_str_col = False

                # Prepare data and unit
                unit_str = None
                if hasattr(arr, 'unit') and arr.unit is not None:
                    unit_str = str(arr.unit)
                    data_np = arr.value
                else:
                    data_np = np.array(arr)

                # Overwrite handling
                if col in binaries and not overwrite:
                    raise ValueError(
                        f"Dataset '{col}' already exists in Binaries. Use update_replace=True to replace it."
                    )
                if col in binaries and overwrite:
                    del binaries[col]

                if is_str_col:
                    # Write as variable-length UTF-8 strings
                    str_dtype = h5py.string_dtype(encoding='utf-8')
                    dset = binaries.create_dataset(col, data=data_np.astype(object), dtype=str_dtype, compression="gzip")
                else:
                    dset = binaries.create_dataset(col, data=data_np, compression="gzip")
                    if unit_str is not None:
                        dset.attrs.create("unit", unit_str)

        # Handle metadata updates
        if new_metadata is not None:
            if not isinstance(new_metadata, dict):
                raise TypeError("new_metadata must be a dict when provided")
            new_metadata['DateUpdate'] = datetime.now(timezone.utc).strftime("%Y-%m-%d:%H-%M-%S")

            for k, v in new_metadata.items():
                if k in metadata_grp.attrs and not overwrite:
                    raise ValueError(
                        f"Metadata attribute '{k}' already exists. Use update_replace=True to replace it."
                    )
                # Create or overwrite attribute. h5py allows assignment for replace.
                try:
                    metadata_grp.attrs[k] = v
                except TypeError:
                    # Fallback: cast non-serializable objects to string
                    metadata_grp.attrs[k] = str(v)

        # Handle astro column updates (no column-name or unit validation)
        if new_astro_columns is not None:
            if not isinstance(new_astro_columns, QTable):
                raise TypeError("new_astro_columns must be an astropy.table.QTable when provided")

            # Determine N for length validation
            _N = N
            if _N is None:
                for col in new_astro_columns.colnames:
                    _N = len(new_astro_columns[col])
                    break

            for col in new_astro_columns.colnames:
                if _N is not None and len(new_astro_columns[col]) != _N:
                    raise ValueError(
                        f"Length mismatch for astro column '{col}': got {len(new_astro_columns[col])}, expected {_N}"
                    )

            # Create the Astro group if it does not exist yet
            astro_grp = hdf.require_group("Astro")

            for col in new_astro_columns.colnames:
                arr = new_astro_columns[col]
                is_str_col = getattr(arr, 'dtype', None) is not None and arr.dtype.kind == 'U'
                unit_str = None
                if hasattr(arr, 'unit') and arr.unit is not None:
                    unit_str = str(arr.unit)
                    data_np = arr.value
                else:
                    data_np = np.array(arr)

                if col in astro_grp and not overwrite:
                    raise ValueError(
                        f"Dataset '{col}' already exists in Astro. Use update_replace=True to replace it."
                    )
                if col in astro_grp and overwrite:
                    del astro_grp[col]

                if is_str_col:
                    str_dtype = h5py.string_dtype(encoding='utf-8')
                    astro_grp.create_dataset(col, data=data_np.astype(object), dtype=str_dtype, compression="gzip")
                else:
                    dset = astro_grp.create_dataset(col, data=data_np, compression="gzip")
                    if unit_str is not None:
                        dset.attrs.create("unit", unit_str)

        # After potential updates, read back into (QTable, dict)
        # Read Binaries -> QTable with units
        out_data = QTable()
        for name, obj in binaries.items():
            if not isinstance(obj, h5py.Dataset):
                continue
            vals = obj[()]
            # Decode strings
            if isinstance(vals, np.ndarray) and vals.dtype.kind in ('S', 'O'):
                # Convert bytes/object to str
                vals = np.array([
                    (x.decode('utf-8') if isinstance(x, (bytes, bytearray, np.bytes_)) else ("" if x is None else str(x)))
                    for x in vals
                ])
                out_data[name] = vals
            else:
                unit_attr = obj.attrs.get("unit", None)
                if isinstance(unit_attr, (bytes, bytearray, np.bytes_)):
                    unit_attr = unit_attr.decode('utf-8', errors='ignore')
                if unit_attr:
                    try:
                        out_data[name] = vals * u.Unit(str(unit_attr))
                    except Exception:
                        # If unit parsing fails, store raw values
                        out_data[name] = vals
                else:
                    out_data[name] = vals

        # Read Metadata -> dict
        out_meta: dict = {}
        for k, v in metadata_grp.attrs.items():
            # Decode bytes if needed
            if isinstance(v, (bytes, bytearray, np.bytes_)):
                try:
                    out_meta[str(k)] = v.decode('utf-8')
                except Exception:
                    out_meta[str(k)] = str(v)
            else:
                out_meta[str(k)] = v

        # Read Astro group -> QTable (if present)
        out_astro_data: QTable | None = None
        astro_grp_read = hdf.get("Astro")
        if astro_grp_read is not None and isinstance(astro_grp_read, h5py.Group):
            out_astro_data = QTable()
            for name, obj in astro_grp_read.items():
                if not isinstance(obj, h5py.Dataset):
                    continue
                vals = obj[()]
                if isinstance(vals, np.ndarray) and vals.dtype.kind in ('S', 'O'):
                    vals = np.array([
                        (x.decode('utf-8') if isinstance(x, (bytes, bytearray, np.bytes_)) else ("" if x is None else str(x)))
                        for x in vals
                    ])
                    out_astro_data[name] = vals
                else:
                    unit_attr = obj.attrs.get("unit", None)
                    if isinstance(unit_attr, (bytes, bytearray, np.bytes_)):
                        unit_attr = unit_attr.decode('utf-8', errors='ignore')
                    if unit_attr:
                        try:
                            out_astro_data[name] = vals * u.Unit(str(unit_attr))
                        except Exception:
                            out_astro_data[name] = vals
                    else:
                        out_astro_data[name] = vals

    # Generate the updated README file if updates were made
    if new_columns is not None or new_metadata is not None or new_astro_columns is not None:
        print(f"HDF5 file '{hdf5_path}' updated successfully.")
        
        readme_path = hdf5_path.replace(".hdf5","_readme.md")
        write_hdf5_readme(hdf5_path, output_readme_path=readme_path)
        print(f"updated readme file saved to {readme_path}.")

    return out_data, out_meta, out_astro_data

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
) -> None:
    """
    Plots the contents of an HDF5 file.

    Args:
        hdf5_file (str): Path to the HDF5 file
    """
    data_dict = {}
    with h5py.File(hdf5_file, 'r') as hdf:
        # List datasets and read data into a DataFrame
        print(f"Datasets in {hdf5_file}:")

        for dataset in hdf.keys():
            print(f"  - {dataset}")

            if dataset == "Binaries":
                for k in hdf[dataset].keys():
                    print(f"    - {k} [{hdf[dataset][k].attrs['unit']}]")
                    # Read each dataset into a dictionary
                    key = f"{k}[{hdf[dataset][k].attrs['unit']}]"
                    data_dict[key] = hdf[dataset][k][:]

            if dataset == "Metadata":
                for k in hdf[dataset].attrs.keys():
                    print(f"    - {k}")

    # Convert the dictionary into a Pandas DataFrame
    df = pd.DataFrame(data_dict)

    print("Plotting...")
    # Example: Plot two columns if they exist
    pairplot = sns.pairplot(df, kind='hist', corner=True)

    # Rotate the axis labels for better readability (optional)
    for ax in pairplot.axes.flatten():
        if ax != None:
            ax.set_xlabel(ax.get_xlabel(), fontsize=20)
            ax.set_ylabel(ax.get_ylabel(), fontsize=20,labelpad=150)
            ax.xaxis.label.set_rotation(45)  # Rotate x-axis labels
            ax.yaxis.label.set_rotation(45)   # Keep y-axis labels horizontal

    plt.tight_layout()  # Adjust layout to prevent overlap

    figname = hdf5_file.split(".")[0]+".pdf"
    plt.savefig(figname)
    print(figname,"saved.")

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
    Lines starting with '#' are treated as comments and ignored.
    Parameters:
        filepath (str): Path to the metadata file.
    Returns:
        dict: Parsed metadata.
    """

    metadata_keys = d.METADATA

    metadata = {}
    with open(filepath, 'r', encoding='utf-8') as file:
        collecting_description = False
        description_lines = []
        for line in file:
            line = line.strip()
            if not line or line.startswith('#'):
                continue  # Skip empty lines and comments

            if collecting_description:
                # Look for closing quote
                if line.endswith('"'):
                    description_lines.append(line[:-1])  # Remove ending quote
                    metadata['Description'] = ['\n'.join(description_lines)]
                    # print(description_lines)
                    # print(metadata['Description'])
                    # exit()
                    collecting_description = False
                    description_lines = []
                else:
                    description_lines.append(line)
                continue

            match = re.match(r'^(\w+)\s*[:=]\s*(.+)$', line)
            if match:
                key, value = match.groups()
                key = key.strip()
                value = value.strip()

                if key not in metadata_keys:
                    warnings.warn(f"Unrecognized key '{key}' in {filepath} file.")
                    continue

                if key == 'Description' and value.startswith('"'):
                    # Multi-line description, start collecting
                    if value.endswith('"') and len(value) > 1:
                        # Description is all on one line
                        metadata['Description'] = value[1:-1]
                    else:
                        description_lines.append(value[1:])  # Remove starting quote
                        collecting_description = True
                    continue

                # Convert to list if value contains semicolons
                if ';' in value and key != 'Description':
                    metadata[key] = [v.strip() for v in value.split(';')]
                else:
                    metadata[key] = value
            else:
                warnings.warn(f"Invalid line format: '{line}'")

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

