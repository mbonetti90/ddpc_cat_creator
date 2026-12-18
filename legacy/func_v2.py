import warnings
import pandas as pd
import seaborn as sns
import h5py
import matplotlib.pyplot as plt
import numpy as np
import re
from astropy.table import QTable
from astropy import units as u
from astropy.cosmology import Planck15
from astropy.coordinates import Distance
from scipy.interpolate import UnivariateSpline as sp # sp(x,y,s=0,k=3,ext=2)
import define as d

########################################################################################################
DEBUG = False

########################################################################################################

# fast inversion of dL-z relation
z_grid = np.concatenate( (np.logspace(-10, -2, 20000,endpoint=False),np.linspace(0.01,100,20000)) )  # Adjust max z based on your needs
dL_grid = Planck15.luminosity_distance(z_grid).to(u.Mpc).value  # d_L in Mpc

dL_to_z_interp = sp(dL_grid, z_grid, s=0, k=3, ext=2)

########################################################################################################
# def extract_units(data: pd.DataFrame):
def extract_units(data: QTable):
    """
    Extract physical units from column names in a DataFrame and rename columns.

    This function identifies units specified in square brackets at the end of column names
    (e.g., 'Time [s]') and returns a dictionary mapping the cleaned column names
    (e.g., 'Time') to astropy.units.Unit instances. Columns are renamed in-place to the cleaned names.

    Parameters:
        data (pd.DataFrame): Input DataFrame with column names that may include units.
    """
    pattern = re.compile(r"\s*\[([^\[\]]*)\]$")
    units = {}
    rename_map = {}

    # for col in data.columns:
    for col in data.colnames:
        match = pattern.search(col)
        clean_name = pattern.sub("", col)
        units[clean_name] = u.Unit(match.group(1)) if match else None
        rename_map[col] = clean_name
        data.rename_column(col,clean_name)

    # Rename columns in the original DataFrame
    #data.rename(columns=rename_map, inplace=True)

    ################################################################
    # add user units as attributes to data
    for var in units.keys():
        #print(var,units[var])
        # data[var].attrs["unit"] = u.Unit(units[var])
        data[var] *= u.Unit(units[var])

########################################################################################################
def validate_and_standardize_data(data: pd.DataFrame, user_header: dict, source_type: str) -> pd.DataFrame:
    """
    Validates and standardizes input data to ensure it matches the required format.
    
    Args:
        data (pd.DataFrame): Input data to be standardized.
        user_header (dict): Header for the hdf5 file with info about catalog content
        source_type (str): type of the source
    Returns:
        pd.DataFrame: Standardized data with the required columns
        dict: Header for the hdf5 file with info about catalog content
    
    Raises:
        ValueError: If required columns are missing from the input data
    """

    ################################################################
    # check if source_type is among the supported source classes
    if source_type not in d.SOURCE_TYPE:
        raise ValueError(f"Selected source type {source_type} is not supported. Chose among:",d.SOURCE_TYPE)

    ################################################################
    # Check entries of Header
    for usr_head in user_header.keys():
        if usr_head not in d.HEADER:
            raise ValueError(f"Entry '{usr_head}' is missing from header.")

    ################################################################
    # shortcuts
    P1 = d.COLUMNS[source_type]["REQUIRED_COLUMNS"]
    P2 = d.COLUMNS[source_type]["OPTIONAL_COLUMNS"]

    ################################################################
    # Check if all required columns are present
    missing_columns = [col for col in P1.keys() if col not in data.columns]
    
    if "LuminosityDistance" in missing_columns and "Redshift" in data.columns:
        missing_columns.remove("LuminosityDistance")
        warnings.warn("LuminosityDistance will be evaluated from Redshift.")
    
    if "GWFrequency" in missing_columns and "OrbitalFrequency" in data.columns and "Eccentricity" not in data.columns:
        missing_columns.remove("GWFrequency")
        warnings.warn("GWFrequency will be evaluated from OrbitalFrequency.")
    
    if "OrbitalFrequency" in missing_columns and "GWFrequency" in data.columns and "Eccentricity" not in data.columns:
        missing_columns.remove("OrbitalFrequency")
        warnings.warn("OrbitalFrequency will be evaluated from GWFrequency.")
    
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    ################################################################
    # Check if optional columns comply with names
    missing_columns_op = [col for col in P2.keys() if col not in data.columns]
    if missing_columns_op:
        warnings.warn(f"Optional columns not provided: {missing_columns_op}")
    
    ################################################################
    # create standardized dataframe
    standardized_data = pd.DataFrame()

    # cycle over required columns
    for column in P1.keys():

        expected_unit =  P1[column]["unit"]   
            
        # Check if the column has a "units" attribute
        if hasattr(data[column], "attrs") and "unit" in data[column].attrs:
            actual_unit = data[column].attrs["unit"]
        elif isinstance(data[column], u.Quantity):
            actual_unit = data[column].iloc[0].unit
        else:
            raise ValueError(f"Column '{column}' is missing unit information.")
        
        # Validate units
        if actual_unit != expected_unit:
            raise ValueError(f"Column '{column}' has incorrect units. "
                             f"Expected: '{expected_unit}', Got: '{actual_unit}'")
        
        # Add the validated column to the standardized data
        standardized_data[column] = data[column]*u.Unit(actual_unit)
        # Optional: Fill missing values with a default value (e.g., NaN or 0)
        # standardized_data[column].fillna(value=np.nan, inplace=True)
        standardized_data.fillna({column:np.nan}, inplace=True)
        # copy units
        #standardized_data[column].attrs["unit"] = data[column].attrs["unit"]

    # cycle over optional columns, could be none
    for column in P2.keys():

        if column not in data.columns:
            continue

        expected_unit = P2[column]["unit"]   
            
        # Check if the column has a "units" attribute
        if hasattr(data[column], "attrs") and "unit" in data[column].attrs:
            actual_unit = data[column].attrs["unit"]
        elif isinstance(data[column], u.Quantity):
            actual_unit = data[column].iloc[0].unit
        else:
            raise ValueError(f"Column '{column}' is missing unit information.")
        
        # Validate units
        if actual_unit != expected_unit:
            raise ValueError(f"Column '{column}' has incorrect units. "
                             f"Expected: '{expected_unit}', Got: '{actual_unit}'")
        
        # Add the validated column to the standardized data
        standardized_data[column] = data[column]*u.Unit(actual_unit)
        # Optional: Fill missing values with a default value (e.g., NaN or 0)
        # standardized_data[column].fillna(value=np.nan, inplace=True)
        standardized_data.fillna({column:np.nan}, inplace=True)
        # copy units
        #standardized_data[column].attrs["unit"] = data[column].attrs["unit"]

    ################################################################

    return standardized_data, user_header

########################################################################################################
def complete_data(data: pd.DataFrame, source_type: str) -> pd.DataFrame:

    if "Redshift" not in data.columns:
        data["Redshift"] = dL_to_z_interp(data["LuminosityDistance"].values).u.Unit("")

    if "LuminosityDistance" not in data.columns and "Redshift" in data.columns:
        data["LuminosityDistance"] = Planck15.luminosity_distance(data["Redshift"]).to("Mpc")

    if "Eccentricity" not in data.columns:
        data["Eccentricity"] = np.zeros(len(data))*u.Unit("")

    P = d.COLUMNS[source_type]["OPTIONAL_COLUMNS"]

    for column in P.keys():

        if column not in data.columns:
            if "sampling" in P[column].keys():
                range = P[column]["range"]
                tmp = np.random.uniform(range[0],range[1],size=len(data))

                if P[column]["sampling"] == "uniform":
                    data[column] = tmp*u.Unit(P[column]["unit"])
                else:
                    data[column] = np.arccos(tmp)*u.Unit(P[column]["unit"])
                
                #data[column].attrs["unit"] = P[column]["unit"]

    return data

########################################################################################################
def save_to_hdf5(data: pd.DataFrame,  user_header: dict, output_file: str, source_type: str):
    """
    Saves standardized data to an HDF5 file.

    Args:
        data (pd.DataFrame): Standardized data to be saved
        user_header (dict): Header for the hdf5 file with info about catalog content
        output_file (str): Path to the output HDF5 file
        source_type (str): type of the source
    """

    if ".hdf5" not in output_file:
        out_file = output_file+".hdf5"
    else:
        out_file = output_file

    with h5py.File(out_file, 'w') as hdf:

        header = hdf.create_group("Header")
        for key, vals in user_header.items():
            if DEBUG:
                print(f"writing header -> {key} = {vals}")
            header.attrs.create(key, data=vals)

        binaries = hdf.create_group("Binaries")
        for column in data.columns:
            if DEBUG:
                print(f"writing binaries -> {column} = {data[column].to_numpy()}")
            dset = binaries.create_dataset(column, data=data[column].to_numpy(), compression="gzip")
            # dset.attrs.create("unit", data=data[column].attrs["unit"])
            dset.attrs.create("unit", data=data[column].iloc[0].unit)

    print(f"HDF5 file saved to {out_file}.")

########################################################################################################
def plot_hdf5_content(hdf5_file: str):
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
                    print(f"    - {k} [{hdf[dataset][k].attrs['units']}]")
                    # Read each dataset into a dictionary
                    data_dict[k] = hdf[dataset][k][:]

            if dataset == "Header":
                for k in hdf[dataset].attrs.keys():
                    print(f"    - {k}")

    # Convert the dictionary into a Pandas DataFrame
    df = pd.DataFrame(data_dict)

    # Example: Plot two columns if they exist
    pairplot = sns.pairplot(df)

    # Rotate the axis labels for better readability (optional)
    #plt.subplots_adjust(left=0.4)
    for ax in pairplot.axes.flatten():
        ax.set_xlabel(ax.get_xlabel(), fontsize=20)
        ax.set_ylabel(ax.get_ylabel(), fontsize=20,labelpad=150)
        ax.xaxis.label.set_rotation(45)  # Rotate x-axis labels
        ax.yaxis.label.set_rotation(45)   # Keep y-axis labels horizontal

    plt.tight_layout()  # Adjust layout to prevent overlap
    #plt.show()
    figname = hdf5_file.split(".")[0]+".pdf"
    plt.savefig(figname)
    print(figname,"saved.")
