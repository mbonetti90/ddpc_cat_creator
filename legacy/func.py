import pandas as pd
import seaborn as sns
import h5py
import matplotlib.pyplot as plt
import numpy as np

########################################################################################################
DEBUG = False

# Define the fixed format for the standardized catalog
REQUIRED_COLUMNS = [
    "PrimaryMass",            
    "SecondaryMass",          
    "PrimarySpin",
    "SecondarySpin",            
    "PolarAnglePrimarySpin",
    "AzimuthalAnglePrimarySpin",
    "PolarAngleSecondarySpin",
    "AzimuthalAngleSecondarySpin",
    "OrbitalFrequency", 
    "Eccentricity",
    "OrbitalFrequencyDerivative",          
    "LuminosityDistance",     
    "EclipticLongitude",      
    "EclipticLatitude",
    "InclinationAngle",
    "PolarisationAngle",
    "OrbitalPhaseAngle",
    "TimeCoalescence"
]

HEADER = [
    'NumberBinaries',
    'Version',
    'Date',
    'Owners',
    'Contributors',
    'Emails',
    'References',
    'Website',
    'Description'
]

UNITS = {
    "PrimaryMass":"M_sun",            
    "SecondaryMass":"M_sun",          
    "PrimarySpinParameter":"",
    "SecondarySpinParameter":"",            
    "PolarAnglePrimarySpin":"Rad",
    "AzimuthalAnglePrimarySpin":"Rad",
    "PolarAngleSecondarySpin":"Rad",
    "AzimuthalAngleSecondarySpin":"Rad",
    "OrbitalFrequency":"Hz", 
    "Eccentricity":"",
    "OrbitalFrequencyDerivative":"Hz^2",          
    "LuminosityDistance":"Mpc",   
    "EclipticLongitude":"Rad",      
    "EclipticLatitude":"Rad",
    "InclinationAngle":"Rad",
    "PolarisationAngle":"Rad",
    "OrbitalPhaseAngle":"Rad",
    "TimeCoalescence":"Seconds"
}

########################################################################################################
def validate_and_standardize_data(data: pd.DataFrame, user_header: dict) -> pd.DataFrame:
    """
    Validates and standardizes input data to ensure it matches the required format.
    
    Args:
        data (pd.DataFrame): Input data to be standardized.
        user_header (dict): Header for the hdf5 file with info about catalog content
    
    Returns:
        pd.DataFrame: Standardized data with the required columns.
        dict: Header for the hdf5 file with info about catalog content
    
    Raises:
        ValueError: If required columns are missing from the input data.
    """
    # Check if all required columns are present
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in data.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    standardized_data = pd.DataFrame()
    for column, expected_unit in UNITS.items():
                
        # Check if the column has a "units" attribute
        if hasattr(data[column], "attrs") and "units" in data[column].attrs:
            actual_unit = data[column].attrs["units"]
        else:
            raise ValueError(f"Column '{column}' is missing unit information.")
        
        # Validate units
        if actual_unit != expected_unit:
            raise ValueError(f"Column '{column}' has incorrect units. "
                             f"Expected: '{expected_unit}', Got: '{actual_unit}'")
        
        # Add the validated column to the standardized data
        standardized_data[column] = data[column]
        # Optional: Fill missing values with a default value (e.g., NaN or 0)
        standardized_data[column].fillna(value=np.nan, inplace=True)
        # copy units
        standardized_data[column].attrs["units"] = data[column].attrs["units"]

    # Check entries of Header
    for usr_head in user_header.keys():
        if usr_head not in HEADER:
            raise ValueError(f"Entry '{usr_head}' is missing from header.")
    
    return standardized_data, user_header

########################################################################################################
def save_to_hdf5(data: pd.DataFrame,  user_header: dict, output_file: str):
    """
    Saves standardized data to an HDF5 file.

    Args:
        data (pd.DataFrame): Standardized data to be saved.
        user_header (dict): Header for the hdf5 file with info about catalog content
        output_file (str): Path to the output HDF5 file.
    """
    with h5py.File(output_file, 'w') as hdf:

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
            dset.attrs.create("units", data=data[column].attrs["units"])
    print(f"HDF5 file saved to {output_file}")

########################################################################################################
def plot_hdf5_content(hdf5_file: str):
    """
    Plots the contents of an HDF5 file.

    Args:
        hdf5_file (str): Path to the HDF5 file.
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
