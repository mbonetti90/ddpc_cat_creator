import argparse
import numpy as np
from func import validate_and_standardize_data, complete_data, save_to_hdf5, plot_hdf5_content, load_user_data
from func import VERBOSE


def main():
    # Argument parser setup
    parser = argparse.ArgumentParser(description="Process and standardize input data into an HDF5 catalog.")
    parser.add_argument("--sourcetype", required=True, choices=["MBHB","EMRI","StellarBinaryBHBH","StellarBinaryWDWD","StellarBinaryNSNS","StellarBinaryBHNS","StellarBinaryNSWD"], help="The type of the source (e.g., MBHB, EMRI etc.).")
    parser.add_argument("--input_data", required=True, help="Path to the input data file (e.g., CSV,hdf5,etc.).")
    parser.add_argument("--input_header", required=False, help="Path to the input header file (txt file).")
    parser.add_argument("--input_metadata", required=True, help="Path to the input metadata file (txt file).")
    parser.add_argument("--output", required=True, help="Path to the output HDF5 file.")
    parser.add_argument("--plot", action="store_true", help="Option to plot the contents of the output HDF5 file.")
    parser.add_argument("--randomstate", action="store_true", default = 42, help="Choose seed for random number generator.")
    parser.add_argument("--verbose", required=False, action='store_true', help="Increase output verbosity, useful for debugging purposes.")
    args = parser.parse_args()

    # fix seed of random numbers
    np.random.seed(args.randomstate)
    # Set verbosity
    if args.verbose:
        VERBOSE = True

    # Load user data
    print(f"\nLoading metadata from {args.input_metadata} and data from {args.input_data}...")
    user_data, user_metadata = load_user_data(args.input_data, args.input_metadata, args.sourcetype)

    # Standardize and validate data
    print("\nValidating and standardizing data...")
    if args.input_header:
        print(f"\nGetting header info from {args.input_header}...")
        standardized_data, standardized_metadata = validate_and_standardize_data(user_data, user_metadata, args.sourcetype, args.input_header)
    else:
        standardized_data, standardized_metadata = validate_and_standardize_data(user_data, user_metadata, args.sourcetype)

    # Complete dataframe with columns that are needed by waveform
    standardized_data = complete_data(standardized_data, user_metadata, args.sourcetype)

    # Save the standardized data to an HDF5 file
    print(f"\nSaving standardized data to {args.output}...")
    save_to_hdf5(standardized_data, standardized_metadata, args.output, args.sourcetype)

    # Plot the contents of the HDF5 file (if requested)
    if args.plot:
        print(f"\nPlotting the contents of {args.output}...")
        plot_hdf5_content(args.output)

if __name__ == "__main__":
    main()
