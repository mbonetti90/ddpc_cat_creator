# Project Overview
This project provides a standardized framework for producing homogeneous HDF5 catalogues from heterogeneous input datasets. The code is structured into three files:

- **func.py**: Contains core utility functions for data validation, standardization, HDF5 creation, and plotting.
- **main.py**: Serves as the main entry point, allowing users to read their own data, validate it, and generate standardized HDF5 files.
- **user.py**: Allows users to define custom logic for reading and preparing their data.

---

## Code Structure

### 1. `func.py`
This file contains core reusable functions:

- **`validate_and_standardize_data(data)`**:
  - Validates input data against required columns and ensures consistency.
  - Checks for correct units where applicable.

- **`create_hdf5(data, filename)`**:
  - Writes the standardized data into an HDF5 file with appropriate attributes.

- **`plot_hdf5_content(filename)`**:
  - Plots the content of an HDF5 file for quick visualization of datasets.

---

### 2. `main.py`
The main script handles user-specific execution:

- Reads input and output filenames from the command line using a parser.
- Imports user-defined logic from `user.py` to load custom data.
- Validates and standardizes the data using `validate_and_standardize_data`.
- Creates an HDF5 file using `create_hdf5`.
- Optionally visualizes the generated HDF5 file using `plot_hdf5_content`.

---

### 3. `user.py`
This file is designed for customization. Users should implement their own logic for reading their input data. The primary function is:

- **`load_user_data(input_filename)`**:
  - Reads and returns the user's input data as a Pandas DataFrame. Units are given as attributes to each column of the DataFrame.
  - Should align with the required structure and units for validation.

---

## Usage Instructions

1. **Install Dependencies**:
   Ensure you have the required Python libraries installed:
   ```bash
   pip install pandas numpy h5py matplotlib
   ```

2. **Prepare Input Data**:
   - Write a custom implementation in `user.py` to load your dataset.
   - Ensure your data has the following required columns:
     ```
     ["PrimaryMass", "SecondaryMass", "PrimarySpin", "SecondarySpin",
      "PolarAnglePrimarySpin", "AzimuthalAnglePrimarySpin",
      "PolarAngleSecondarySpin", "AzimuthalAngleSecondarySpin",
      "OrbitalFrequency", "Eccentricity", "OrbitalFrequencyDerivative",
      "LuminosityDistance", "EclipticLongitude", "EclipticLatitude",
      "InclinationAngle", "PolarisationAngle", "OrbitalPhaseAngle", "TimeCoalescence"]
     ```

3. **Run the Code**:
   Use the command-line interface provided in `main.py`:
   ```bash
   python main.py --input <input_file> --output <output_file> [--plot]
   ```
   - Replace `<input_file>` with your data file path.
   - Replace `<output_file>` with the desired HDF5 output file path.
   - Add `--plot` to visualize the HDF5 content.

4. **Example Command**:
   ```bash
   python main.py --input test.txt --output test.hdf5 --plot
   ```

---

## Example Workflow
1. Customize `load_user_data` in `user.py` to load your specific dataset.
2. Run `main.py` with your input and output file paths.
3. Inspect the generated HDF5 file for consistency.
4. (Optional) Visualize the HDF5 content using the `--plot` option.

---

## Notes
- Ensure that the input data conforms to the required structure and units before running the script.
- Modify `user.py` as needed to accommodate different input file formats or data sources.

---

