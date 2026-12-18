#!/usr/bin/env python3
"""
Command-line and programmatic entrypoint for creating standardized HDF5 catalogs.

This module exposes:
- main(): CLI entrypoint (unchanged behaviour for users calling the script).
- process_catalog(...): programmatic entrypoint intended for use from notebooks or other Python
  code but still requiring file paths as strings for input_data and input_metadata,
  because the downstream functions in func.py expect paths and read files.

Helpers:
- write_temp_inputs(data_obj, metadata_obj, header_obj=None):
    write DataFrame/dict to temporary files and return paths. If header_obj is
    provided (either a dict mapping canonical_name -> "column[unit]" or a path
    string), write or reuse a header file and return its path as a third value.

Usage as script (see README for details):
    python catalog_maker.py --sourcetype MBHB --input_data data.csv --input_metadata meta.txt --output out.h5

Usage from a Jupyter notebook (example), using helper to create temp files (you need to provide data, metadata, and optionally header mapping in memory):
    from catalog_maker import write_temp_inputs, write_header_file, process_catalog
    data_path, meta_path, header_path = write_temp_inputs(df, meta_dict, header_mapping)
    process_catalog(
        sourcetype="MBHB",
        input_data=data_path,
        input_metadata=meta_path,
        output="out/my_catalog.h5",
        input_header=header_path,
        verbose=False,
    )
"""

import argparse
import atexit
import os
import re
import tempfile
import numpy as np
import pandas as pd
import h5py

# Import func utilities
from func import (
    standardize_data,
    validate_and_complete_data,
    save_to_hdf5,
    plot_hdf5_content,
    load_user_data,
    read_or_update_hdf5,
    write_hdf5_readme,
    set_verbose_true,
)

# -------------------------------------------------------------------------
# Temporary-file helpers (for interactive / notebook usage)
# -------------------------------------------------------------------------
_TEMP_FILES = []
_TEMP_ID = 0#np.random.randint(0, 1_000_000)

def _generate_temp_id():
    global _TEMP_ID
    _TEMP_ID = np.random.randint(0, 1_000_000)

def _register_temp_file(path):
    """Register a temporary file path for cleanup at process exit."""
    _TEMP_FILES.append(path)

def _cleanup_temp_files():
    """Remove all registered temporary files generated in tmp/ folder."""
    for p in list(_TEMP_FILES):
        try:
            if os.path.exists(p):
                os.remove(p)
        except Exception:
            pass
    _TEMP_FILES.clear()

# -------------------------------------------------------------------------
# Temporary DataFrame writer
# -------------------------------------------------------------------------
def write_temp_dataframe_to_csv(
    df: pd.DataFrame,
    data_type: str = "data"
) -> str:
    """
    Write a pandas.DataFrame-like object to a temporary CSV file.
    Returns the path to the temporary file (string).

    Raises RuntimeError if pandas is not available.
    """
    
    if not isinstance(df, pd.DataFrame):
        # try to coerce (duck-typing)
        try:
            df = pd.DataFrame(df)
        except Exception:
            raise TypeError("Input is not a pandas DataFrame and cannot be coerced to one")

    # tf = tempfile.NamedTemporaryFile(delete=False, suffix=".csv", prefix="catalog_data_")
    # path = tf.name
    # tf.close()
    if not os.path.exists("tmp"):
        os.makedirs("tmp")
    if data_type == "astro":
        path = f"tmp/catalog_data_astro_{_TEMP_ID}.csv"
    else:
        path = f"tmp/catalog_data_{_TEMP_ID}.csv"
    # Write DataFrame to CSV without index column
    df.to_csv(path,index=False)
    _register_temp_file(path)
    return path


def write_temp_dataframe_to_hdf5(
    df: pd.DataFrame,
    data_type: str = "data"
) -> str:
    """
    Write a pandas.DataFrame-like object to a temporary HDF5 file.
    Returns the path to the temporary file (string).

    Notes:
    - Uses pandas.to_hdf(..., key="data", format="fixed") for fast local temp I/O.
    - Requires the PyTables dependency (import name: tables).
    """
    if not isinstance(df, pd.DataFrame):
        try:
            df = pd.DataFrame(df)
        except Exception:
            raise TypeError("Input is not a pandas DataFrame and cannot be coerced to one")

    if not os.path.exists("tmp"):
        os.makedirs("tmp")

    if data_type == "astro":
        path = f"tmp/catalog_data_astro_{_TEMP_ID}.h5"
    else:
        path = f"tmp/catalog_data_{_TEMP_ID}.h5"

    try:
        df.to_hdf(path, key="data", mode="w", format="fixed")
    except ImportError as exc:
        raise ImportError(
            "Writing temporary HDF5 files requires the 'tables' package (PyTables). "
            "Install it (e.g. pip install tables) or use temp_data_format='csv'."
        ) from exc

    _register_temp_file(path)
    return path


def write_temp_dataframe(
    df: pd.DataFrame,
    data_type: str = "data",
    temp_data_format: str = "csv",
) -> str:
    """Write DataFrame-like input to a temporary file in CSV or HDF5 format."""
    df_size = len(df)
    if df_size > 1e5 and temp_data_format == "csv":
        print(f"Warning: writing a large DataFrame with {df_size} rows to CSV may be slow. Switching to temp_data_format='hdf5' for faster I/O.")
        temp_data_format = "hdf5"

    fmt = str(temp_data_format).strip().lower()
    if fmt in ("csv",):
        return write_temp_dataframe_to_csv(df, data_type=data_type)
    if fmt in ("hdf5", "h5"):
        return write_temp_dataframe_to_hdf5(df, data_type=data_type)

    raise ValueError(
        f"Unsupported temp_data_format='{temp_data_format}'. Use 'csv' or 'hdf5'."
    )

# -------------------------------------------------------------------------
# Temporary metadata writer
# -------------------------------------------------------------------------
def write_temp_metadata_dict(
    meta: dict
) -> str:
    """
    Write a metadata mapping (dict-like) to a temporary text file with
    key: value lines. Returns the path to the temporary file.

    The 'Description' field, if present and containing newlines, will be
    enclosed in double quotes so the downstream parser can read multi-line values.
    """
    if not isinstance(meta, dict):
        raise TypeError("Metadata must be provided as a dict when using write_temp_metadata_dict")

    # tf = tempfile.NamedTemporaryFile(delete=False, suffix=".txt", prefix="catalog_meta_")
    # path = tf.name
    # tf.close()
    if not os.path.exists("tmp"):
        os.makedirs("tmp")
    path = f"tmp/catalog_meta_{_TEMP_ID}.txt"

    # Write key: value lines. Preserve multi-line Description if present by enclosing in double quotes.
    with open(path, "w", encoding="utf-8") as f:
        for k, v in meta.items():
            # If value is a list, join with comma and space
            if isinstance(v, (list, tuple)):
                line_val = "; ".join(map(str, v))
            else:
                line_val = str(v)
            # If the key is Description and contains newlines, ensure double quotes
            if k.lower() == "description" and "\n" in line_val:
                # Enclose in double quotes as requested in README
                line_val = f"\"{line_val}\""
            f.write(f"{k}: {line_val}\n")

    _register_temp_file(path)
    return path

# -------------------------------------------------------------------------
# Strict header helper (enforces value includes unit in brackets)
# -------------------------------------------------------------------------
_VALUE_WITH_UNIT_RE = re.compile(r"^[^\[\]]+\[[^\[\]]*\]$")

def _normalize_and_validate_value(v):
    # Normalize: remove all whitespace (spaces, tabs, newlines, NBSP, ...)
    s = re.sub(r"\s+", "", str(v))
    # Validate canonical form column[unit]
    if not bool(_VALUE_WITH_UNIT_RE.match(s)):
        raise ValueError(
            f"Header mapping value must be of the form 'column[unit]'; got: {v!r} -> normalized: {s!r}"
        )
    return s

def write_temp_header_file(
    mapping: dict
) -> str:
    """
    Write the header mapping to `path` (or to a temporary file if path is None).

    mapping: dict canonical_key -> "column[unit]"
      Example: {"PrimaryMassSourceFrame": "m1[Msun]", "OrbitalFrequencySourceFrame": "f[Hz]"}

    Returns the path to the written header file (string).

    The function enforces that mapping is a dict and that each mapping value
    is a string containing units in square brackets. It writes lines of the
    form 'Key: Value' and returns the path (temporary if path is None).
    """
    # Basic checks: mapping must be dict, keys and values must be strings, values must contain [unit]
    if not isinstance(mapping, dict):
        raise TypeError("Header mapping must be a dict: canonical_key -> 'column[unit]'")

    content_lines = []
    for key, value in mapping.items():
        #print(f"Processing header mapping: {key} -> {value}")
        # normalize and validate
        if not isinstance(key, str):
            raise TypeError("Header mapping keys must be strings (canonical names)")
        if not isinstance(value, str):
            raise TypeError("Header mapping values must be strings of the form 'column[unit]'")
        normalized_val = _normalize_and_validate_value(value)
        content_lines.append(f"{key}: {normalized_val}")
    content = "\n".join(content_lines) + "\n"

    # Write to temporary file    
    if not os.path.exists("tmp"):
        os.makedirs("tmp")
    path = f"tmp/catalog_header_{_TEMP_ID}.txt"

    with open(path, "w", encoding="utf-8") as fh:
        fh.write(content)

    # Register for cleanup if it's a temp file created here
    _register_temp_file(path)
    return path


def write_temp_inputs(
    data_obj: pd.DataFrame | str, 
    metadata_obj: dict | str, 
    header_obj: dict | str = None,
    astro_obj: pd.DataFrame | str = None,
    temp_data_format: str = "csv",
) -> tuple[str, str, str | None, str | None]:
    """
    Convenience helper that accepts:
      - data_obj: pandas.DataFrame or other table-like -> writes CSV temp file (unless a path is provided)
      - metadata_obj: dict or pandas.DataFrame -> writes metadata text temp file (unless a path is provided)
      - header_obj: optional; either
          * a dict mapping canonical_key -> "column[unit]" (will be written to a temp header file)
          * a path string to an existing header file
          * None (no header file)
      - astro_obj: optional additional astrophysical data; either
          * a pandas.DataFrame (will be written to a temp CSV file)
          * a path string to an existing data file
          * None (no Astro group)
      - temp_data_format: temporary format for DataFrame-like inputs.
          * "csv" (default)
          * "hdf5" (or "h5")

    Returns (data_path, metadata_path, header_path_or_None, astro_path_or_None) as strings.

    Notes:
    - The pipeline expects file paths; this helper lets notebook users create temporary files
      and obtain paths to pass to run().
    - Temporary files are registered for cleanup at interpreter exit.
    """

    _generate_temp_id() # ensure a new random ID for this batch of temp files to avoid collisions in the tmp/ folder

    data_path = None
    meta_path = None
    header_path = None
    astro_path = None

    # Data
    if isinstance(data_obj, str) and os.path.exists(data_obj):
        data_path = data_obj
    else:
        # attempt DataFrame write
        data_path = write_temp_dataframe(data_obj, temp_data_format=temp_data_format)

    # Metadata
    if isinstance(metadata_obj, str) and os.path.exists(metadata_obj):
        meta_path = metadata_obj
    else:
        # attempt dict write;
        if isinstance(metadata_obj, dict):
            meta_path = write_temp_metadata_dict(metadata_obj)

    # Header (optional)
    if header_obj is None:
        header_path = None
    elif isinstance(header_obj, str) and os.path.exists(header_obj):
        header_path = header_obj
    else:
        if isinstance(header_obj, dict):
            # write header mapping to temp file (must follow strict "col[unit]" values)
            header_path = write_temp_header_file(header_obj)

    # Astro data (optional, no validation)
    if astro_obj is None:
        astro_path = None
    elif isinstance(astro_obj, str) and os.path.exists(astro_obj):
        astro_path = astro_obj
    else:
        astro_path = write_temp_dataframe(
            astro_obj,
            data_type="astro",
            temp_data_format=temp_data_format,
        )

    return data_path, meta_path, header_path, astro_path

###########################################################################################
###########################################################################################
def merge_hdf5(files, output, data_groups=("Binaries", "Astro")):
    """
    Merge a list of HDF5 files into a single output file.

    Parameters
    ----------
    files       : list of str  -- input file paths to merge
    output      : str          -- path of the merged output file
    data_groups : tuple of str -- groups containing datasets to append;
                                  defaults to ("Binaries", "Astro").
                                  The "Metadata" group (attributes only) is
                                  always copied from the first file.
    """

    def copy_attributes(src, dst, total_rows=None):
        for key, val in src.attrs.items():
            if key == "NumberBinaries":
                # This attribute will be updated to reflect the total number of rows after merging, so we skip copying it from the first file
                if total_rows is not None:
                    dst.attrs[key] = total_rows
            else:   
                dst.attrs[key] = val

    # Astro group is optional, so we check if it exists in the first file before trying to copy attributes
    astro_group_exists = False
    with h5py.File(files[0], "r") as f:
        astro_group_exists = "Astro" in f and len(f["Astro"].keys()) > 0

    if "Astro" in data_groups and not astro_group_exists:
        print("Warning: 'Astro' group specified for merging but not found in the first file. It will be skipped.")
        data_groups = tuple(g for g in data_groups if g != "Astro")

    with h5py.File(output, "w") as out:

        # ── 1. Data groups: flat, datasets only, appended across all files ───
        for group_name in data_groups:

            with h5py.File(files[0], "r") as f:
                copy_attributes(f[group_name], out.create_group(group_name))
                dataset_names = list(f[group_name].keys())

            for ds_name in dataset_names:
                full_path = f"{group_name}/{ds_name}"
                offset    = 0

                for i, fname in enumerate(files):
                    with h5py.File(fname, "r") as f:
                        chunk = f[full_path][()]
                        n     = chunk.shape[0]

                        if i == 0:
                            ds = out.create_dataset(
                                full_path,
                                data     = chunk,
                                maxshape = (None,) + chunk.shape[1:],
                                chunks   = True,
                            )
                            copy_attributes(f[full_path], ds)
                        else:
                            out[full_path].resize(offset + n, axis=0)
                            out[full_path][offset : offset + n] = chunk

                        offset += n

        # ── 2. Metadata: attributes only, first file is enough with the exeption of updating the NumberBinaries attribute ────────────────

        # find the total number of rows in the merged datasets (assuming all datasets in the group have the same number of rows)
        total_rows = offset

        with h5py.File(files[0], "r") as f:
            copy_attributes(f["Metadata"], out.create_group("Metadata"), total_rows=total_rows)

    # ── 3. Write README for the merged file ───────────────────────────────────────────────
    readme_path = output.replace(".hdf5","_readme.md")
    write_hdf5_readme(output, output_readme_path=readme_path)
    print(f"updated readme file saved to {readme_path}.")

    # ── 4. Delete input files only after the output is safely written ─────────
    for fname in files:
        os.remove(fname) # remove input file
        os.remove(fname.replace(".hdf5", "_readme.md")) # remove corresponding readme if exists


###########################################################################################
###########################################################################################
# -------------------------------------------------------------------------
# Core programmatic function (preserves file-path semantics)
# -------------------------------------------------------------------------
###########################################################################################
###########################################################################################
def process_catalog(
    sourcetype: str,
    input_data: str = None,
    input_metadata: str = None,
    output: str = None,
    input_header: str = None,
    input_data_astro: str = None,
    plot: bool = False,
    randomstate: int = 42,
    read: str = None,
    update: bool = False,
    update_replace: bool = False,
    verbose: bool = False,
) -> None:
    """
    Programmatic entrypoint that performs the same operations as main().

    All file inputs (input_data, input_metadata, input_header, input_data_astro) must be
    file path strings because downstream functions in func.py expect to read files.

    Parameters are the same as the CLI flags.
    """
    # Validate that inputs are strings (paths). This keeps behavior identical to CLI mode.
    if not isinstance(input_data, str) or not isinstance(input_metadata, str):
        raise TypeError(
            "input_data and input_metadata must be file path strings. "
            "If you have in-memory data, use write_temp_inputs() to create temporary files."
        )

    # fix seed of random numbers
    np.random.seed(int(randomstate))

    # Set verbosity via func.set_verbose_true() if requested
    if verbose:
        try:
            set_verbose_true()
        except Exception:
            pass

    ######################################################################################
    if (input_data is not None 
        and input_metadata is not None 
        and output is not None
        and read is None 
        and not(update) 
        and not(update_replace)
        ):
        # Load user data (delegates to func.load_user_data which expects paths)
        print(f"\nLoading metadata from {input_metadata} ...")
        print(f"\nLoading data from {input_data}...")
        if input_data_astro:
            print(f"\nLoading additional astrophysical data from {input_data_astro}...")
        
        user_data, user_metadata, astro_data = load_user_data(input_data, input_metadata, sourcetype, input_data_astro)

        # Standardize and validate data
        print("\nValidating and standardizing data...")
        if input_header:
            print(f"Getting header info from {input_header}...")
            standardized_data, standardized_metadata = standardize_data(
                user_data, user_metadata, sourcetype, input_header
            )
        else:
            standardized_data, standardized_metadata = standardize_data(
                user_data, user_metadata, sourcetype
            )

        # Complete dataframe with columns that are needed by waveform
        standardized_data, standardized_metadata = validate_and_complete_data(standardized_data, standardized_metadata, sourcetype)

        # Save the standardized data to an HDF5 file
        print(f"\nSaving standardized data to {output}...")
        save_to_hdf5(standardized_data, standardized_metadata, output, sourcetype, astro_data)

        # Plot the contents of the HDF5 file (if requested)
        if plot:
            print(f"\nPlotting the contents of {output}...")
            plot_hdf5_content(output)

        return_data, return_metadata, return_astro_data = standardized_data, standardized_metadata, astro_data

    ######################################################################################
    if (read is not None 
        and input_data is None 
        and input_metadata is None
        and output is None
        and not(update)
        and not(update_replace)
        ):
        # Read contents of existing HDF5 file
        print(f"\nReading contents of existing HDF5 file {read}...")

        return_data, return_metadata, return_astro_data = read_or_update_hdf5(read, sourcetype)

        if plot:
            print(f"\nPlotting the contents of {read}...")
            plot_hdf5_content(read)

    ######################################################################################
    if ((update or update_replace) 
        and not(read)
        ):

        if not os.path.exists(output):
            raise FileNotFoundError(f"HDF5 file not found: {output}. Plaease provide a valid existing file to update.")

        if input_data is None or input_metadata is None or output is None:
            raise ValueError(f"To update an existing HDF5 file, please provide --input_data (provided:{input_data}), --input_metadata (provided:{input_metadata}), and --output (provided:{output}).")

        print(f"\nUpdating existing HDF5 file {output} with new data from {input_data} and metadata from {input_metadata}...")

        # Load user data (delegates to func.load_user_data which expects paths)
        print(f"\nLoading metadata from {input_metadata} and data from {input_data}...")
        new_user_data, new_user_metadata, astro_data = load_user_data(input_data, input_metadata, sourcetype, input_data_astro)

        # Standardize data
        print("\nValidating and standardizing data...")
        if input_header:
            print(f"Getting header info from {input_header}...")
            standardized_data, standardized_metadata = standardize_data(
                new_user_data, new_user_metadata, sourcetype, input_header
            )
        else:
            standardized_data, standardized_metadata = standardize_data(
                new_user_data, new_user_metadata, sourcetype
            )

        return_data, return_metadata, return_astro_data = read_or_update_hdf5(output, sourcetype, standardized_data, standardized_metadata, overwrite=update_replace, new_astro_columns=astro_data)

        if plot:
            print(f"\nPlotting the contents of updated file {output}...")
            plot_hdf5_content(output)

    ######################################################################################
    if len(_TEMP_FILES) > 0:
        print("\nCleaning up temporary files in tmp/...")
        # Cleanup temporary files created during this process (if any)
        _cleanup_temp_files()

    return return_data, return_metadata, return_astro_data

###########################################################################################
###########################################################################################
###########################################################################################

def main():
    """CLI entrypoint: parse args and call run()."""
    parser = argparse.ArgumentParser(
        description="Process and standardize input data into an HDF5 catalog."
    )
    parser.add_argument(
        "--sourcetype",
        required=True,
        choices=[
            "MBHB",
            "EMRI",
            "StellarBinaryBHBH",
            "StellarBinaryWDWD",
            "StellarBinaryNSNS",
            "StellarBinaryBHNS",
            "StellarBinaryNSWD",
        ],
        help="The type of the source (e.g., MBHB, EMRI etc.).",
    )
    parser.add_argument(
        "--input_data",
        required=False,
        help="Path to the input data file (e.g., CSV,hdf5,etc.).",
    )
    parser.add_argument(
        "--input_header", required=False, help="Path to the input header file (txt file)."
    )
    parser.add_argument(
        "--input_metadata", required=False, help="Path to the input metadata file (txt file)."
    )
    parser.add_argument(
        "--input_data_astro",
        required=False,
        help="Path to an additional astrophysical data file (CSV, HDF5, etc.) to be saved in the 'Astro' group. Must have the same number of rows as --input_data. No column or unit validation is applied.",
    )
    parser.add_argument(
        "--output", required=False, help="Path to the output HDF5 file."
    )
    parser.add_argument(
        "--plot", action="store_true", help="Option to plot the contents of the output HDF5 file."
    )
    parser.add_argument(
        "--randomstate",
        type=int,
        default=42,
        help="Choose seed for random number generator (integer).",
    )
    parser.add_argument(
        "--verbose", required=False, action="store_true", help="Increase output verbosity."
    )
    parser.add_argument(
        "--read", required=False, help="Read an existing HDF5 file and return its contents."
    )
    parser.add_argument(
        "--update", required=False, action="store_true", help="Update an existing HDF5 file with new data provided via --input_data and --input_metadata."
    )
    parser.add_argument(
        "--update_replace", required=False, action="store_true", help="Update an existing HDF5 file with new data provided via --input_data and --input_metadata. Existing entries with the same dataset name will be replaced."
    )

    args = parser.parse_args()
    if args.input_data is None and args.input_metadata is None and args.read is None:
        parser.error("--input_data and --input_metadata are required unless --read is specified.")

    if args.input_data is not None and args.input_metadata is not None and args.read is not None:
        parser.error("--read is specified, no need to provide --input_data or --input_metadata. Just provide --read <file>.")

    if args.read is not None and (args.update or args.update_replace):
        parser.error("--read cannot be used together with --update or --update_replace.")

    if args.update and args.update_replace:
        parser.error("Please provide only one of --update or --update_replace.")

    for name, value in vars(args).items():
        print(f"{name} = {value!r}")

    processed_data = process_catalog(
        sourcetype=args.sourcetype,
        input_data=args.input_data,
        input_metadata=args.input_metadata,
        output=args.output,
        input_header=args.input_header,
        input_data_astro=args.input_data_astro,
        plot=args.plot,
        randomstate=args.randomstate,
        read=args.read,
        update=args.update,
        update_replace=args.update_replace,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()