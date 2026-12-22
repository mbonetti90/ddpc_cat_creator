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
import uuid
import warnings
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
    set_verbose,
    parse_metadata_file,
    output_path,
    parse_randomstate,
)

# -------------------------------------------------------------------------
# Temporary-file helpers (for interactive / notebook usage)
# -------------------------------------------------------------------------
_TEMP_FILES = []
_TEMP_ID = "0"

def _generate_temp_id():
    """New unique id for a batch of temp files (independent of the numpy random state)."""
    global _TEMP_ID
    _TEMP_ID = uuid.uuid4().hex[:12]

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

    # Write key: value lines. Lists become 'a; b' and a ';' inside a value is written '\;'.
    # The Description is enclosed in triple double quotes so that it can span multiple lines and
    # contain quotes, '#' and empty lines.
    with open(path, "w", encoding="utf-8") as f:
        for k, v in meta.items():
            if isinstance(v, np.ndarray):
                v = v.tolist()
            if isinstance(v, np.generic):
                v = v.item()
            if isinstance(v, bytes):
                v = v.decode("utf-8")
            if k == "Description":
                if isinstance(v, (list, tuple)):
                    v = "\n".join(map(str, v))
                if '"""' in str(v):
                    raise ValueError('The Description cannot contain triple double quotes (""").')
                line_val = f'"""{v}"""'
            elif isinstance(v, (list, tuple)):
                items = [str(x.decode("utf-8") if isinstance(x, bytes) else x) for x in v]
                if any("\n" in x for x in items):
                    raise ValueError(f"Metadata '{k}' cannot span multiple lines (only the Description can).")
                # ';' separates the items in the file: escape the ones inside an item
                line_val = "; ".join(x.replace(";", "\\;") for x in items)
            else:
                line_val = str(v)
                if "\n" in line_val:
                    raise ValueError(f"Metadata '{k}' cannot span multiple lines (only the Description can).")
                line_val = line_val.replace(";", "\\;")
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
def merge_hdf5(files, output, data_groups=("Binaries", "Astro"), delete_inputs=True, overwrite=False):
    """
    Merge a list of HDF5 catalogues (e.g. chunks of the same catalogue) into a single output file.

    Parameters
    ----------
    files         : list of str  -- input file paths to merge, in order
    output        : str          -- path of the merged output file
    data_groups   : tuple of str -- groups containing datasets to append; defaults to ("Binaries", "Astro").
                                    The "Metadata" group (attributes only) is copied from the first file,
                                    with NumberBinaries set to the total number of rows.
    delete_inputs : bool         -- delete the input files (and their _readme.md) after a successful merge.
    overwrite     : bool         -- replace `output` if it already exists (default: raise FileExistsError).

    All files are checked before writing: they must contain the same datasets in each group, the
    same SourceType, CommonDatasetName and HubbleFlow, and consistent row counts.

    The files must be the chunks of one catalogue, made with randomstate=(seed, chunk): the same
    RandomSeed, ChunkIndex = 0, 1, ..., K-1 in the order given, and the same number of rows in every
    chunk except the last (which may have fewer). The merged file has NumberChunks = K and
    RowsPerChunk = rows of chunk 0 (and no ChunkIndex), so it can be reproduced chunk by chunk (see
    define.py). Files made before RandomSeed existed (no RandomSeed, NumberChunks or ChunkIndex) are
    merged with a warning.
    """
    files = list(files)
    if not files:
        raise ValueError("No files to merge.")
    if os.path.abspath(output) in {os.path.abspath(f) for f in files}:
        raise ValueError("The output file cannot be one of the input files.")
    if os.path.exists(output) and not overwrite:
        raise FileExistsError(f"{output} already exists. Pass overwrite=True to replace it.")

    # ── 0. Check that the files are compatible ──────────────────────────────
    def describe(fname):
        with h5py.File(fname, "r") as f:
            groups = {g: sorted(f[g].keys()) for g in data_groups if g in f and len(f[g].keys()) > 0}
            rows = {g: {f[g][k].shape[0] for k in f[g].keys()} for g in groups}
            meta = {k: f["Metadata"].attrs.get(k) for k in ("SourceType", "CommonDatasetName", "HubbleFlow")}
        for g, r in rows.items():
            if len(r) != 1:
                raise ValueError(f"{fname}: datasets in group '{g}' have different lengths {sorted(r)}.")
        return groups, {g: r.pop() for g, r in rows.items()}, meta

    def random_info(fname):
        with h5py.File(fname, "r") as f:
            return {k: f["Metadata"].attrs.get(k) for k in ("RandomSeed", "NumberChunks", "RowsPerChunk", "ChunkIndex")}

    ref_groups, _, ref_meta = describe(files[0])
    total_rows = 0
    chunk_rows = []
    for fname in files:
        groups, rows, meta = describe(fname)
        if groups.keys() != ref_groups.keys():
            raise ValueError(f"{fname} has groups {sorted(groups)}, {files[0]} has {sorted(ref_groups)}.")
        for g in groups:
            if groups[g] != ref_groups[g]:
                diff = sorted(set(groups[g]) ^ set(ref_groups[g]))
                raise ValueError(f"Group '{g}' of {fname} does not have the same datasets as {files[0]}: {diff}")
        if meta != ref_meta:
            raise ValueError(f"{fname} has {meta}, {files[0]} has {ref_meta}.")
        total_rows += rows.get("Binaries", 0)
        chunk_rows.append(rows.get("Binaries", 0))

    # chunks of one catalogue: same seed, ChunkIndex 0..K-1 in order, equal sizes except the last
    rand = [random_info(fname) for fname in files]
    if all(v is None for r in rand for v in r.values()):
        number_chunks = None
        warnings.warn("The files have no RandomSeed / ChunkIndex metadata (made with an older version): "
                      "merged without NumberChunks; the random columns cannot be traced to a seed.")
    else:
        not_chunks = [fname for fname, r in zip(files, rand) if r["ChunkIndex"] is None]
        if not_chunks:
            raise ValueError(
                f"merge_hdf5 joins the chunks of one catalogue, made with randomstate=(seed, chunk), chunk = 0, 1, ...: "
                f"{not_chunks} have no ChunkIndex (a catalogue made in one pass, or already merged, has NumberChunks)."
            )
        seeds = [int(r["RandomSeed"]) for r in rand]
        if len(set(seeds)) != 1:
            raise ValueError(f"The chunks of one catalogue must have the same RandomSeed; got {seeds} for {files}.")
        chunks = [int(r["ChunkIndex"]) for r in rand]
        if chunks != list(range(len(files))):
            raise ValueError(f"The chunks must be given in order with ChunkIndex 0..{len(files) - 1}; got {chunks} for {files}.")
        rows_per_chunk = chunk_rows[0]
        if any(r != rows_per_chunk for r in chunk_rows[:-1]) or chunk_rows[-1] > rows_per_chunk:
            raise ValueError(f"Every chunk must have the same number of rows except the last, which may have fewer "
                             f"(the catalogue is then reproducible from RowsPerChunk); got {chunk_rows} rows for {files}.")
        number_chunks = len(files)

    def copy_attributes(src, dst):
        for key, val in src.attrs.items():
            dst.attrs[key] = val

    # ── 1. Data groups: datasets appended across all files ──────────────────
    try:
        with h5py.File(output, "w") as out:
            for group_name, dataset_names in ref_groups.items():
                with h5py.File(files[0], "r") as f:
                    copy_attributes(f[group_name], out.create_group(group_name))
                for ds_name in dataset_names:
                    full_path = f"{group_name}/{ds_name}"
                    offset = 0
                    for i, fname in enumerate(files):
                        with h5py.File(fname, "r") as f:
                            src = f[full_path]
                            chunk = src[()]
                            n = chunk.shape[0]
                            if i == 0:
                                ds = out.create_dataset(full_path, data=chunk, dtype=src.dtype,
                                                        maxshape=(None,) + chunk.shape[1:], chunks=True,
                                                        compression="gzip")
                                copy_attributes(src, ds)
                            else:
                                out[full_path].resize(offset + n, axis=0)
                                out[full_path][offset: offset + n] = chunk
                            offset += n

            # ── 2. Metadata: from the first file, with the total number of rows ──
            with h5py.File(files[0], "r") as f:
                meta = out.create_group("Metadata")
                copy_attributes(f["Metadata"], meta)
                meta.attrs["NumberBinaries"] = total_rows
                if number_chunks is not None:
                    del meta.attrs["ChunkIndex"]
                    meta.attrs["NumberChunks"] = number_chunks
                    meta.attrs["RowsPerChunk"] = rows_per_chunk
    except Exception:
        if os.path.exists(output):
            os.remove(output)
        raise

    # ── 3. Write README for the merged file ──────────────────────────────────
    readme_path = output.replace(".hdf5", "_readme.md")
    write_hdf5_readme(output, output_readme_path=readme_path)
    print(f"Merged {len(files)} files ({total_rows} binaries) into {output}; readme saved to {readme_path}.")

    # ── 4. Delete input files only after the output is safely written ────────
    if delete_inputs:
        for fname in files:
            os.remove(fname)
            readme = fname.replace(".hdf5", "_readme.md")
            if os.path.exists(readme):
                os.remove(readme)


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
    randomstate=42,
    read: str = None,
    update: bool = False,
    update_replace: bool = False,
    verbose: bool = False,
    overwrite: bool = False,
):
    """
    Programmatic entrypoint that performs the same operations as main().

    Modes (exactly one):
      - create (default): needs input_data, input_metadata and output. The file is written to
        `<output without .hdf5>_<CommonDatasetName>.hdf5`. If that file exists, FileExistsError is
        raised (before any processing) unless overwrite=True.
      - read: needs only `read` (exact path of an existing catalogue).
      - update / update_replace: needs input_data, input_metadata and output, where output is the
        exact path of an existing catalogue (e.g. the `..._<CommonDatasetName>.hdf5` written by create).

    All file inputs (input_data, input_metadata, input_header, input_data_astro) must be
    file path strings because downstream functions in func.py expect to read files.
    Use write_temp_inputs() to create them from in-memory objects.

    randomstate: seed of the random sampling of missing optional columns (default 42): an integer, or
      (seed, chunk) with chunk = 0, 1, ..., K-1 when a big catalogue is made in K chunks to be joined with
      merge_hdf5 (an integer seed is the same as (seed, 0)). Each sampled column has its own generator,
      derived from the seed, the chunk and the column name, so its values do not depend on the other
      columns. Use a different seed for each catalogue (population), and the same seed for all the chunks
      of one catalogue. The seed and the chunk are stored in the metadata (RandomSeed, NumberChunks and
      RowsPerChunk, or ChunkIndex): see define.py.

    Returns (data QTable, metadata dict, astro QTable or None).
    """
    set_verbose(verbose)

    # ---------------------------------------------------------------- choose and check the mode
    if update and update_replace:
        raise ValueError("Choose only one of update and update_replace.")

    if read is not None:
        extra = {"input_data": input_data, "input_metadata": input_metadata, "output": output,
                 "input_header": input_header, "input_data_astro": input_data_astro}
        extra = [k for k, v in extra.items() if v is not None]
        if update or update_replace or extra:
            raise ValueError(f"Read mode takes only `read`; do not combine it with update or {extra}.")
        mode = "read"
    else:
        mode = "update" if (update or update_replace) else "create"
        needed = {"input_data": input_data, "input_metadata": input_metadata, "output": output}
        missing = [k for k, v in needed.items() if v is None]
        if missing:
            raise ValueError(
                f"{mode.capitalize()} mode needs input_data, input_metadata and output; missing: {missing}. "
                "To read an existing catalogue use read=<path>."
            )
        not_paths = [k for k, v in {**needed, "input_header": input_header, "input_data_astro": input_data_astro}.items()
                     if v is not None and not isinstance(v, str)]
        if not_paths:
            raise TypeError(
                f"{not_paths} must be file path strings. "
                "If you have in-memory data, use write_temp_inputs() to create temporary files."
            )

    if overwrite and mode != "create":
        raise ValueError("overwrite applies only to create mode (use update_replace to change an existing file).")
    if mode == "create":
        parse_randomstate(randomstate)  # check it before any processing

    try:
        ######################################################################################
        if mode == "create":
            # check the output first: processing a large catalogue only to fail at the end is annoying
            common_dataset_name = parse_metadata_file(input_metadata).get("CommonDatasetName")
            if common_dataset_name:
                final_path = output_path(output, common_dataset_name)
                if os.path.exists(final_path) and not overwrite:
                    raise FileExistsError(
                        f"{final_path} already exists. Pass overwrite=True (CLI: --overwrite) to replace it, "
                        "or update=True / update_replace=True to add columns or metadata to it."
                    )
            print(f"\nLoading metadata from {input_metadata} ...")
            print(f"\nLoading data from {input_data}...")
            if input_data_astro:
                print(f"\nLoading additional astrophysical data from {input_data_astro}...")
            user_data, user_metadata, astro_data = load_user_data(input_data, input_metadata, sourcetype, input_data_astro)

            print("\nValidating and standardizing data...")
            if input_header:
                print(f"Getting header info from {input_header}...")
            standardized_data, standardized_metadata = standardize_data(user_data, user_metadata, sourcetype, input_header)

            # Complete dataframe with columns that are needed by waveform. Missing optional columns are
            # sampled with one generator per column, from randomstate (the global numpy state is not used).
            standardized_data, standardized_metadata = validate_and_complete_data(
                standardized_data, standardized_metadata, sourcetype, randomstate=randomstate
            )

            print(f"\nSaving standardized data to {output}...")
            out_path = save_to_hdf5(standardized_data, standardized_metadata, output, sourcetype, astro_data)

            if plot:
                print(f"\nPlotting the contents of {out_path}...")
                plot_hdf5_content(out_path)

            return standardized_data, standardized_metadata, astro_data

        ######################################################################################
        if mode == "read":
            print(f"\nReading contents of existing HDF5 file {read}...")
            result = read_or_update_hdf5(read, sourcetype)
            if plot:
                print(f"\nPlotting the contents of {read}...")
                plot_hdf5_content(read)
            return result

        ######################################################################################
        # update / update_replace
        if not os.path.exists(output):
            raise FileNotFoundError(
                f"HDF5 file to update not found: {output}. Give the exact path of the existing catalogue "
                "(create mode writes '<output>_<CommonDatasetName>.hdf5')."
            )
        print(f"\nUpdating existing HDF5 file {output} with new data from {input_data} and metadata from {input_metadata}...")
        new_user_data, new_user_metadata, astro_data = load_user_data(input_data, input_metadata, sourcetype, input_data_astro)

        print("\nValidating and standardizing data...")
        if input_header:
            print(f"Getting header info from {input_header}...")
        standardized_data, standardized_metadata = standardize_data(new_user_data, new_user_metadata, sourcetype, input_header)

        result = read_or_update_hdf5(output, sourcetype, standardized_data, standardized_metadata,
                                     overwrite=update_replace, new_astro_columns=astro_data)
        if plot:
            print(f"\nPlotting the contents of updated file {output}...")
            plot_hdf5_content(output)
        return result

    finally:
        if len(_TEMP_FILES) > 0:
            print("\nCleaning up temporary files in tmp/...")
            _cleanup_temp_files()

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
        required=False,
        choices=[
            "MBHB",
            "EMRI",
            "StellarBinaryBHBH",
            "StellarBinaryWDWD",
            "StellarBinaryNSNS",
            "StellarBinaryBHNS",
            "StellarBinaryNSWD",
        ],
        help="The type of the source (e.g., MBHB, EMRI etc.). Required except with --read, where it is taken from the file.",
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
        help="Seed of the random sampling of missing optional columns (non-negative integer, default 42).",
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=None,
        help="Index (0, 1, ..., K-1) of this chunk when a big catalogue is made in K chunks: the sampling uses "
             "(randomstate, chunk), and the chunks are joined with merge_hdf5.",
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
    parser.add_argument(
        "--overwrite", required=False, action="store_true", help="Create mode: replace the output file if it already exists (default: stop with an error)."
    )

    args = parser.parse_args()
    if args.read is None and args.sourcetype is None:
        parser.error("--sourcetype is required unless --read is specified.")
    if args.read is None and (args.input_data is None or args.input_metadata is None or args.output is None):
        parser.error("--input_data, --input_metadata and --output are required unless --read is specified.")
    if args.read is not None and any(v is not None for v in (args.input_data, args.input_metadata, args.output, args.input_header, args.input_data_astro)):
        parser.error("--read takes only the file to read (and optionally --sourcetype, --plot, --verbose).")
    if args.read is not None and (args.update or args.update_replace):
        parser.error("--read cannot be used together with --update or --update_replace.")
    if args.update and args.update_replace:
        parser.error("Please provide only one of --update or --update_replace.")
    if args.overwrite and (args.read is not None or args.update or args.update_replace):
        parser.error("--overwrite applies only to create mode.")

    for name, value in vars(args).items():
        print(f"{name} = {value!r}")

    process_catalog(
        sourcetype=args.sourcetype,
        input_data=args.input_data,
        input_metadata=args.input_metadata,
        output=args.output,
        input_header=args.input_header,
        input_data_astro=args.input_data_astro,
        plot=args.plot,
        randomstate=args.randomstate if args.chunk is None else (args.randomstate, args.chunk),
        read=args.read,
        update=args.update,
        update_replace=args.update_replace,
        verbose=args.verbose,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()