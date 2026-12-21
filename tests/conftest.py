import os
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATES = os.path.join(REPO, "template_files")
sys.path.insert(0, REPO)

import catalog_maker as cm  # noqa: E402
import define as d  # noqa: E402


@pytest.fixture(autouse=True)
def in_tmp_dir(tmp_path, monkeypatch):
    """The pipeline writes tmp/ files in the working directory: run every test in its own folder."""
    monkeypatch.chdir(tmp_path)
    warnings.simplefilter("ignore", UserWarning)
    yield tmp_path


META = {
    "CommonDatasetName": "test",
    "Version": "0.0",
    "Owners": ["A", "B"],
    "Contributors": "C",
    "Emails": "e@mail",
    "References": "ref",
    "Website": "web",
    "Description": "desc",
    "Waveform": "W",
    "SkyCoordinateSystem": "Equatorial",
    "HubbleFlow": "yes",
}

BHBH_MAP = {
    "PrimaryMassSourceFrame": "m1[Msun]",
    "SecondaryMassSourceFrame": "m2[Msun]",
    "PrimarySpinParameter": "chi1[]",
    "SecondarySpinParameter": "chi2[]",
    "OrbitalFrequencySourceFrame": "f[Hz]",
    "LuminosityDistance": "dl[Mpc]",
}

VGB_MAP = {
    "Amplitude": "Amplitude[]",
    "EclipticLatitude": "EclipticLatitude[rad]",
    "EclipticLongitude": "EclipticLongitude[rad]",
    "GW22FrequencySourceFrame": "Frequency[Hz]",
    "GW22FrequencyDerivativeSourceFrame": "FrequencyDerivative[Hz^2]",
    "InclinationAngle": "Inclination[rad]",
    "LuminosityDistance": "Distance[pc]",
    "PrimaryMassSourceFrame": "Mass1[Msun]",
    "SecondaryMassSourceFrame": "Mass2[Msun]",
    "ID": "Name[]",
}


def bhbh_df(n=600):
    """Small BHBH catalogue; row 1 has m1 < m2."""
    k = n // 3
    return pd.DataFrame({
        "m1": [30.0, 20.0, 10.0] * k,
        "m2": [10.0, 25.0, 5.0] * k,
        "chi1": [0.1, 0.2, 0.3] * k,
        "chi2": [0.7, 0.8, 0.9] * k,
        "f": [1e-3] * (3 * k),
        "dl": [100.0] * (3 * k),
    })


def vgb_df():
    return pd.read_csv(os.path.join(TEMPLATES, "VGB.csv"))


def make(df, sourcetype, output, meta=META, header=None, **kwargs):
    """Run the create pipeline from in-memory inputs; return the path of the written file."""
    if meta is META and sourcetype == "StellarBinaryWDWD":
        meta = {**META, "HubbleFlow": "no"}  # galactic WD-WD
    data_path, meta_path, header_path, _ = cm.write_temp_inputs(df, meta, header)
    cm.process_catalog(
        sourcetype=sourcetype,
        input_data=data_path,
        input_metadata=meta_path,
        input_header=header_path,
        output=output,
        **kwargs,
    )
    name = (meta or {}).get("CommonDatasetName", "")
    return output.replace(".hdf5", f"_{name}.hdf5")


def schema(sourcetype):
    return {**d.COLUMNS[sourcetype]["REQUIRED_COLUMNS"], **d.COLUMNS[sourcetype]["OPTIONAL_COLUMNS"]}
