"""Regression tests for the catalogue creator.

Run from the repository root with:  python -m pytest tests
"""
import os
import shutil

import h5py
import numpy as np
import pandas as pd
import pytest
from astropy import units as u

import catalog_maker as cm
import func
from conftest import BHBH_MAP, META, TEMPLATES, VGB_MAP, bhbh_df, make, schema, vgb_df


def binaries(path):
    with h5py.File(path, "r") as f:
        return {k: (ds.asstr()[()] if ds.dtype.kind in "OS" else ds[()]) for k, ds in f["Binaries"].items()}


def units(path):
    with h5py.File(path, "r") as f:
        return {k: ds.attrs.get("unit") for k, ds in f["Binaries"].items()}


def metadata(path):
    with h5py.File(path, "r") as f:
        return dict(f["Metadata"].attrs)


# --------------------------------------------------------------------------------------------
# Input formats described in the README
# --------------------------------------------------------------------------------------------
def test_readme_input_cases_give_same_catalogue():
    """Case 1: canonical headers; case 2: other names + header file; case 3: no header + header file."""
    meta = os.path.join(TEMPLATES, "random_metadata1.txt")
    out = {}
    for case, (data, header) in {
        1: ("random_data1.txt", None),
        2: ("random_data2.txt", "random_header2.txt"),
        3: ("random_data3.txt", "random_header3.txt"),
    }.items():
        cm.process_catalog(
            sourcetype="MBHB",
            input_data=os.path.join(TEMPLATES, data),
            input_metadata=meta,
            input_header=os.path.join(TEMPLATES, header) if header else None,
            output=f"case{case}.hdf5",
        )
        out[case] = binaries(f"case{case}_template.hdf5")
    for case in (2, 3):
        for col in ("PrimaryMassSourceFrame", "SecondaryMassSourceFrame", "LuminosityDistance", "TotalMassSSBFrame"):
            n = len(out[1][col])
            np.testing.assert_allclose(out[case][col][:n], out[1][col], rtol=1e-14, err_msg=f"case {case}, {col}")


def test_header_file_drops_unmapped_columns_with_warning():
    df = bhbh_df(3).assign(extra=1.0)
    data_path, meta_path, header_path, _ = cm.write_temp_inputs(df, META, BHBH_MAP)
    with pytest.warns(UserWarning, match="extra"):
        cm.process_catalog(sourcetype="StellarBinaryBHBH", input_data=data_path, input_metadata=meta_path,
                           input_header=header_path, output="out.hdf5")


# --------------------------------------------------------------------------------------------
# Read / update modes
# --------------------------------------------------------------------------------------------
def test_read_mode_uses_exact_path():
    path = make(bhbh_df(), "StellarBinaryBHBH", "out.hdf5", header=BHBH_MAP)
    data, meta, astro = cm.process_catalog(sourcetype="StellarBinaryBHBH", read=path)
    assert len(data) == 600 and meta["NumberBinaries"] == 600 and astro is None
    data2, _, _ = func.read_or_update_hdf5(path, "StellarBinaryBHBH")
    assert data2.colnames == data.colnames


def test_read_missing_file_has_clear_error():
    with pytest.raises(FileNotFoundError, match="nope.hdf5"):
        cm.process_catalog(sourcetype="MBHB", read="nope.hdf5")


def test_no_valid_mode_raises():
    with pytest.raises(ValueError):
        cm.process_catalog(sourcetype="MBHB", input_data="x.csv")


def _update(path, df, header, meta, **kwargs):
    data_path, meta_path, header_path, _ = cm.write_temp_inputs(df, meta, header)
    return cm.process_catalog(sourcetype="StellarBinaryBHBH", input_data=data_path, input_metadata=meta_path,
                              input_header=header_path, output=path, **kwargs)


def test_update_append_column_twice():
    path = make(bhbh_df(), "StellarBinaryBHBH", "out.hdf5", header=BHBH_MAP)
    snr = pd.DataFrame({"snr": np.full(600, 10.0)})
    _update(path, snr, {"EstimatedSNR": "snr[]"}, {"Waveform": "W"}, update=True)  # same value: fine
    assert np.all(binaries(path)["EstimatedSNR"] == 10.0)
    first_update = metadata(path)["DateUpdate"]
    ecc = pd.DataFrame({"e": np.full(600, 0.1)})
    _update(path, ecc, {"TimeCoalescenceSSBFrame": "e[s]"}, {"Waveform": "W"}, update=True)
    assert "TimeCoalescenceSSBFrame" in binaries(path)
    assert metadata(path)["DateUpdate"] >= first_update


def test_update_conflicts_need_replace():
    path = make(bhbh_df(), "StellarBinaryBHBH", "out.hdf5", header=BHBH_MAP)
    snr = pd.DataFrame({"snr": np.full(600, 10.0)})
    with pytest.raises(ValueError, match="Waveform"):
        _update(path, snr, {"EstimatedSNR": "snr[]"}, {"Waveform": "other"}, update=True)
    _update(path, snr, {"EstimatedSNR": "snr[]"}, {"Waveform": "W"}, update=True)
    with pytest.raises(ValueError, match="EstimatedSNR"):
        _update(path, snr * 2, {"EstimatedSNR": "snr[]"}, {"Waveform": "W"}, update=True)
    _update(path, snr * 2, {"EstimatedSNR": "snr[]"}, {"Waveform": "other"}, update_replace=True)
    assert np.all(binaries(path)["EstimatedSNR"] == 20.0)
    assert metadata(path)["Waveform"] == "other"


def test_update_wrong_length_fails_and_leaves_file_untouched():
    path = make(bhbh_df(), "StellarBinaryBHBH", "out.hdf5", header=BHBH_MAP)
    before = binaries(path)
    with pytest.raises(ValueError, match="[Ll]ength"):
        _update(path, pd.DataFrame({"snr": np.ones(3)}), {"EstimatedSNR": "snr[]"}, {"Waveform": "W"}, update=True)
    assert binaries(path).keys() == before.keys()


# --------------------------------------------------------------------------------------------
# Output content: schema, units, physics
# --------------------------------------------------------------------------------------------
CASES = {
    "mbhb": lambda: make(pd.read_csv(os.path.join(TEMPLATES, "random_data1.txt"), sep="\t"), "MBHB", "mbhb.hdf5"),
    "bhbh": lambda: make(bhbh_df(), "StellarBinaryBHBH", "bhbh.hdf5", header=BHBH_MAP),
    "vgb": lambda: make(vgb_df(), "StellarBinaryWDWD", "vgb.hdf5", header=VGB_MAP),
    "wdwd_minimal": lambda: make(
        vgb_df()[["Frequency", "FrequencyDerivative"]], "StellarBinaryWDWD", "wdwd.hdf5",
        header={"GW22FrequencySourceFrame": "Frequency[Hz]", "GW22FrequencyDerivativeSourceFrame": "FrequencyDerivative[Hz^2]"}),
}
SOURCE = {"mbhb": "MBHB", "bhbh": "StellarBinaryBHBH", "vgb": "StellarBinaryWDWD", "wdwd_minimal": "StellarBinaryWDWD"}


@pytest.mark.parametrize("case", CASES)
def test_output_columns_and_units_follow_define(case):
    path = CASES[case]()
    spec = schema(SOURCE[case])
    for col, unit in units(path).items():
        assert col in spec, f"{col} written but not in define.py"
        if binaries(path)[col].dtype.kind in "OSU":
            continue
        assert unit is not None, f"{col} has no unit attribute"
        assert u.Unit(unit) == u.Unit(spec[col]["unit"]), f"{col}: {unit!r} vs {spec[col]['unit']!r}"
        assert unit == str(u.Unit(spec[col]["unit"])), f"{col}: unit string {unit!r}"


def test_sampled_angles_in_physical_range():
    for system, lat in (("Equatorial", "Declination"), ("Ecliptic", "EclipticLatitude")):
        path = make(bhbh_df(), "StellarBinaryBHBH", f"{system}.hdf5", meta={**META, "SkyCoordinateSystem": system},
                    header=BHBH_MAP)
        b = binaries(path)
        assert np.all(np.abs(b[lat]) <= np.pi / 2), lat
        assert b[lat].min() < -0.5 and b[lat].max() > 0.5, f"{lat} should cover both hemispheres"
        assert np.all((b["InclinationAngle"] >= 0) & (b["InclinationAngle"] <= np.pi))


def test_define_sampling_ranges():
    import define as d
    for st, groups in d.COLUMNS.items():
        for col, spec in groups["OPTIONAL_COLUMNS"].items():
            if "sampling" not in spec:
                continue
            if col.startswith("PolarAngle") or col == "InclinationAngle":
                assert spec["sampling"] == "cos_uniform", f"{st}/{col}"
            if col in ("Declination", "EclipticLatitude"):
                assert spec["sampling"] == "sin_uniform", f"{st}/{col}"


def test_mass_swap_also_swaps_spins():
    path = make(bhbh_df(), "StellarBinaryBHBH", "bhbh.hdf5", header=BHBH_MAP)
    b = binaries(path)
    # row 1: m1=20, chi1=0.2, m2=25, chi2=0.8 -> primary is the 25 Msun BH with chi=0.8
    assert b["PrimaryMassSourceFrame"][1] == 25 and b["SecondaryMassSourceFrame"][1] == 20
    assert b["PrimarySpinParameter"][1] == pytest.approx(0.8)
    assert b["SecondarySpinParameter"][1] == pytest.approx(0.2)


def test_wdwd_redshift_dimensionless_zero():
    b = binaries(CASES["vgb"]())
    assert np.all(b["Redshift"] == 0)
    np.testing.assert_array_equal(b["GW22FrequencySSBFrame"], b["GW22FrequencySourceFrame"])


def test_integer_id_stays_integer_and_string_id_stays_string():
    path = make(bhbh_df().assign(ID=np.arange(600) + 2**53 + 1), "StellarBinaryBHBH", "bhbh.hdf5",
                header={**BHBH_MAP, "ID": "ID[]"})
    ids = binaries(path)["ID"]
    assert ids.dtype.kind == "i" and ids[0] == 2**53 + 1
    assert binaries(CASES["vgb"]())["ID"][0] == "HMCnc"


def test_sky_coordinate_system_is_validated():
    path = make(bhbh_df(), "StellarBinaryBHBH", "lower.hdf5", meta={**META, "SkyCoordinateSystem": "equatorial"},
                header=BHBH_MAP)
    assert "RightAscension" in binaries(path) and "EclipticLongitude" not in binaries(path)
    assert metadata(path)["SkyCoordinateSystem"] == "Equatorial"
    with pytest.raises(ValueError, match="SkyCoordinateSystem"):
        make(bhbh_df(), "StellarBinaryBHBH", "bad.hdf5", meta={**META, "SkyCoordinateSystem": "Galactic"}, header=BHBH_MAP)


def test_number_binaries_and_source_type_consistent():
    path = make(bhbh_df(), "StellarBinaryBHBH", "n.hdf5", meta={**META, "NumberBinaries": 5}, header=BHBH_MAP)
    assert metadata(path)["NumberBinaries"] == 600
    with pytest.raises(ValueError, match="SourceType"):
        make(bhbh_df(), "StellarBinaryBHBH", "s.hdf5", meta={**META, "SourceType": "MBHB"}, header=BHBH_MAP)


def test_same_seed_same_catalogue_independent_of_global_rng():
    a = binaries(make(bhbh_df(), "StellarBinaryBHBH", "a.hdf5", header=BHBH_MAP, randomstate=3))
    np.random.seed(123)
    b = binaries(make(bhbh_df(), "StellarBinaryBHBH", "b.hdf5", header=BHBH_MAP, randomstate=3))
    c = binaries(make(bhbh_df(), "StellarBinaryBHBH", "c.hdf5", header=BHBH_MAP, randomstate=4))
    np.testing.assert_array_equal(a["Declination"], b["Declination"])
    assert not np.array_equal(a["Declination"], c["Declination"])


# --------------------------------------------------------------------------------------------
# Metadata
# --------------------------------------------------------------------------------------------
def test_description_round_trip():
    desc = 'Title\n\n# Heading\n  indented line\nline ending with "quote"\n* item; with semicolon\nlast'
    meta = {**META, "Description": desc, "Owners": np.array(["A", "B"]), "Version": np.float64(1.0)}
    path = make(bhbh_df(3), "StellarBinaryBHBH", "d.hdf5", meta=meta, header=BHBH_MAP)
    m = metadata(path)
    got = m["Description"]
    got = got if isinstance(got, str) else got[0]
    assert got == desc
    assert list(m["Owners"]) == ["A", "B"]
    assert m["Version"] == "1.0"


def test_description_indentation_of_notebook_string_removed():
    # a triple-quoted string in an indented dict (as in pipeline.ipynb) carries the code indentation
    desc = """First line.
    Second line.
      indented item
    Last line."""
    meta = {**META, "Description": desc}
    path = make(bhbh_df(3), "StellarBinaryBHBH", "d.hdf5", meta=meta, header=BHBH_MAP)
    got = metadata(path)["Description"]
    got = got if isinstance(got, str) else got[0]
    assert got == "First line.\nSecond line.\n  indented item\nLast line."


def test_template_metadata_files_are_valid():
    meta = func.parse_metadata_file(os.path.join(TEMPLATES, "random_metadata1.txt"))
    assert "CommonDatasetName" in meta


# --------------------------------------------------------------------------------------------
# Helpers: temp files, merge, plot
# --------------------------------------------------------------------------------------------
def test_temp_files_do_not_collide():
    np.random.seed(0)
    p1 = cm.write_temp_inputs(bhbh_df(3), META)
    np.random.seed(0)
    p2 = cm.write_temp_inputs(bhbh_df(3), META)
    assert p1[0] != p2[0] and p1[1] != p2[1]


def two_chunks(seed=7):
    """Two chunks of one catalogue (randomstate=(seed, 0) and (seed, 1)), copied to a.hdf5 and b.hdf5."""
    for name, k in (("a", 0), ("b", 1)):
        path = make(bhbh_df(), "StellarBinaryBHBH", f"chunk{k}.hdf5", header=BHBH_MAP, randomstate=(seed, k))
        shutil.copy(path, f"{name}.hdf5")  # no readme next to these copies


def test_merge(tmp_path):
    two_chunks()
    cm.merge_hdf5(["a.hdf5", "b.hdf5"], "merged.hdf5", delete_inputs=False)
    assert os.path.exists("a.hdf5")
    m = metadata("merged.hdf5")
    assert m["NumberBinaries"] == 1200 and m["NumberChunks"] == 2 and m["RowsPerChunk"] == 600
    assert m["RandomSeed"] == 7 and "ChunkIndex" not in m
    assert len(binaries("merged.hdf5")["Declination"]) == 1200
    with h5py.File("b.hdf5", "a") as f:
        del f["Binaries/Declination"]
    with pytest.raises(ValueError, match="Declination"):
        cm.merge_hdf5(["a.hdf5", "b.hdf5"], "merged2.hdf5")
    assert not os.path.exists("merged2.hdf5") and os.path.exists("a.hdf5")


def test_plot_with_string_columns_and_dotted_path():
    os.makedirs("v1.0")
    path = make(vgb_df(), "StellarBinaryWDWD", "v1.0/vgb.hdf5", header=VGB_MAP)
    func.plot_hdf5_content(path)
    assert os.path.exists("v1.0/vgb_test.pdf")


def test_given_coalescence_time_is_kept():
    df = bhbh_df(3).assign(tc=[1e7, 2e7, 3e7])
    path = make(df, "StellarBinaryBHBH", "tc.hdf5", header={**BHBH_MAP, "TimeCoalescencePetersSSBFrame": "tc[s]"})
    b = binaries(path)
    np.testing.assert_array_equal(b["TimeCoalescencePetersSSBFrame"], [1e7, 2e7, 3e7])
    np.testing.assert_allclose(b["TimeCoalescencePetersSourceFrame"] * (1 + b["Redshift"]), [1e7, 2e7, 3e7])


def test_readme_column_specification_matches_define():
    import update_readme_schema
    with open(update_readme_schema.README, encoding="utf-8") as f:
        assert f.read() == update_readme_schema.updated_readme(), "run: python update_readme_schema.py"


# --------------------------------------------------------------------------------------------
# Overwrite protection, ';' in metadata, coalescence time
# --------------------------------------------------------------------------------------------
def test_create_does_not_overwrite_existing_catalogue():
    path = make(bhbh_df(), "StellarBinaryBHBH", "out.hdf5", header=BHBH_MAP, randomstate=1)
    before = binaries(path)["Declination"]
    with pytest.raises(FileExistsError, match="overwrite=True"):
        make(bhbh_df(), "StellarBinaryBHBH", "out.hdf5", header=BHBH_MAP, randomstate=2)
    assert np.array_equal(binaries(path)["Declination"], before)
    assert not os.listdir("tmp")  # temp inputs cleaned up also when refusing
    make(bhbh_df(), "StellarBinaryBHBH", "out.hdf5", header=BHBH_MAP, randomstate=2, overwrite=True)
    assert not np.array_equal(binaries(path)["Declination"], before)
    with pytest.raises(ValueError, match="only to create"):
        cm.process_catalog(sourcetype="StellarBinaryBHBH", read=path, overwrite=True)


def test_merge_does_not_overwrite_existing_output():
    two_chunks()
    open("merged.hdf5", "w").close()
    with pytest.raises(FileExistsError):
        cm.merge_hdf5(["a.hdf5", "b.hdf5"], "merged.hdf5", delete_inputs=False)
    cm.merge_hdf5(["a.hdf5", "b.hdf5"], "merged.hdf5", overwrite=True)
    assert metadata("merged.hdf5")["NumberBinaries"] == 1200


def test_semicolons_inside_metadata_values():
    meta = {**META, "References": ["Smith et al.; 2020", "arXiv:1234"], "Website": "a;b", "Owners": "X; Y"}
    m = metadata(make(bhbh_df(3), "StellarBinaryBHBH", "m.hdf5", meta=meta, header=BHBH_MAP))
    assert list(m["References"]) == ["Smith et al.; 2020", "arXiv:1234"]
    assert m["Website"] == "a;b"
    assert m["Owners"] == "X; Y"  # a string stays a string


def test_metadata_file_escaped_semicolon(tmp_path):
    p = tmp_path / "meta.txt"
    p.write_text("Owners: A; B\nReferences: Smith et al.\\; 2020; Doe 2021\nWebsite: x\\;y\n")
    m = func.parse_metadata_file(str(p))
    assert m == {"Owners": ["A", "B"], "References": ["Smith et al.; 2020", "Doe 2021"], "Website": "x;y"}


def test_coalescence_time_without_masses_from_amplitude():
    """VGB without masses: Peters time from the chirp mass given by the amplitude; no masses invented."""
    header = {k: v for k, v in VGB_MAP.items() if "Mass" not in k}
    path = make(vgb_df(), "StellarBinaryWDWD", "nomass.hdf5", header=header)
    with_masses = binaries(make(vgb_df(), "StellarBinaryWDWD", "mass.hdf5", header=VGB_MAP))
    b = binaries(path)
    assert "PrimaryMassSourceFrame" not in b and "SecondaryMassSourceFrame" not in b
    t, t_ref = b["TimeCoalescencePetersSourceFrame"], with_masses["TimeCoalescencePetersSourceFrame"]
    assert np.all(np.isfinite(t)) and np.all(t > 0)
    # VGB amplitudes are measured, not computed from the masses: same order of magnitude only
    assert np.all(np.abs(np.log10(t / t_ref)) < 2)


def test_merger_time_consistent_with_frequency_derivative():
    from astropy.table import QTable
    t = QTable()
    t["PrimaryMassSourceFrame"] = [0.6, 0.8] * u.Msun
    t["SecondaryMassSourceFrame"] = [0.3, 0.7] * u.Msun
    t["GW22FrequencySourceFrame"] = [2e-3, 5e-3] * u.Hz
    t["LuminosityDistance"] = [1, 3] * u.kpc
    fdot = func.GW_frequency_derivative(t)
    expected = 3 * t["GW22FrequencySourceFrame"] / (8 * fdot)  # circular orbits
    assert np.allclose(func.merger_time(t), expected, rtol=1e-12)
    t["Amplitude"] = func.evaluate_GW_amplitude(t)
    del t["PrimaryMassSourceFrame"], t["SecondaryMassSourceFrame"]
    assert np.allclose(func.merger_time(t), expected, rtol=1e-12)
    assert t.colnames == ["GW22FrequencySourceFrame", "LuminosityDistance", "Amplitude"]
