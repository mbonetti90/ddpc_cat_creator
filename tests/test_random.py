"""
Random sampling of missing optional columns: one generator per column from (seed, chunk, column name),
the metadata that records it (RandomSeed, NumberChunks, ChunkIndex) and the merge of chunks.
"""
import shutil

import h5py
import numpy as np
import pytest

import catalog_maker as cm
import func
from conftest import META, BHBH_MAP, bhbh_df, make

RANDOM = ["InclinationAngle", "PolarisationAngle", "MeanAnomaly", "OrbitalPhase",
          "AzimuthalAnglePrimarySpin", "AzimuthalAngleSecondarySpin", "PolarAnglePrimarySpin",
          "PolarAngleSecondarySpin", "RightAscension", "Declination"]


def binaries(path):
    with h5py.File(path, "r") as f:
        return {k: ds[()] for k, ds in f["Binaries"].items()}


def metadata(path):
    with h5py.File(path, "r") as f:
        return dict(f["Metadata"].attrs)


def test_column_values_do_not_depend_on_other_columns():
    """Giving one column (so it is no longer sampled) leaves the random values of the others unchanged."""
    a = binaries(make(bhbh_df(), "StellarBinaryBHBH", "a.hdf5", header=BHBH_MAP))
    df = bhbh_df().assign(inc=0.5, psi=1.0)
    header = {**BHBH_MAP, "InclinationAngle": "inc[rad]", "PolarisationAngle": "psi[rad]"}
    b = binaries(make(df, "StellarBinaryBHBH", "b.hdf5", header=header))
    for c in RANDOM:
        if c not in ("InclinationAngle", "PolarisationAngle"):
            np.testing.assert_array_equal(a[c], b[c], err_msg=c)
    assert np.all(b["InclinationAngle"] == 0.5)


def test_column_generator_streams():
    gen = lambda rs, c="MeanAnomaly": func.column_generator(rs, c).uniform(size=50)
    np.testing.assert_array_equal(gen(42), gen((42, 0)))           # an integer seed is chunk 0
    np.testing.assert_array_equal(gen(42), gen(np.int64(42)))
    assert not np.allclose(gen(42), gen(43))
    assert not np.allclose(gen((42, 1)), gen(42))                  # chunks differ
    assert not np.allclose(gen((42, 1)), gen((43, 0)))             # no overlap between seeds and chunks
    assert not np.allclose(gen((42, 2)), gen(44))
    assert not np.allclose(gen(42), gen(42, "OrbitalPhase"))       # columns are independent
    np.testing.assert_array_equal(gen(42)[:10], func.column_generator(42, "MeanAnomaly").uniform(size=10))


@pytest.mark.parametrize("bad", [-1, 1.5, True, "42", (42,), (42, -1), (42, 1, 2), (42, 1.0), (-1, 1)])
def test_invalid_randomstate(bad):
    with pytest.raises(ValueError, match="randomstate"):
        make(bhbh_df(3), "StellarBinaryBHBH", "bad.hdf5", header=BHBH_MAP, randomstate=bad)


def test_random_metadata_of_one_pass_and_chunk():
    m = metadata(make(bhbh_df(3), "StellarBinaryBHBH", "one.hdf5", header=BHBH_MAP, randomstate=5))
    assert m["RandomSeed"] == 5 and m["NumberChunks"] == 1 and m["RowsPerChunk"] == 3 and "ChunkIndex" not in m
    for k in (0, 3):
        m = metadata(make(bhbh_df(3), "StellarBinaryBHBH", f"chunk{k}.hdf5", header=BHBH_MAP, randomstate=(5, k)))
        assert m["RandomSeed"] == 5 and m["ChunkIndex"] == k and "NumberChunks" not in m and "RowsPerChunk" not in m


def test_random_metadata_given_by_the_user():
    make(bhbh_df(3), "StellarBinaryBHBH", "same.hdf5", meta={**META, "RandomSeed": 5}, header=BHBH_MAP, randomstate=5)
    with pytest.raises(ValueError, match="RandomSeed.*filled in by the code"):
        make(bhbh_df(3), "StellarBinaryBHBH", "x.hdf5", meta={**META, "RandomSeed": 6}, header=BHBH_MAP, randomstate=5)
    with pytest.raises(ValueError, match="NumberChunks"):
        make(bhbh_df(3), "StellarBinaryBHBH", "y.hdf5", meta={**META, "NumberChunks": 2}, header=BHBH_MAP)


def chunks(seed_and_index, n=30, sizes=None):
    """Chunks of one catalogue: rows split in pieces of 10 (or of the given sizes), made with the given randomstates."""
    df = bhbh_df(n)
    sizes = sizes or [10] * len(seed_and_index)
    edges = np.concatenate([[0], np.cumsum(sizes)])
    files = []
    for j, rs in enumerate(seed_and_index):
        part = df.iloc[edges[j]: edges[j + 1]].reset_index(drop=True)
        files.append(make(part, "StellarBinaryBHBH", f"part{j}.hdf5", header=BHBH_MAP, randomstate=rs))
    return files


def test_merged_chunks_reproduce_chunk_by_chunk():
    files = chunks([(9, 0), (9, 1), (9, 2)], sizes=[10, 10, 7])
    cm.merge_hdf5(files, "merged.hdf5")
    m, b = metadata("merged.hdf5"), binaries("merged.hdf5")
    assert m["NumberChunks"] == 3 and m["RowsPerChunk"] == 10 and m["RandomSeed"] == 9 and m["NumberBinaries"] == 27
    assert "ChunkIndex" not in m
    # chunk 0 equals a one-pass run with the integer seed on the same rows
    one = binaries(make(bhbh_df(30).iloc[:10].reset_index(drop=True), "StellarBinaryBHBH", "one.hdf5",
                        header=BHBH_MAP, randomstate=9))
    for c in RANDOM:
        np.testing.assert_array_equal(b[c][:10], one[c], err_msg=c)
    # chunks do not repeat each other
    assert not np.allclose(b["MeanAnomaly"][:10], b["MeanAnomaly"][10:20])


@pytest.mark.parametrize("states, match", [
    ([(9, 1), (9, 2)], "ChunkIndex 0..1"),                   # numbered from 0
    ([(9, 0), (9, 2)], "ChunkIndex 0..1"),
    ([(9, 1), (9, 0)], "ChunkIndex 0..1"),
    ([(9, 0), (8, 1)], "same RandomSeed"),
    ([9, (9, 1)], "no ChunkIndex"),
    ([9, 10], "no ChunkIndex"),
])
def test_merge_rejects_wrong_chunks(states, match):
    files = chunks(states, n=21)
    with pytest.raises(ValueError, match=match):
        cm.merge_hdf5(files, "merged.hdf5", delete_inputs=False)


@pytest.mark.parametrize("sizes", [[7, 10], [10, 7, 10], [10, 10, 11]])
def test_merge_rejects_irregular_chunk_sizes(sizes):
    files = chunks([(9, k) for k in range(len(sizes))], n=33, sizes=sizes)
    with pytest.raises(ValueError, match="same number of rows except the last"):
        cm.merge_hdf5(files, "merged.hdf5", delete_inputs=False)


def test_merge_of_files_without_random_metadata_warns():
    files = chunks([(9, 0), (9, 1)])
    for f in files:
        with h5py.File(f, "a") as h:
            for k in ("RandomSeed", "ChunkIndex"):
                del h["Metadata"].attrs[k]
    with pytest.warns(UserWarning, match="older version"):
        cm.merge_hdf5(files, "merged.hdf5")
    assert "NumberChunks" not in metadata("merged.hdf5")


def test_update_cannot_change_random_metadata():
    path = make(bhbh_df(3), "StellarBinaryBHBH", "u.hdf5", header=BHBH_MAP, randomstate=5)
    func.read_or_update_hdf5(path, "StellarBinaryBHBH", new_metadata={"RandomSeed": 5})  # same value: fine
    for k, v in (("RandomSeed", 6), ("NumberChunks", 2), ("RowsPerChunk", 2), ("ChunkIndex", 1)):
        with pytest.raises(ValueError, match="cannot be set"):
            func.read_or_update_hdf5(path, "StellarBinaryBHBH", new_metadata={k: v})


def test_cli_chunk(tmp_path):
    import subprocess
    import sys
    from conftest import REPO
    data, meta, header, _ = cm.write_temp_inputs(bhbh_df(3), META, BHBH_MAP)
    shutil.copy(data, "d.csv"), shutil.copy(meta, "m.txt"), shutil.copy(header, "h.txt")
    cmd = [sys.executable, f"{REPO}/catalog_maker.py", "--sourcetype", "StellarBinaryBHBH", "--input_data", "d.csv",
           "--input_metadata", "m.txt", "--input_header", "h.txt", "--output", "cli.hdf5", "--randomstate", "4",
           "--chunk", "0"]
    subprocess.run(cmd, check=True, capture_output=True)
    m = metadata("cli_test.hdf5")
    assert m["RandomSeed"] == 4 and m["ChunkIndex"] == 0


def test_aligned_and_antialigned_spins_have_zero_xy_components():
    """Only Sz given: X and Y are exactly 0 (sin(pi) is not 0 in floating point) and the azimuthal angle is 0."""
    df = bhbh_df(6)[["m1", "m2", "f", "dl"]].assign(sz1=[0.5, -0.5] * 3, sz2=[-0.2, 0.3] * 3)
    header = {k: v for k, v in BHBH_MAP.items() if "SpinParameter" not in k}
    header.update({"PrimarySpinCompZ": "sz1[]", "SecondarySpinCompZ": "sz2[]"})
    for seed in (1, 2):
        b = binaries(make(df, "StellarBinaryBHBH", f"al{seed}.hdf5", header=header, randomstate=seed))
        for c in ("PrimarySpinCompX", "PrimarySpinCompY", "SecondarySpinCompX", "SecondarySpinCompY"):
            assert np.all(b[c] == 0), c
        for body in ("Primary", "Secondary"):  # rows with m1 < m2 are swapped: compare with the output Sz
            np.testing.assert_array_equal(b[f"PolarAngle{body}Spin"], np.where(b[f"{body}SpinCompZ"] < 0, np.pi, 0.0))
            assert np.all(b[f"AzimuthalAngle{body}Spin"] == 0)
        assert (b["PolarAnglePrimarySpin"] == np.pi).any()


def spins_header(**cols):
    header = {k: v for k, v in BHBH_MAP.items() if "SpinParameter" not in k}
    header.update(cols)
    return header


def test_aligned_spins_given_as_components_have_zero_azimuth():
    df = bhbh_df(6)[["m1", "m2", "f", "dl"]].assign(x=0.0, y=0.0, z=[0.5, -0.5] * 3, z2=0.1)
    header = spins_header(PrimarySpinCompX="x[]", PrimarySpinCompY="y[]", PrimarySpinCompZ="z[]",
                          SecondarySpinCompX="x[]", SecondarySpinCompY="y[]", SecondarySpinCompZ="z2[]")
    b = binaries(make(df, "StellarBinaryBHBH", "comp.hdf5", header=header))
    assert np.all(b["AzimuthalAnglePrimarySpin"] == 0) and np.all(b["AzimuthalAngleSecondarySpin"] == 0)


def test_azimuth_zero_for_aligned_rows_sampled_for_tilted_ones():
    """Magnitude and polar angle given, azimuth missing: 0 where the polar angle is 0 or pi, sampled elsewhere."""
    th = [0.0, np.pi, 1.0, 0.0, np.pi, 2.0]
    df = bhbh_df(6).assign(th1=th, th2=0.0)
    header = {**BHBH_MAP, "PolarAnglePrimarySpin": "th1[rad]", "PolarAngleSecondarySpin": "th2[rad]"}
    df.loc[1, ["m1", "m2"]] = [25.0, 20.0]  # no primary/secondary swap
    runs = [binaries(make(df, "StellarBinaryBHBH", f"tilt{seed}.hdf5", header=header, randomstate=seed)) for seed in (1, 2)]
    tilted = np.array([0, 0, 1, 0, 0, 1], dtype=bool)
    for b in runs:
        assert np.all(b["AzimuthalAnglePrimarySpin"][~tilted] == 0)
        assert np.all(b["AzimuthalAnglePrimarySpin"][tilted] > 0)
        assert np.all(b["AzimuthalAngleSecondarySpin"] == 0)
    assert not np.allclose(runs[0]["AzimuthalAnglePrimarySpin"][tilted], runs[1]["AzimuthalAnglePrimarySpin"][tilted])
