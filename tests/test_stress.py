"""
Stress tests of validate_and_complete_data and of the create/read/update/merge pipeline.

1. Random input combinations: for every source type, partial and transformed versions of a consistent truth
   catalogue (tests/truth.py) are given to the validation, which must reproduce the truth for every
   quantity that is determined by the input, and give a self-consistent catalogue in every case.
2. Error cases: out-of-range values, wrong units, inconsistent redundant inputs etc. must raise a clear error.
3. Known values: sky frames, redshift <-> distance.
4. End-to-end I/O: input file formats and units, create -> read, update, merge.

Set RUN_SLOW=1 to also run the large-catalogue tests.
"""
import os
import warnings
import zlib

import h5py
import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.cosmology import Planck15

import catalog_maker as cm
import define as d
import func
from truth import (has_components, is_local, make_truth, peters_circular, peters_eccentric_approx, schema, spin_bodies,
                   to_qtable)

func.set_verbose(False)

TYPES = list(d.SOURCE_TYPE)
PAIRED = ["MBHB", "StellarBinaryBHBH", "StellarBinaryNSNS", "StellarBinaryNSWD", "StellarBinaryWDWD"]
ECL = ("EclipticLongitude", "EclipticLatitude")
EQ = ("RightAscension", "Declination")
GAL = ("GalactocentricX", "GalactocentricY", "GalactocentricZ")
AZIMUTHAL = {"RightAscension", "EclipticLongitude", "AzimuthalAnglePrimarySpin", "AzimuthalAngleSecondarySpin",
             "MeanAnomaly", "OrbitalPhase", "PhaseReferenceSourceFrame", "RadialPhase", "AzimuthalPhase", "PolarPhase"}
ALT_UNITS = {
    "solMass": [u.kg, u.Unit("1e6 solMass")],
    "Hz": [u.mHz, u.uHz],
    "Hz2": [u.mHz ** 2, u.Hz / u.yr],
    "Mpc": [u.kpc, u.Gpc, u.pc],
    "kpc": [u.pc, u.Mpc],
    "rad": [u.deg],
    "s": [u.yr, u.day],
}


def run(source_type, columns, system="Equatorial", seed=0, hubble=None):
    """Validate; HubbleFlow follows the reference population (local: no) unless given."""
    if hubble is None:
        hubble = "no" if is_local(source_type) else "yes"
    meta = {"CommonDatasetName": "t", "SkyCoordinateSystem": system, "HubbleFlow": hubble}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out, _ = func.validate_and_complete_data(to_qtable(dict(columns)), meta, source_type,
                                                 randomstate=seed)
    return out


# ---------------------------------------------------------------------------------------------------------
# invariants every output must satisfy
# ---------------------------------------------------------------------------------------------------------
def check_invariants(out, source_type, system):
    spec = schema(source_type)
    cols = set(out.colnames)
    assert cols <= set(spec), f"columns not in define.py: {cols - set(spec)}"
    missing = [c for c in d.COLUMNS[source_type]["REQUIRED_COLUMNS"] if c not in cols]
    assert not missing, f"required columns missing: {missing}"
    V = {}
    for c in out.colnames:
        if c in d.TEXT_COLUMNS:
            continue
        assert str(out[c].unit or "") == str(u.Unit(spec[c]["unit"])), f"{c}: unit {out[c].unit}"
        x = np.asarray(out[c].value, dtype=float)
        V[c] = x
        if c.startswith("TimeCoalescencePeters"):
            x = x[np.isfinite(x)]
        assert np.all(np.isfinite(x)), c
        lo, hi, lo_open, hi_open = d.BOUNDS[c]
        assert np.all(x > lo if lo_open else x >= lo), f"{c} below {lo}"
        assert np.all(x < hi if hi_open else x <= hi), f"{c} above {hi}"

    def close(a, b, what, rtol=1e-9, atol=0.0):
        np.testing.assert_allclose(V[a] if isinstance(a, str) else a, V[b] if isinstance(b, str) else b,
                                   rtol=rtol, atol=atol, err_msg=what)

    zp1 = 1 + V["Redshift"]
    circ = V["Eccentricity"] == 0 if "Eccentricity" in V else np.ones(len(out), bool)
    # frames
    for src, ssb, p in [("OrbitalFrequencySourceFrame", "OrbitalFrequencySSBFrame", 1),
                        ("GW22FrequencySourceFrame", "GW22FrequencySSBFrame", 1),
                        ("OrbitalFrequencyDerivativeSourceFrame", "OrbitalFrequencyDerivativeSSBFrame", 2),
                        ("PrimaryMassSourceFrame", "PrimaryMassSSBFrame", -1),
                        ("SecondaryMassSourceFrame", "SecondaryMassSSBFrame", -1),
                        ("TimeCoalescenceSourceFrame", "TimeCoalescenceSSBFrame", -1),
                        ("TimeCoalescencePetersSourceFrame", "TimeCoalescencePetersSSBFrame", -1)]:
        if src in V and ssb in V:
            close(V[src], V[ssb] * zp1 ** p, f"{src} vs {ssb}", rtol=1e-6)
    # circular orbits
    if "GW22FrequencySourceFrame" in V and "OrbitalFrequencySourceFrame" in V:
        close(V["GW22FrequencySourceFrame"][circ], 2 * V["OrbitalFrequencySourceFrame"][circ], "f22 = 2 forb",
              rtol=1e-6)
    if "GW22FrequencyDerivativeSourceFrame" in V and "OrbitalFrequencyDerivativeSourceFrame" in V:
        close(V["GW22FrequencyDerivativeSourceFrame"][circ], 2 * V["OrbitalFrequencyDerivativeSourceFrame"][circ],
              "fdot22 = 2 fdot_orb", rtol=1e-6)
    if "MeanAnomaly" in V and "OrbitalPhase" in V:
        assert np.all(func._angle_difference(V["MeanAnomaly"], V["OrbitalPhase"])[circ] < 1e-9), "OP != MA (circular)"
    # masses
    if "PrimaryMassSourceFrame" in V and "SecondaryMassSourceFrame" in V:
        m1, m2 = V["PrimaryMassSourceFrame"], V["SecondaryMassSourceFrame"]
        assert np.all(m1 >= m2), "primary lighter than secondary"
        close(V["MassRatio"], m2 / m1, "MassRatio", rtol=1e-6)
        if "ChirpMassSSBFrame" in V:
            close(V["ChirpMassSSBFrame"], (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2 * zp1, "chirp mass", rtol=1e-6)
        if "TotalMassSSBFrame" in V:
            close(V["TotalMassSSBFrame"], (m1 + m2) * zp1, "total mass", rtol=1e-6)
    if "MassRatio" in V:
        assert np.all(V["MassRatio"] <= 1)
        close(V["MassRatioBig"], 1 / V["MassRatio"], "MassRatioBig", rtol=1e-9)
    # spins: every representation present and consistent
    for body in spin_bodies(source_type):
        chi, th, ph = V[f"{body}SpinParameter"], V[f"PolarAngle{body}Spin"], V[f"AzimuthalAngle{body}Spin"]
        if has_components(source_type, body):
            sx, sy, sz = (V[f"{body}SpinComp{a}"] for a in "XYZ")
            close(sx, chi * np.sin(th) * np.cos(ph), f"{body} Sx", atol=1e-9)
            close(sy, chi * np.sin(th) * np.sin(ph), f"{body} Sy", atol=1e-9)
            close(sz, chi * np.cos(th), f"{body} Sz", atol=1e-9)
    # sky: only the selected system
    keep, drop = (EQ, ECL) if system == "Equatorial" else (ECL, EQ)
    assert all(c in cols for c in keep), f"{keep} missing"
    assert not any(c in cols for c in drop + GAL), f"{drop + GAL} in output"
    # cosmology
    if is_local(source_type):  # HubbleFlow = no
        assert np.all(V["Redshift"] == 0)
    elif "LuminosityDistance" in V:
        assert np.all(V["Redshift"] > 0)
        close(V["LuminosityDistance"], Planck15.luminosity_distance(V["Redshift"]).to_value(u.Mpc), "z-dL",
              rtol=d.COSMOLOGY_RTOL)
    # Peters
    if "OrbitalFrequencySourceFrame" in V and "PrimaryMassSourceFrame" in V:
        m1, m2 = V["PrimaryMassSourceFrame"], V["SecondaryMassSourceFrame"]
        e = V.get("Eccentricity", np.zeros(len(out)))
        ref = peters_eccentric_approx(m1, m2, V["OrbitalFrequencySourceFrame"], e)
        tp = V["TimeCoalescencePetersSourceFrame"]
        ok = np.isfinite(tp)
        np.testing.assert_allclose(tp[ok & circ], ref[ok & circ], rtol=1e-5, err_msg="Peters circular")
        np.testing.assert_allclose(tp[ok & ~circ], ref[ok & ~circ], rtol=5e-2, err_msg="Peters eccentric")


# ---------------------------------------------------------------------------------------------------------
# random input combinations
# ---------------------------------------------------------------------------------------------------------
def build_input(truth, source_type, rng, eccentric, spin_mode):
    """
    A random input built from the truth: returns (input columns, free columns, sky system).
    Free columns are not determined by the input (sampled, or conventional), so they are not compared.
    """
    spec = schema(source_type)
    has = lambda *cs: all(c in spec for c in cs)
    pick = lambda options: options[rng.integers(len(options))]
    inp, free = {}, set()
    take = lambda *cs: inp.update({c: truth[c] for c in cs if c in truth})

    # distance
    local = is_local(source_type)  # HubbleFlow = no: Redshift = 0 given or not, distance never from the redshift
    dist_opts = ["dL", "both"] + (["z"] if not local else []) + (["gal"] if has(*GAL) else []) \
        + (["none"] if "LuminosityDistance" not in d.COLUMNS[source_type]["REQUIRED_COLUMNS"] else [])
    dist = pick(dist_opts)
    if dist in ("dL", "both"):
        take("LuminosityDistance")
    if dist in ("z", "both"):
        take("Redshift")
    if dist == "none":
        free |= {"LuminosityDistance", "Amplitude"}
    has_z = dist != "none" or local

    # masses
    mass_opts = ["src", "src_ssb", "all"] + (["ssb", "mix"] if has_z else []) \
        + (["mt_q", "mc_q", "mc_qbig"] if has_z and has("ChirpMassSSBFrame") else [])
    if source_type == "StellarBinaryWDWD":
        mass_opts.append("none")
    masses = pick(mass_opts)
    take(*{"src": ["PrimaryMassSourceFrame", "SecondaryMassSourceFrame"],
           "src_ssb": ["PrimaryMassSourceFrame", "SecondaryMassSourceFrame", "PrimaryMassSSBFrame",
                       "SecondaryMassSSBFrame"],
           "ssb": ["PrimaryMassSSBFrame", "SecondaryMassSSBFrame"],
           "mix": ["PrimaryMassSourceFrame", "SecondaryMassSSBFrame"],
           "mt_q": ["TotalMassSSBFrame", "MassRatio"],
           "mc_q": ["ChirpMassSSBFrame", "MassRatio"],
           "mc_qbig": ["ChirpMassSSBFrame", "MassRatioBig"],
           "all": [c for c in spec if "Mass" in c],
           "none": []}[masses])
    if masses == "none":
        free |= {c for c in spec if "Mass" in c} | {"TimeCoalescencePetersSourceFrame",
                                                    "TimeCoalescencePetersSSBFrame"}

    # orbit
    if eccentric or source_type == "EMRI":
        take("Eccentricity")
    elif rng.random() < 0.3:
        inp["Eccentricity"] = np.zeros(len(truth["ID"])) * u.one
    if source_type == "EMRI":
        take("SemiLatusRectum")
    else:
        if eccentric:
            freq_opts = ["orb_src", "orb_both"] + (["orb_ssb"] if has_z else [])
        else:
            freq_opts = ["orb_src", "f22_src", "all"] + (["orb_ssb", "f22_ssb"] if has_z else [])
        freq = pick(freq_opts)
        take(*{"orb_src": ["OrbitalFrequencySourceFrame"],
               "orb_ssb": ["OrbitalFrequencySSBFrame"],
               "orb_both": ["OrbitalFrequencySourceFrame", "OrbitalFrequencySSBFrame"],
               "f22_src": ["GW22FrequencySourceFrame"],
               "f22_ssb": ["GW22FrequencySSBFrame"],
               "all": [c for c in spec if "Frequency" in c and "Derivative" not in c]}[freq])
        if source_type == "StellarBinaryWDWD":
            fd = pick(["gw22", "orb_src", "orb_ssb"] + (["gr"] if masses != "none" else []))
            take(*{"gw22": ["GW22FrequencyDerivativeSourceFrame"],
                   "orb_src": ["OrbitalFrequencyDerivativeSourceFrame"],
                   "orb_ssb": ["OrbitalFrequencyDerivativeSSBFrame"], "gr": []}[fd])
            if rng.random() < 0.5:
                take("Amplitude")
        elif "OrbitalFrequencyDerivativeSourceFrame" in truth and rng.random() < 0.5:
            take("OrbitalFrequencyDerivativeSourceFrame")
        if not eccentric and rng.random() < 0.3:
            take(*[c for c in truth if c.startswith("TimeCoalescencePeters")][: rng.integers(1, 3)])

    # spins
    for body in spin_bodies(source_type):
        chi, th, ph = f"{body}SpinParameter", f"PolarAngle{body}Spin", f"AzimuthalAngle{body}Spin"
        comps = [f"{body}SpinComp{a}" for a in "XYZ"]
        if not has_components(source_type, body):
            opts = ["chi", "chi_angles", "chi_th"]
        elif spin_mode == "precessing":
            opts = ["chi", "chi_angles", "comps", "chi_comps", "all"]
        else:
            opts = ["chi", "chi_angles", "comps", "sz", "chi_sz", "all"]
        how = pick(opts)
        take(*{"chi": [chi], "chi_angles": [chi, th, ph], "chi_th": [chi, th], "comps": comps, "sz": [comps[2]],
               "chi_sz": [chi, comps[2]], "chi_comps": [chi] + comps, "all": [chi, th, ph] + comps}[how])
        aligned_truth = np.all(np.isin(truth[th].value, [0.0, np.pi]))
        if how in ("chi", "chi_th", "sz", "chi_sz") or (how in ("comps", "chi_comps") and aligned_truth):
            free.add(ph)  # not given / undefined for aligned spins
            if how in ("chi", "chi_th") and not aligned_truth:
                free |= {ph} | set(comps)
            if how == "chi" and (spin_mode != "aligned" or "sampling" in spec[th]):
                free |= {th} | set(comps)

    # sky
    system = pick(["Equatorial", "Ecliptic"])
    if dist == "gal":  # distance (and redshift) only from the galactocentric position
        sky = pick(["gal", "gal_eq"])
    else:
        sky = pick(["eq", "ecl", "both", "none"] + (["gal", "gal_eq"] if has(*GAL) and dist != "none" else []))
    take(*{"eq": EQ, "ecl": ECL, "both": EQ + ECL, "none": (), "gal": GAL, "gal_eq": GAL + EQ}[sky])
    if sky == "none":
        free |= set(EQ + ECL)

    # phases
    if "MeanAnomaly" in spec:
        ph = pick(["none", "ma", "op", "both"])
        take(*{"none": [], "ma": ["MeanAnomaly"], "op": ["OrbitalPhase"], "both": ["MeanAnomaly", "OrbitalPhase"]}[ph])
        if ph == "none" or (eccentric and ph != "both"):
            free |= {"MeanAnomaly", "OrbitalPhase"}

    # other optional columns
    for c in ("InclinationAngle", "PolarisationAngle", "PhaseReferenceSourceFrame", "RadialPhase", "AzimuthalPhase",
              "PolarPhase", "TimeCoalescenceSourceFrame", "TimeCoalescenceSSBFrame", "TimeReferenceSSBFrame",
              "EstimatedSNR", "ID", "PopulationFlag"):
        if c in d.COLUMNS[source_type]["REQUIRED_COLUMNS"] or (c in truth and rng.random() < 0.5):
            take(c)
        else:
            free.add(c)
    if "TimeCoalescenceSourceFrame" in inp or "TimeCoalescenceSSBFrame" in inp:
        free -= {"TimeCoalescenceSourceFrame", "TimeCoalescenceSSBFrame"}

    # alternative units
    for c in list(inp):
        q = inp[c]
        if isinstance(q, u.Quantity) and rng.random() < 0.4:
            alts = ALT_UNITS.get(q.unit.to_string(), [])
            if alts and c != "ID":
                inp[c] = q.to(alts[rng.integers(len(alts))])
    return inp, free, system


def swap_labels(inp, truth, rows):
    """
    Exchange primary and secondary quantities on some rows (as a user with unordered masses would). Every
    primary/secondary column is given for both bodies, so that the swapped input is a consistent catalogue.
    """
    inp = dict(inp)
    for c in list(inp):
        for a, b in (("Primary", "Secondary"), ("Secondary", "Primary")):
            if a in c and c.replace(a, b) in truth:
                inp[c.replace(a, b)] = truth[c.replace(a, b)].to(inp[c].unit)
    out = {k: v.copy() for k, v in inp.items()}
    for c in inp:
        if c.startswith("Primary") or "Primary" in c:
            s = c.replace("Primary", "Secondary")
            if s in inp:
                out[c][rows], out[s][rows] = inp[s][rows], inp[c][rows]
    for c in ("MassRatio", "MassRatioBig"):
        if c in out:
            out[c][rows] = 1 / inp[c][rows]
    return out


TOL = {  # relative tolerance of derived quantities vs the truth
    "Redshift": 1e-4,  # spline of Planck15
    "default": 1e-6,
}


def compare(out, truth, free, source_type, context):
    errors = []
    for c in truth:
        if c in free or c not in out.colnames:
            continue
        a, b = out[c], truth[c]
        if c in d.TEXT_COLUMNS:
            if not np.array_equal(np.asarray(a).astype(str) if a.dtype.kind in "US" else np.asarray(a.value),
                                  np.asarray(b).astype(str) if b.dtype.kind in "US" else np.asarray(b.value)):
                errors.append(f"{c}: values differ")
            continue
        x, y = a.to_value(b.unit), b.value
        if c in AZIMUTHAL:
            diff = func._angle_difference(x, y)
            if np.max(diff) > 1e-8:
                errors.append(f"{c}: angle difference {np.max(diff):.3g} rad")
            continue
        if b.unit == u.rad:
            if np.max(np.abs(x - y)) > 1e-8:
                errors.append(f"{c}: difference {np.max(np.abs(x - y)):.3g} rad")
            continue
        rtol = TOL.get(c, TOL["default"])
        if any(k in c for k in ("SSBFrame", "Mass")) and c != "MassRatio":
            rtol = max(rtol, 1e-6)
        atol = 1e-9 if "SpinComp" in c else 0.0
        if not np.allclose(x, y, rtol=rtol, atol=atol):
            rel = np.max(np.abs(x - y) / np.maximum(np.abs(y), 1e-300))
            errors.append(f"{c}: max relative difference {rel:.3g}")
    assert not errors, f"{context}\n" + "\n".join(errors)


CASES = [(st, ecc, mode) for st in TYPES for ecc in ((False, True) if st not in ("EMRI", "StellarBinaryWDWD")
                                                     else (st == "EMRI",))
         for mode in (("precessing", "aligned", "antialigned") if spin_bodies(st) else ("precessing",))]


@pytest.mark.parametrize("source_type,eccentric,spin_mode", CASES)
def test_random_input_combinations(source_type, eccentric, spin_mode):
    n_trials = int(os.environ.get("STRESS_TRIALS", 25))
    for trial in range(n_trials):
        seed = zlib.crc32(f"{source_type}{eccentric}{spin_mode}{trial}".encode())
        rng = np.random.default_rng(seed)
        truth = make_truth(source_type, n=12, seed=seed, eccentric=eccentric, spin_mode=spin_mode)
        inp, free, system = build_input(truth, source_type, rng, eccentric, spin_mode)
        swapped = source_type in PAIRED and rng.random() < 0.3
        if swapped:
            inp = swap_labels(inp, truth, rng.random(12) < 0.5)
        context = f"trial {trial} (seed {seed}): system {system}, input {sorted(inp)}, swapped {swapped}"
        try:
            out = run(source_type, inp, system, seed=trial)
        except Exception as e:  # pragma: no cover - reported with the context
            raise AssertionError(f"{context}\nraised {type(e).__name__}: {e}") from e
        check_invariants(out, source_type, system)
        compare(out, truth, free, source_type, context)


def test_full_truth_round_trip_every_type():
    for st in TYPES:
        for ecc in ((False, True) if st not in ("EMRI", "StellarBinaryWDWD") else (st == "EMRI",)):
            truth = make_truth(st, n=15, seed=3, eccentric=ecc)
            for system, drop in (("Equatorial", ECL + GAL), ("Ecliptic", EQ + GAL)):
                inp = {k: v for k, v in truth.items() if k not in drop}
                out = run(st, inp, system)
                check_invariants(out, st, system)
                compare(out, truth, set(), st, f"{st} eccentric={ecc} {system}")


# ---------------------------------------------------------------------------------------------------------
# spin and phase rules
# ---------------------------------------------------------------------------------------------------------
def bhbh_base(n=10, seed=0, spin_mode="precessing"):
    t = make_truth("StellarBinaryBHBH", n=n, seed=seed, spin_mode=spin_mode)
    base = {c: t[c] for c in ("PrimaryMassSourceFrame", "SecondaryMassSourceFrame", "OrbitalFrequencySourceFrame",
                              "LuminosityDistance", "SecondarySpinParameter")}
    return t, base


def test_spin_z_only_gives_aligned_and_antialigned():
    t, base = bhbh_base(spin_mode="antialigned")
    out = run("StellarBinaryBHBH", {**base, "PrimarySpinCompZ": t["PrimarySpinCompZ"]})
    np.testing.assert_allclose(out["PrimarySpinParameter"].value, np.abs(t["PrimarySpinCompZ"].value))
    np.testing.assert_array_equal(out["PolarAnglePrimarySpin"].value, t["PolarAnglePrimarySpin"].value)
    assert set(np.unique(out["PolarAnglePrimarySpin"].value)) <= {0.0, np.pi}
    np.testing.assert_allclose(out["PrimarySpinCompX"].value, 0, atol=1e-15)
    np.testing.assert_allclose(out["PrimarySpinCompY"].value, 0, atol=1e-15)


def test_spin_magnitude_only_is_aligned_for_binaries_and_sampled_for_emri():
    t, base = bhbh_base()
    out = run("StellarBinaryBHBH", {**base, "PrimarySpinParameter": t["PrimarySpinParameter"]})
    assert np.all(out["PolarAnglePrimarySpin"].value == 0)
    np.testing.assert_allclose(out["PrimarySpinCompZ"].value, t["PrimarySpinParameter"].value)
    e = make_truth("EMRI", n=200, seed=1)
    inp = {c: e[c] for c in d.COLUMNS["EMRI"]["REQUIRED_COLUMNS"]}
    out = run("EMRI", inp)
    th = out["PolarAnglePrimarySpin"].value
    assert th.min() >= 0 and th.max() <= np.pi and np.std(np.cos(th)) > 0.4  # cos-uniform


def test_spin_components_give_magnitude_and_angles():
    t, base = bhbh_base()
    comps = {f"PrimarySpinComp{a}": t[f"PrimarySpinComp{a}"] for a in "XYZ"}
    out = run("StellarBinaryBHBH", {**base, **comps})
    for c in ("PrimarySpinParameter", "PolarAnglePrimarySpin"):
        np.testing.assert_allclose(out[c].value, t[c].value, rtol=1e-12, atol=1e-12)
    assert np.all(func._angle_difference(out["AzimuthalAnglePrimarySpin"].value,
                                         t["AzimuthalAnglePrimarySpin"].value) < 1e-12)


def test_zero_spin_components():
    t, base = bhbh_base(n=3)
    zero = np.zeros(3) * u.one
    out = run("StellarBinaryBHBH", {**base, "PrimarySpinCompX": zero, "PrimarySpinCompY": zero,
                                    "PrimarySpinCompZ": zero})
    assert np.all(out["PrimarySpinParameter"].value == 0) and np.all(out["PolarAnglePrimarySpin"].value == 0)


def test_spin_angles_out_of_range_raise():
    t, base = bhbh_base()
    for col, bad in (("PolarAnglePrimarySpin", 3.5), ("PolarAnglePrimarySpin", -0.1),
                     ("AzimuthalAnglePrimarySpin", 7.0), ("AzimuthalAnglePrimarySpin", -0.5)):
        inp = {**base, "PrimarySpinParameter": t["PrimarySpinParameter"], col: np.full(10, bad) * u.rad}
        with pytest.raises(ValueError, match=f"'{col}' has .* outside the allowed range.*not wrapped"):
            run("StellarBinaryBHBH", inp)


@pytest.mark.parametrize("given", [(), ("MeanAnomaly",), ("OrbitalPhase",), ("MeanAnomaly", "OrbitalPhase")])
def test_phases_circular_are_equal_eccentric_independent(given):
    for ecc in (False, True):
        t = make_truth("StellarBinaryBHBH", n=10, seed=5, eccentric=ecc)
        inp = {c: t[c] for c in d.COLUMNS["StellarBinaryBHBH"]["REQUIRED_COLUMNS"]}
        inp["Eccentricity"] = t["Eccentricity"]
        inp.update({c: t[c] for c in given})
        out = run("StellarBinaryBHBH", inp)
        ma, op = out["MeanAnomaly"].value, out["OrbitalPhase"].value
        if not ecc:
            np.testing.assert_allclose(ma, op)
        elif len(given) < 2:
            assert np.all(ma != op)
        for c in given:
            np.testing.assert_allclose(out[c].value, t[c].value)


def test_mixed_circular_and_eccentric_rows():
    t = make_truth("StellarBinaryBHBH", n=10, seed=6, eccentric=True)
    e = t["Eccentricity"].copy()
    e[:5] = 0
    inp = {c: t[c] for c in d.COLUMNS["StellarBinaryBHBH"]["REQUIRED_COLUMNS"]}
    inp.update(Eccentricity=e, MeanAnomaly=t["MeanAnomaly"])
    out = run("StellarBinaryBHBH", inp)
    np.testing.assert_allclose(out["OrbitalPhase"].value[:5], t["MeanAnomaly"].value[:5])
    assert np.all(out["OrbitalPhase"].value[5:] != t["MeanAnomaly"].value[5:])
    check_invariants(out, "StellarBinaryBHBH", "Equatorial")


def test_local_sources_redshift_zero():
    """HubbleFlow = no: Redshift = 0 with a non-zero distance; no frame change of frequencies and masses."""
    t = make_truth("StellarBinaryNSWD", n=20, seed=21, eccentric=True)
    inp = {c: t[c] for c in d.COLUMNS["StellarBinaryNSWD"]["REQUIRED_COLUMNS"]}
    inp.update(Eccentricity=t["Eccentricity"], OrbitalFrequencySSBFrame=t["OrbitalFrequencySSBFrame"],
               **{c: t[c] for c in GAL})
    inp["LuminosityDistance"] = inp["LuminosityDistance"].to(u.kpc)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*HubbleFlow")  # no warning about the flag
        out = run("StellarBinaryNSWD", inp, hubble="no")
    assert np.all(out["Redshift"].value == 0)
    np.testing.assert_allclose(out["LuminosityDistance"].value, t["LuminosityDistance"].value, rtol=1e-12)
    for a, b in (("OrbitalFrequencySSBFrame", "OrbitalFrequencySourceFrame"),
                 ("PrimaryMassSSBFrame", "PrimaryMassSourceFrame")):
        np.testing.assert_array_equal(out[a].value, out[b].value)
    check_invariants(out, "StellarBinaryNSWD", "Equatorial")


@pytest.mark.parametrize("value,expected", [("yes", "yes"), ("Yes", "yes"), ("TRUE", "yes"), (True, "yes"),
                                            ("no", "no"), (" False ", "no"), (False, "no"), (np.bool_(False), "no")])
def test_hubble_flow_values(value, expected):
    st = "StellarBinaryBHBH" if expected == "yes" else "StellarBinaryNSWD"
    t, inp = base_input(st)
    meta = {"CommonDatasetName": "t", "SkyCoordinateSystem": "Equatorial", "HubbleFlow": value}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, meta = func.validate_and_complete_data(to_qtable(inp), meta, st, randomstate=0)
    assert meta["HubbleFlow"] == expected


@pytest.mark.parametrize("meta_value,match", [(None, "'HubbleFlow' is required"), ("maybe", "yes/true or no/false"),
                                              ("1", "yes/true or no/false")])
def test_hubble_flow_missing_or_invalid(meta_value, match):
    t, inp = base_input()
    meta = {"CommonDatasetName": "t", "SkyCoordinateSystem": "Equatorial"}
    if meta_value is not None:
        meta["HubbleFlow"] = meta_value
    with pytest.raises(ValueError, match=match):
        func.validate_and_complete_data(to_qtable(inp), meta, "StellarBinaryBHBH", randomstate=0)


def test_hubble_flow_inconsistent_redshift_raises():
    t, inp = base_input("StellarBinaryBHBH")  # cosmological truth
    with pytest.raises(ValueError, match="HubbleFlow = no .* Redshift is not 0"):
        run("StellarBinaryBHBH", {**inp, "Redshift": t["Redshift"]}, hubble="no")
    with pytest.raises(ValueError, match="HubbleFlow = yes .* Redshift = 0"):
        run("StellarBinaryBHBH", {**inp, "Redshift": 0 * t["Redshift"]}, hubble="yes")
    t, inp = base_input("MBHB")  # distance required: not derivable from Redshift without the Hubble flow
    inp = {k: v for k, v in inp.items() if k != "LuminosityDistance"}
    with pytest.raises(ValueError, match="Missing required columns.*LuminosityDistance"):
        run("MBHB", {**inp, "Redshift": 0 * t["Redshift"]}, hubble="no")


def test_hubble_flow_distance_warnings():
    def validate(st, inp, hubble):
        meta = {"CommonDatasetName": "t", "SkyCoordinateSystem": "Equatorial", "HubbleFlow": hubble}
        return func.validate_and_complete_data(to_qtable(inp), meta, st, randomstate=0)[0]

    t, inp = base_input("StellarBinaryNSWD")  # galactic distances
    with pytest.warns(UserWarning, match="HubbleFlow = yes .* closer than"):
        out = validate("StellarBinaryNSWD", inp, "yes")
    assert np.all(out["Redshift"].value > 0) and np.all(out["Redshift"].value < 1e-5)  # Planck15, as asked
    t, inp = base_input("StellarBinaryBHBH")  # tens of Mpc and more
    with pytest.warns(UserWarning, match="HubbleFlow = no .* farther than"):
        out = validate("StellarBinaryBHBH", inp, "no")
    assert np.all(out["Redshift"].value == 0)


# ---------------------------------------------------------------------------------------------------------
# error cases
# ---------------------------------------------------------------------------------------------------------
def base_input(source_type="StellarBinaryBHBH", n=10, seed=0, eccentric=False, extra=()):
    t = make_truth(source_type, n=n, seed=seed, eccentric=eccentric)
    inp = {c: t[c] for c in d.COLUMNS[source_type]["REQUIRED_COLUMNS"]}
    inp.update({c: t[c] for c in extra})
    return t, inp


def perturb(q, factor=1 + 1e-3, rows=slice(3, 4)):
    q = q.copy()
    q[rows] = q[rows] * factor
    return q


ERROR_CASES = {
    # (description): (source type, function(truth, input) -> input, error regex)
    "negative mass": ("StellarBinaryBHBH", lambda t, i: {**i, "PrimaryMassSourceFrame": -i["PrimaryMassSourceFrame"]},
                      "PrimaryMassSourceFrame' has .* outside the allowed range"),
    "zero frequency": ("StellarBinaryBHBH", lambda t, i: {**i, "OrbitalFrequencySourceFrame": 0 * i["OrbitalFrequencySourceFrame"]},
                       "outside the allowed range"),
    "spin > 1": ("StellarBinaryBHBH", lambda t, i: {**i, "PrimarySpinParameter": i["PrimarySpinParameter"] + 1.5 * u.one},
                 "PrimarySpinParameter' has .* outside"),
    "eccentricity 1": ("StellarBinaryBHBH", lambda t, i: {**i, "Eccentricity": np.ones(10) * u.one}, "Eccentricity"),
    "negative redshift": ("MBHB", lambda t, i: {**i, "Redshift": -t["Redshift"]}, "Redshift' has .* outside"),
    "declination > pi/2": ("StellarBinaryBHBH", lambda t, i: {**i, "RightAscension": t["RightAscension"],
                                                             "Declination": np.full(10, 2.0) * u.rad},
                           "Declination.*not wrapped"),
    "RA negative": ("StellarBinaryBHBH", lambda t, i: {**i, "RightAscension": t["RightAscension"] - np.pi * u.rad,
                                                      "Declination": t["Declination"]}, "RightAscension"),
    "longitude in deg out of range": ("StellarBinaryBHBH", lambda t, i: {**i, "EclipticLongitude": np.full(10, -10) * u.deg,
                                                                        "EclipticLatitude": t["EclipticLatitude"]},
                                      "EclipticLongitude"),
    "inclination > pi": ("StellarBinaryBHBH", lambda t, i: {**i, "InclinationAngle": np.full(10, 4.0) * u.rad},
                         "InclinationAngle"),
    "polarisation > pi": ("StellarBinaryBHBH", lambda t, i: {**i, "PolarisationAngle": np.full(10, 4.0) * u.rad},
                          "PolarisationAngle"),
    "NaN": ("StellarBinaryBHBH", lambda t, i: {**i, "LuminosityDistance": perturb(i["LuminosityDistance"], np.nan)},
            "non-finite"),
    "inf": ("StellarBinaryBHBH", lambda t, i: {**i, "LuminosityDistance": perturb(i["LuminosityDistance"], np.inf)},
            "non-finite"),
    "wrong unit": ("StellarBinaryBHBH", lambda t, i: {**i, "LuminosityDistance": i["LuminosityDistance"].value * u.s},
                   "cannot be converted"),
    "no unit": ("StellarBinaryBHBH", lambda t, i: {**i, "LuminosityDistance": i["LuminosityDistance"].value},
                "has no unit"),
    "dimensionless angle": ("StellarBinaryBHBH", lambda t, i: {**i, "InclinationAngle": t["InclinationAngle"].value * u.one},
                            "InclinationAngle' has unit"),
    "text in numeric column": ("StellarBinaryBHBH", lambda t, i: {**i, "LuminosityDistance": np.array(["x"] * 10)},
                               "contains text"),
    "unknown column": ("StellarBinaryBHBH", lambda t, i: {**i, "Mass1": i["PrimaryMassSourceFrame"]}, "not defined"),
    "column of another type": ("StellarBinaryBHBH", lambda t, i: {**i, "Amplitude": np.ones(10) * u.one}, "not defined"),
    "duplicate ID": ("StellarBinaryBHBH", lambda t, i: {**i, "ID": np.zeros(10, dtype=int) * u.one}, "repeated"),
    "empty table": ("StellarBinaryBHBH", lambda t, i: {k: v[:0] for k, v in i.items()}, "no rows"),
    "missing required": ("StellarBinaryBHBH", lambda t, i: {k: v for k, v in i.items() if k != "OrbitalFrequencySourceFrame"},
                         "Missing required"),
    "missing distance": ("MBHB", lambda t, i: {k: v for k, v in i.items() if k != "LuminosityDistance"}, "Missing required"),
    # redundant inputs that disagree
    "forb src vs ssb": ("MBHB", lambda t, i: {**i, "OrbitalFrequencySSBFrame": perturb(t["OrbitalFrequencySSBFrame"])},
                        "Inconsistent input .*orbital frequency"),
    "f22 vs 2 forb": ("StellarBinaryBHBH", lambda t, i: {**i, "GW22FrequencySourceFrame": perturb(t["GW22FrequencySourceFrame"])},
                      "Inconsistent input .*orbital frequency"),
    "f22 ssb vs forb": ("StellarBinaryBHBH", lambda t, i: {**i, "GW22FrequencySSBFrame": perturb(t["GW22FrequencySSBFrame"])},
                        "Inconsistent input"),
    "mass src vs ssb": ("MBHB", lambda t, i: {**i, "SecondaryMassSSBFrame": perturb(t["SecondaryMassSSBFrame"])},
                        "Inconsistent input .*secondary mass"),
    "chirp mass": ("MBHB", lambda t, i: {**i, "ChirpMassSSBFrame": perturb(t["ChirpMassSSBFrame"])}, "ChirpMassSSBFrame"),
    "total mass": ("MBHB", lambda t, i: {**i, "TotalMassSSBFrame": perturb(t["TotalMassSSBFrame"])}, "TotalMassSSBFrame"),
    "mass ratio": ("MBHB", lambda t, i: {**i, "MassRatio": perturb(t["MassRatio"])}, "MassRatio"),
    "q vs qbig": ("MBHB", lambda t, i: {**i, "MassRatio": t["MassRatio"], "MassRatioBig": perturb(t["MassRatioBig"])},
                  "mass ratio"),
    "redshift vs distance 20%": ("MBHB", lambda t, i: {**i, "Redshift": perturb(t["Redshift"], 1.2)},
                                 "distance and redshift"),
    "coalescence time frames": ("MBHB", lambda t, i: {**i, "TimeCoalescenceSourceFrame": t["TimeCoalescenceSourceFrame"],
                                                      "TimeCoalescenceSSBFrame": perturb(t["TimeCoalescenceSSBFrame"])},
                                "time to coalescence"),
    "equatorial vs ecliptic": ("StellarBinaryBHBH", lambda t, i: {**i, **{c: t[c] for c in EQ},
                                                                 "EclipticLongitude": np.mod(t["EclipticLongitude"] + 1e-3 * u.rad, 2 * np.pi * u.rad),
                                                                 "EclipticLatitude": t["EclipticLatitude"]},
                               "sky position"),
    "galactocentric vs distance": ("StellarBinaryBHBH", lambda t, i: {**i, **{c: t[c] for c in GAL},
                                                                     "LuminosityDistance": perturb(i["LuminosityDistance"])},
                                   "distance"),
    "galactocentric vs equatorial": ("StellarBinaryBHBH", lambda t, i: {**i, **{c: t[c] for c in GAL},
                                                                       "RightAscension": np.mod(t["RightAscension"] + 1e-3 * u.rad, 2 * np.pi * u.rad),
                                                                       "Declination": t["Declination"]},
                                     "sky position"),
    "half sky pair": ("StellarBinaryBHBH", lambda t, i: {**i, "RightAscension": t["RightAscension"]}, "give both"),
    "partial galactocentric": ("StellarBinaryBHBH", lambda t, i: {**i, "GalactocentricX": t["GalactocentricX"]},
                               "Galactocentric"),
    "circular MA != OP": ("StellarBinaryBHBH", lambda t, i: {**i, "MeanAnomaly": t["MeanAnomaly"],
                                                            "OrbitalPhase": np.mod(t["OrbitalPhase"] + 0.1 * u.rad, 2 * np.pi * u.rad)},
                          "MeanAnomaly and OrbitalPhase must be equal"),
    "spin magnitude vs components": ("StellarBinaryBHBH", lambda t, i: {**i, **{f"PrimarySpinComp{a}": t[f"PrimarySpinComp{a}"] for a in "XYZ"},
                                                                       "PrimarySpinParameter": perturb(t["PrimarySpinParameter"], 1.01)},
                                     "primary spin"),
    "spin angle vs components": ("StellarBinaryBHBH", lambda t, i: {**i, **{f"PrimarySpinComp{a}": t[f"PrimarySpinComp{a}"] for a in "XYZ"},
                                                                   "PolarAnglePrimarySpin": perturb(t["PolarAnglePrimarySpin"], 1.01, slice(None))},
                                 "primary spin"),
    "spin Sz vs magnitude and angle": ("StellarBinaryBHBH", lambda t, i: {**i, "PolarAnglePrimarySpin": t["PolarAnglePrimarySpin"],
                                                                         "PrimarySpinCompZ": perturb(t["PrimarySpinCompZ"], 1.01, slice(None))},
                                       "primary spin"),
    "partial spin components": ("StellarBinaryBHBH", lambda t, i: {**i, "PrimarySpinCompX": t["PrimarySpinCompX"]},
                                "Spin components"),
    "|S| > 1": ("StellarBinaryBHBH", lambda t, i: {**i, **{f"PrimarySpinComp{a}": np.full(10, 0.7) * u.one for a in "XYZ"}},
                "magnitude > 1"),
    "Sz with tilted polar angle": ("StellarBinaryBHBH", lambda t, i: {k: v for k, v in i.items() if k != "PrimarySpinParameter"}
                                   | {"PrimarySpinCompZ": np.full(10, 0.3) * u.one, "PolarAnglePrimarySpin": np.full(10, 0.5) * u.rad},
                                   "aligned"),
    "BHNS primary lighter": ("StellarBinaryBHNS", lambda t, i: {**i, "PrimaryMassSourceFrame": i["SecondaryMassSourceFrame"],
                                                               "SecondaryMassSourceFrame": i["PrimaryMassSourceFrame"]},
                             "must be the heavier body"),
    "EMRI primary lighter": ("EMRI", lambda t, i: {**i, "PrimaryMassSourceFrame": i["SecondaryMassSourceFrame"],
                                                  "SecondaryMassSourceFrame": i["PrimaryMassSourceFrame"]},
                             "must be the heavier body"),
    "distance outside z grid": ("MBHB", lambda t, i: {**i, "LuminosityDistance": np.full(10, 1e8) * u.Mpc},
                                "outside the range supported"),
    "WDWD frequency only": ("StellarBinaryWDWD", lambda t, i: {"GW22FrequencySourceFrame": t["GW22FrequencySourceFrame"]},
                            "Missing required"),
    "WDWD redshift 0 without distance": ("StellarBinaryWDWD", lambda t, i: {**i, "Redshift": t["Redshift"],
                                                                           "PrimaryMassSourceFrame": t["PrimaryMassSourceFrame"],
                                                                           "SecondaryMassSourceFrame": t["SecondaryMassSourceFrame"]},
                                         None),  # accepted: no distance at all
    "WDWD fdot orb vs gw22": ("StellarBinaryWDWD", lambda t, i: {**i, "OrbitalFrequencyDerivativeSourceFrame":
                                                               perturb(t["OrbitalFrequencyDerivativeSourceFrame"])},
                              "frequency derivative"),
}


@pytest.mark.parametrize("name", list(ERROR_CASES))
def test_error_cases(name):
    source_type, mutate, match = ERROR_CASES[name]
    eccentric = False
    t, inp = base_input(source_type, eccentric=source_type == "EMRI")
    inp = mutate(t, inp)
    if match is None:
        out = run(source_type, inp)
        check_invariants(out, source_type, "Equatorial")
        return
    with pytest.raises(ValueError, match=match):
        run(source_type, inp)


ACCEPTED_CASES = {
    "redshift vs distance 1%": ("MBHB", lambda t, i: {**i, "Redshift": perturb(t["Redshift"], 1.01)}),
    "redundant within rtol": ("MBHB", lambda t, i: {**i, "OrbitalFrequencySSBFrame": perturb(t["OrbitalFrequencySSBFrame"], 1 + 1e-7)}),
    "eccentric MA != OP": ("StellarBinaryBHBH", lambda t, i: {**i, "Eccentricity": t["Eccentricity"],
                                                              "MeanAnomaly": t["MeanAnomaly"], "OrbitalPhase": t["OrbitalPhase"]}),
    "eccentric f22 != 2 forb": ("StellarBinaryBHBH", lambda t, i: {**i, "Eccentricity": t["Eccentricity"],
                                                                   "GW22FrequencySourceFrame": 2.3 * t["OrbitalFrequencySourceFrame"]}),
    "MA = OP up to 2 pi": ("StellarBinaryBHBH", lambda t, i: {**i, "MeanAnomaly": t["MeanAnomaly"] * 0 + 1e-14 * u.rad,
                                                              "OrbitalPhase": t["MeanAnomaly"] * 0 + 2 * np.pi * u.rad}),
    "angle at the bound within rounding": ("StellarBinaryBHBH", lambda t, i: {**i, "InclinationAngle": np.full(10, 180) * u.deg}),
    "q > 1 consistent with masses": ("MBHB", lambda t, i: {**i, "PrimaryMassSourceFrame": i["SecondaryMassSourceFrame"],
                                                           "SecondaryMassSourceFrame": i["PrimaryMassSourceFrame"],
                                                           "MassRatio": t["MassRatioBig"]}),
    "NSWD swapped (WD heavier label)": ("StellarBinaryNSWD", lambda t, i: {**i, "PrimaryMassSourceFrame": i["SecondaryMassSourceFrame"],
                                                                          "SecondaryMassSourceFrame": i["PrimaryMassSourceFrame"]}),
    "anti-aligned via Sz and pi": ("StellarBinaryBHBH", lambda t, i: {k: v for k, v in i.items() if k != "PrimarySpinParameter"}
                                   | {"PrimarySpinCompZ": np.full(10, -0.3) * u.one, "PolarAnglePrimarySpin": np.full(10, np.pi) * u.rad}),
    "mixed units": ("StellarBinaryBHBH", lambda t, i: {**i, "PrimaryMassSourceFrame": i["PrimaryMassSourceFrame"].to(u.kg),
                                                       "OrbitalFrequencySourceFrame": i["OrbitalFrequencySourceFrame"].to(u.mHz),
                                                       "LuminosityDistance": i["LuminosityDistance"].to(u.Gpc)}),
}


@pytest.mark.parametrize("name", list(ACCEPTED_CASES))
def test_accepted_edge_cases(name):
    source_type, mutate = ACCEPTED_CASES[name]
    t, inp = base_input(source_type, eccentric=source_type == "EMRI" or "eccentric" in name)
    out = run(source_type, mutate(t, inp))
    check_invariants(out, source_type, "Equatorial")


def test_inconsistency_message_is_clear():
    t, inp = base_input("MBHB")
    inp["OrbitalFrequencySSBFrame"] = perturb(t["OrbitalFrequencySSBFrame"])
    with pytest.raises(ValueError) as err:
        run("MBHB", inp)
    msg = str(err.value)
    assert "OrbitalFrequencySourceFrame" in msg and "OrbitalFrequencySSBFrame" in msg and "row 3" in msg


# ---------------------------------------------------------------------------------------------------------
# known values
# ---------------------------------------------------------------------------------------------------------
def test_ecliptic_pole_and_equinox():
    pole = run("StellarBinaryBHBH", {**base_input(n=2)[1], "EclipticLongitude": np.array([0.0, 0.0]) * u.rad,
                                     "EclipticLatitude": np.array([np.pi / 2, 0.0]) * u.rad})
    np.testing.assert_allclose(pole["RightAscension"].to_value(u.deg)[0], 270, atol=1e-3)
    np.testing.assert_allclose(pole["Declination"].to_value(u.deg)[0], 90 - 23.4393, atol=1e-3)
    assert func._angle_difference(pole["RightAscension"].value[1], 0) < 1e-4
    np.testing.assert_allclose(pole["Declination"].value[1], 0, atol=1e-4)


def test_sky_round_trip():
    t, inp = base_input(n=200, seed=2)
    out_ecl = run("StellarBinaryBHBH", {**inp, **{c: t[c] for c in EQ}}, "Ecliptic")
    back = run("StellarBinaryBHBH", {**inp, **{c: out_ecl[c] for c in ECL}}, "Equatorial")
    sep = func._sky_separation(back["RightAscension"].value, back["Declination"].value,
                               t["RightAscension"].value, t["Declination"].value)
    assert sep.max() < 1e-9


def test_redshift_from_distance_accuracy_over_full_range():
    z = np.logspace(-9, 2, 2000)
    dL = Planck15.luminosity_distance(z).to_value(u.Mpc)
    np.testing.assert_allclose(func._z_from_dL(dL), z, rtol=1e-4)


def test_wdwd_minimal_inputs():
    t = make_truth("StellarBinaryWDWD", n=10, seed=4)
    for inp in ({c: t[c] for c in ("GW22FrequencySourceFrame", "GW22FrequencyDerivativeSourceFrame")},
                {c: t[c] for c in ("GW22FrequencySourceFrame", "PrimaryMassSourceFrame", "SecondaryMassSourceFrame")},
                {c: t[c] for c in ("OrbitalFrequencySourceFrame", "OrbitalFrequencyDerivativeSSBFrame")}):
        out = run("StellarBinaryWDWD", inp)
        check_invariants(out, "StellarBinaryWDWD", "Equatorial")
        np.testing.assert_allclose(out["GW22FrequencyDerivativeSourceFrame"].value,
                                   t["GW22FrequencyDerivativeSourceFrame"].value, rtol=1e-6)


def test_validation_does_not_depend_on_global_random_state():
    t, inp = base_input()
    np.random.seed(1)
    a = run("StellarBinaryBHBH", dict(inp), seed=7)
    np.random.seed(2)
    b = run("StellarBinaryBHBH", dict(inp), seed=7)
    for c in a.colnames:
        np.testing.assert_array_equal(np.asarray(a[c]), np.asarray(b[c]))


# ---------------------------------------------------------------------------------------------------------
# end-to-end I/O
# ---------------------------------------------------------------------------------------------------------
META = {"CommonDatasetName": "stress", "Version": "1", "Owners": ["A"], "Contributors": "B", "Emails": "e",
        "References": "r", "Website": "w", "Description": "d", "Waveform": "W", "SkyCoordinateSystem": "Ecliptic",
        "HubbleFlow": "yes"}


def truth_dataframe(truth, cols, units):
    """DataFrame with arbitrary column names and a header mapping in the requested units."""
    df, header = {}, {}
    for i, c in enumerate(cols):
        name = f"col{i}"
        q = truth[c]
        if c in d.TEXT_COLUMNS:
            df[name] = np.asarray(q) if not isinstance(q, u.Quantity) else q.value
            header[c] = f"{name}[]"
        else:
            unit = units.get(c, q.unit)
            df[name] = q.to_value(unit)
            header[c] = f"{name}[{u.Unit(unit).to_string()}]"
    return pd.DataFrame(df), header


def read_binaries(path):
    with h5py.File(path, "r") as f:
        return {k: (ds.asstr()[()] if ds.dtype.kind in "OS" else ds[()]) for k, ds in f["Binaries"].items()}, \
            {k: ds.attrs.get("unit") for k, ds in f["Binaries"].items()}


@pytest.mark.parametrize("fmt", ["csv", "hdf5"])
def test_io_units_from_header_and_formats(fmt):
    t = make_truth("StellarBinaryBHBH", n=50, seed=8)
    cols = ["PrimaryMassSourceFrame", "SecondaryMassSourceFrame", "PrimarySpinParameter", "SecondarySpinParameter",
            "OrbitalFrequencySourceFrame", "LuminosityDistance", "RightAscension", "Declination", "ID",
            "PopulationFlag", "TimeCoalescenceSourceFrame"]
    units = {"OrbitalFrequencySourceFrame": "mHz", "LuminosityDistance": "kpc", "RightAscension": "deg",
             "Declination": "deg", "TimeCoalescenceSourceFrame": "yr"}
    df, header = truth_dataframe(t, cols, units)
    data_path, meta_path, header_path, _ = cm.write_temp_inputs(df, META, header, temp_data_format=fmt)
    data, meta, _ = cm.process_catalog(sourcetype="StellarBinaryBHBH", input_data=data_path, input_metadata=meta_path,
                                       input_header=header_path, output="io.hdf5")
    b, un = read_binaries("io_stress.hdf5")
    for c in ("OrbitalFrequencySourceFrame", "LuminosityDistance", "TimeCoalescenceSourceFrame"):
        np.testing.assert_allclose(b[c], t[c].value, rtol=1e-12, err_msg=c)
        assert un[c] == str(u.Unit(schema("StellarBinaryBHBH")[c]["unit"]))
    for c in ECL:
        np.testing.assert_allclose(b[c], t[c].value, atol=1e-8)
    assert list(b["ID"]) == list(t["ID"].value) and list(b["PopulationFlag"]) == list(t["PopulationFlag"])
    # read back
    rdata, rmeta, _ = cm.process_catalog(sourcetype="StellarBinaryBHBH", read="io_stress.hdf5")
    for c in data.colnames:
        np.testing.assert_array_equal(np.asarray(rdata[c]), np.asarray(data[c]), err_msg=c)
    assert rmeta["SkyCoordinateSystem"] == "Ecliptic"


def test_io_bad_unit_in_header():
    t = make_truth("StellarBinaryBHBH", n=5, seed=9)
    cols = ["PrimaryMassSourceFrame", "SecondaryMassSourceFrame", "PrimarySpinParameter", "SecondarySpinParameter",
            "OrbitalFrequencySourceFrame", "LuminosityDistance"]
    df, header = truth_dataframe(t, cols, {})
    header["LuminosityDistance"] = "col5[s]"
    paths = cm.write_temp_inputs(df, META, header)
    with pytest.raises(ValueError, match="LuminosityDistance"):
        cm.process_catalog(sourcetype="StellarBinaryBHBH", input_data=paths[0], input_metadata=paths[1],
                           input_header=paths[2], output="bad.hdf5")
    assert not os.path.exists("bad_stress.hdf5")


def test_io_negative_longitudes_in_file_raise():
    """Angles must be in the define.py range: a catalogue with longitudes in [-pi, pi] is rejected."""
    t = make_truth("StellarBinaryBHBH", n=5, seed=10)
    cols = ["PrimaryMassSourceFrame", "SecondaryMassSourceFrame", "PrimarySpinParameter", "SecondarySpinParameter",
            "OrbitalFrequencySourceFrame", "LuminosityDistance", "EclipticLongitude", "EclipticLatitude"]
    df, header = truth_dataframe(t, cols, {})
    df["col6"] = df["col6"] - np.pi
    paths = cm.write_temp_inputs(df, META, header)
    with pytest.raises(ValueError, match="EclipticLongitude.*not wrapped"):
        cm.process_catalog(sourcetype="StellarBinaryBHBH", input_data=paths[0], input_metadata=paths[1],
                           input_header=paths[2], output="neg.hdf5")


def test_merge_of_chunks_matches_single_run():
    t = make_truth("StellarBinaryBHBH", n=40, seed=11)
    cols = ["PrimaryMassSourceFrame", "SecondaryMassSourceFrame", "PrimarySpinParameter", "SecondarySpinParameter",
            "OrbitalFrequencySourceFrame", "LuminosityDistance", "EclipticLongitude", "EclipticLatitude", "ID"]
    df, header = truth_dataframe(t, cols, {})
    paths = cm.write_temp_inputs(df, META, header)
    cm.process_catalog(sourcetype="StellarBinaryBHBH", input_data=paths[0], input_metadata=paths[1],
                       input_header=paths[2], output="single.hdf5")
    chunks = []
    for k, part in enumerate((df.iloc[:25], df.iloc[25:])):  # 25 rows per chunk, the last has 15
        p = cm.write_temp_inputs(part.reset_index(drop=True), META, header)
        cm.process_catalog(sourcetype="StellarBinaryBHBH", input_data=p[0], input_metadata=p[1],
                           input_header=p[2], output=f"chunk{k}.hdf5", randomstate=(42, k))
        chunks.append(f"chunk{k}_stress.hdf5")
    cm.merge_hdf5(chunks, "merged.hdf5")
    single, _ = read_binaries("single_stress.hdf5")
    merged, _ = read_binaries("merged.hdf5")
    assert set(single) == set(merged)
    with h5py.File("merged.hdf5", "r") as f:
        meta = dict(f["Metadata"].attrs)
    assert meta["NumberChunks"] == 2 and meta["RowsPerChunk"] == 25 and meta["RandomSeed"] == 42 and "ChunkIndex" not in meta
    sampled = ("InclinationAngle", "PolarisationAngle", "MeanAnomaly", "OrbitalPhase", "AzimuthalAnglePrimarySpin",
               "AzimuthalAngleSecondarySpin", "PrimarySpinCompX", "PrimarySpinCompY", "SecondarySpinCompX",
               "SecondarySpinCompY")
    for c in single:
        if c not in sampled:
            np.testing.assert_array_equal(merged[c], single[c], err_msg=c)
        else:  # chunk 0 = (42, 0) = seed 42: same random values as the single run; chunk 1 has its own
            np.testing.assert_array_equal(merged[c][:25], single[c][:25], err_msg=c)
            if "Comp" not in c:  # the components are 0 for aligned spins: only the angles are random
                assert not np.allclose(merged[c][25:], single[c][25:]), c


def test_update_adds_a_column_and_checks_it():
    t = make_truth("StellarBinaryBHBH", n=20, seed=12)
    cols = ["PrimaryMassSourceFrame", "SecondaryMassSourceFrame", "PrimarySpinParameter", "SecondarySpinParameter",
            "OrbitalFrequencySourceFrame", "LuminosityDistance"]
    df, header = truth_dataframe(t, cols, {})
    paths = cm.write_temp_inputs(df, META, header)
    cm.process_catalog(sourcetype="StellarBinaryBHBH", input_data=paths[0], input_metadata=paths[1],
                       input_header=paths[2], output="up.hdf5")
    snr = pd.DataFrame({"snr": t["EstimatedSNR"].value})
    p = cm.write_temp_inputs(snr, META, {"EstimatedSNR": "snr[]"})
    cm.process_catalog(sourcetype="StellarBinaryBHBH", input_data=p[0], input_metadata=p[1], input_header=p[2],
                       output="up_stress.hdf5", update=True)
    b, _ = read_binaries("up_stress.hdf5")
    np.testing.assert_allclose(b["EstimatedSNR"], t["EstimatedSNR"].value)


def test_hubble_flow_in_file_update_and_merge():
    t = make_truth("StellarBinaryBHBH", n=10, seed=16)
    cols = ["PrimaryMassSourceFrame", "SecondaryMassSourceFrame", "PrimarySpinParameter", "SecondarySpinParameter",
            "OrbitalFrequencySourceFrame", "LuminosityDistance"]
    df, header = truth_dataframe(t, cols, {})
    paths = cm.write_temp_inputs(df, {**META, "HubbleFlow": "True"}, header)
    cm.process_catalog(sourcetype="StellarBinaryBHBH", input_data=paths[0], input_metadata=paths[1],
                       input_header=paths[2], output="hf.hdf5")
    with h5py.File("hf_stress.hdf5", "r") as f:
        assert f["Metadata"].attrs["HubbleFlow"] == "yes"
    # an update cannot change the flag (derived columns depend on it); the same value written differently is fine
    snr = pd.DataFrame({"snr": t["EstimatedSNR"].value})
    for value, ok in (("true", True), ("no", False)):
        p = cm.write_temp_inputs(snr, {**META, "HubbleFlow": value}, {"EstimatedSNR": "snr[]"})
        kwargs = dict(sourcetype="StellarBinaryBHBH", input_data=p[0], input_metadata=p[1], input_header=p[2],
                      output="hf_stress.hdf5", update_replace=True)
        if ok:
            cm.process_catalog(**kwargs)
        else:
            with pytest.raises(ValueError, match="HubbleFlow"):
                cm.process_catalog(**kwargs)
    # adding the flag to an older catalogue without it: it must describe the Redshift column
    with h5py.File("hf_stress.hdf5", "a") as f:
        del f["Metadata"].attrs["HubbleFlow"]
    with pytest.raises(ValueError, match="does not describe"):
        func.read_or_update_hdf5("hf_stress.hdf5", "StellarBinaryBHBH", new_metadata={"HubbleFlow": "no"})
    func.read_or_update_hdf5("hf_stress.hdf5", "StellarBinaryBHBH", new_metadata={"HubbleFlow": "yes"})
    # files with a different flag cannot be merged
    import shutil
    shutil.copy("hf_stress.hdf5", "other.hdf5")
    with h5py.File("other.hdf5", "a") as f:
        f["Metadata"].attrs["HubbleFlow"] = "no"
    with pytest.raises(ValueError, match="HubbleFlow"):
        cm.merge_hdf5(["hf_stress.hdf5", "other.hdf5"], "m.hdf5", delete_inputs=False)


def test_cli_create(tmp_path):
    import subprocess
    import sys
    t = make_truth("StellarBinaryNSNS", n=10, seed=13)
    cols = ["PrimaryMassSourceFrame", "SecondaryMassSourceFrame", "OrbitalFrequencySourceFrame", "LuminosityDistance"]
    df, header = truth_dataframe(t, cols, {"OrbitalFrequencySourceFrame": "mHz"})
    paths = cm.write_temp_inputs(df, META, header)
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = subprocess.run([sys.executable, os.path.join(repo, "catalog_maker.py"), "--sourcetype", "StellarBinaryNSNS",
                          "--input_data", paths[0], "--input_metadata", paths[1], "--input_header", paths[2],
                          "--output", "cli.hdf5"], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    b, _ = read_binaries("cli_stress.hdf5")
    np.testing.assert_allclose(b["OrbitalFrequencySourceFrame"], t["OrbitalFrequencySourceFrame"].value, rtol=1e-12)


# ---------------------------------------------------------------------------------------------------------
# large catalogues (RUN_SLOW=1)
# ---------------------------------------------------------------------------------------------------------
slow = pytest.mark.skipif(not os.environ.get("RUN_SLOW"), reason="set RUN_SLOW=1")


@slow
def test_large_wdwd_catalogue():
    t = make_truth("StellarBinaryWDWD", n=1_000_000, seed=14)
    inp = {c: t[c] for c in ("GW22FrequencySourceFrame", "GW22FrequencyDerivativeSourceFrame", "Amplitude",
                             "EclipticLongitude", "EclipticLatitude", "LuminosityDistance", "InclinationAngle")}
    out = run("StellarBinaryWDWD", inp, "Ecliptic")
    check_invariants(out, "StellarBinaryWDWD", "Ecliptic")


@slow
def test_large_eccentric_nswd_catalogue():
    t = make_truth("StellarBinaryNSWD", n=10_000, seed=15, eccentric=True)
    inp = {c: t[c] for c in d.COLUMNS["StellarBinaryNSWD"]["REQUIRED_COLUMNS"]}
    inp["Eccentricity"] = t["Eccentricity"]
    out = run("StellarBinaryNSWD", inp)
    check_invariants(out, "StellarBinaryNSWD", "Equatorial")
