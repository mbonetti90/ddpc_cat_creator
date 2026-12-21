"""
Reference ("truth") populations for the stress tests.

A truth table is a complete, physically consistent catalogue of one source type in the define.py units.
It is computed here with independent formulas (astropy constants and cosmology, Kepler's law, Peters'
circular formula, quadrupole amplitude and frequency derivative, spin geometry, astropy sky frames), not
with the functions of func.py. Tests feed the pipeline partial / transformed versions of a truth table and
check that the output reproduces it.
"""
import numpy as np
from astropy import constants as const
from astropy import units as u
from astropy.coordinates import BarycentricMeanEcliptic, Galactocentric, SkyCoord
from astropy.cosmology import Planck15
from astropy.table import QTable

import define as d

GM_SUN = (const.G * const.M_sun).si.value  # m^3 s^-2
C = const.c.si.value

# typical ranges per source type: masses (Msun), source-frame orbital frequency (Hz), redshift
POPULATION = {
    "MBHB": dict(m1=(1e5, 1e7), q=(0.1, 1), forb=(1e-5, 1e-3), z=(0.5, 8)),
    "EMRI": dict(m1=(1e5, 1e7), m2=(1, 100), z=(0.1, 4)),
    "StellarBinaryBHBH": dict(m1=(5, 80), q=(0.2, 1), forb=(1e-3, 1e-2), z=(0.01, 0.3)),
    "StellarBinaryBHNS": dict(m1=(5, 30), m2=(1.1, 2.0), forb=(1e-3, 5e-2), z=(0.001, 0.05)),
    "StellarBinaryNSNS": dict(m1=(1.1, 2.0), q=(0.6, 1), forb=(1e-3, 5e-2), z=(0.001, 0.05)),
    "StellarBinaryNSWD": dict(m1=(1.2, 2.0), m2=(0.2, 1.0), forb=(5e-4, 5e-3), z=None),  # galactic: z = 0
    "StellarBinaryWDWD": dict(m1=(0.3, 1.2), q=(0.2, 1), forb=(5e-5, 5e-3), z=None),  # galactic: z = 0
}


def is_local(source_type):
    """Reference population in the Milky Way (HubbleFlow = no, Redshift = 0)."""
    return POPULATION[source_type]["z"] is None


def schema(source_type):
    return {**d.COLUMNS[source_type]["REQUIRED_COLUMNS"], **d.COLUMNS[source_type]["OPTIONAL_COLUMNS"]}


def spin_bodies(source_type):
    return [b for b in ("Primary", "Secondary") if f"{b}SpinParameter" in schema(source_type)]


def has_components(source_type, body):
    return f"{body}SpinCompX" in schema(source_type)


def chirp_mass(m1, m2):
    return (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2


def peters_circular(m1, m2, f_orb):
    """Peters (1964) coalescence time of a circular binary, seconds (masses in Msun, f_orb in Hz)."""
    M = m1 + m2
    a = (GM_SUN * M / (2 * np.pi * f_orb) ** 2) ** (1 / 3)
    return 5 / 256 * C ** 5 * a ** 4 / (GM_SUN ** 3 * m1 * m2 * M)


def peters_eccentric_approx(m1, m2, f_orb, e):
    """Fit to Peters' eccentric coalescence time (Mandel 2021), accurate to a few per cent."""
    return peters_circular(m1, m2, f_orb) * (1 + 0.27 * e ** 10 + 0.33 * e ** 20 + 0.2 * e ** 1000) * (1 - e ** 2) ** 3.5


def gw_amplitude(mc, f_gw, dL_Mpc):
    """h = 2 (G Mc)^(5/3) (pi f)^(2/3) / (c^4 d) (convention of evaluate_GW_amplitude)."""
    d_m = dL_Mpc * u.Mpc.to(u.m)
    return 2 * (GM_SUN * mc) ** (5 / 3) * (np.pi * f_gw) ** (2 / 3) / (C ** 4 * d_m)


def gw_fdot(mc, f_gw):
    """Quadrupole GW frequency derivative of a circular binary."""
    return 96 / 5 * np.pi ** (8 / 3) * (GM_SUN * mc / C ** 3) ** (5 / 3) * f_gw ** (11 / 3)


def make_truth(source_type, n=20, seed=0, eccentric=False, spin_mode="precessing"):
    """
    Complete consistent catalogue (dict column -> Quantity, define.py units) for one source type.
    spin_mode: "aligned" (polar angle 0), "antialigned" (0 or pi) or "precessing" (isotropic).
    For eccentric=False all orbits are circular (GW22 = 2 x orbital frequency, OrbitalPhase = MeanAnomaly).
    """
    rng = np.random.default_rng(seed)
    spec = schema(source_type)
    pop = POPULATION[source_type]
    U = lambda lo, hi: rng.uniform(lo, hi, n)
    LU = lambda lo, hi: 10 ** rng.uniform(np.log10(lo), np.log10(hi), n)
    t = {}

    # masses (m1 >= m2)
    m1 = LU(*pop["m1"])
    m2 = LU(*pop["m2"]) if "m2" in pop else m1 * U(*pop["q"])
    m1, m2 = np.maximum(m1, m2), np.minimum(m1, m2)

    # distance and redshift
    if pop["z"] is None:  # local source: no cosmological redshift, distance within the Galaxy
        z = np.zeros(n)
        dL = U(0.1, 30) * 1e-3  # 0.1 - 30 kpc
    else:
        z = LU(*pop["z"])
        dL = Planck15.luminosity_distance(z).to_value(u.Mpc)
    zp1 = 1 + z
    t["Redshift"] = z * u.one
    t["LuminosityDistance"] = dL * u.Mpc

    t["PrimaryMassSourceFrame"], t["SecondaryMassSourceFrame"] = m1 * u.Msun, m2 * u.Msun
    t["PrimaryMassSSBFrame"], t["SecondaryMassSSBFrame"] = m1 * zp1 * u.Msun, m2 * zp1 * u.Msun
    t["ChirpMassSSBFrame"] = chirp_mass(m1, m2) * zp1 * u.Msun
    t["TotalMassSSBFrame"] = (m1 + m2) * zp1 * u.Msun
    t["MassRatio"] = m2 / m1 * u.one
    t["MassRatioBig"] = m1 / m2 * u.one

    # orbit
    ecc = U(0.05, 0.6) if eccentric else np.zeros(n)
    t["Eccentricity"] = ecc * u.one
    if source_type == "EMRI":
        t["SemiLatusRectum"] = U(8, 20) * u.one
        t["InclinationAngle"] = np.arccos(U(-1, 1)) * u.rad
    else:
        forb = LU(*pop["forb"])
        t["OrbitalFrequencySourceFrame"] = forb * u.Hz
        t["OrbitalFrequencySSBFrame"] = forb / zp1 * u.Hz
        if not eccentric:
            t["GW22FrequencySourceFrame"] = 2 * forb * u.Hz
            t["GW22FrequencySSBFrame"] = 2 * forb / zp1 * u.Hz
            t["TimeCoalescencePetersSourceFrame"] = peters_circular(m1, m2, forb) * u.s
            t["TimeCoalescencePetersSSBFrame"] = peters_circular(m1, m2, forb) * zp1 * u.s
        if source_type == "StellarBinaryWDWD":
            mc = chirp_mass(m1, m2)
            fdot22 = gw_fdot(mc, 2 * forb)
            t["GW22FrequencyDerivativeSourceFrame"] = fdot22 * u.Hz ** 2
            t["OrbitalFrequencyDerivativeSourceFrame"] = fdot22 / 2 * u.Hz ** 2
            t["OrbitalFrequencyDerivativeSSBFrame"] = fdot22 / 2 / zp1 ** 2 * u.Hz ** 2
            t["Amplitude"] = gw_amplitude(mc, 2 * forb, dL) * u.one
        elif "OrbitalFrequencyDerivativeSourceFrame" in spec:
            t["OrbitalFrequencyDerivativeSourceFrame"] = LU(1e-20, 1e-14) * u.Hz ** 2

    # spins
    for body in spin_bodies(source_type):
        chi = U(0, 0.99)
        if spin_mode == "aligned":
            th = np.zeros(n)
        elif spin_mode == "antialigned":
            th = np.where(rng.random(n) < 0.5, 0.0, np.pi)
        else:
            th = np.arccos(U(-1, 1))
        ph = U(0, 2 * np.pi)
        t[f"{body}SpinParameter"] = chi * u.one
        t[f"PolarAngle{body}Spin"] = th * u.rad
        t[f"AzimuthalAngle{body}Spin"] = ph * u.rad
        if has_components(source_type, body):
            t[f"{body}SpinCompX"] = chi * np.sin(th) * np.cos(ph) * u.one
            t[f"{body}SpinCompY"] = chi * np.sin(th) * np.sin(ph) * u.one
            t[f"{body}SpinCompZ"] = chi * np.cos(th) * u.one

    # sky position (isotropic), ecliptic and galactocentric from astropy
    ra, dec = U(0, 2 * np.pi), np.arcsin(U(-1, 1))
    t["RightAscension"], t["Declination"] = ra * u.rad, dec * u.rad
    icrs = SkyCoord(ra=ra * u.rad, dec=dec * u.rad, distance=dL * u.Mpc, frame="icrs")
    ecl = icrs.transform_to(BarycentricMeanEcliptic(equinox="J2000"))
    t["EclipticLongitude"], t["EclipticLatitude"] = ecl.lon.to(u.rad), ecl.lat.to(u.rad)
    if "GalactocentricX" in spec:
        gc = icrs.transform_to(Galactocentric())
        t["GalactocentricX"], t["GalactocentricY"], t["GalactocentricZ"] = gc.x.to(u.kpc), gc.y.to(u.kpc), gc.z.to(u.kpc)

    # other angles
    t["InclinationAngle"] = t.get("InclinationAngle", np.arccos(U(-1, 1)) * u.rad)
    t["PolarisationAngle"] = U(0, np.pi) * u.rad
    ma = U(0, 2 * np.pi)
    t["MeanAnomaly"] = ma * u.rad
    t["OrbitalPhase"] = (U(0, 2 * np.pi) if eccentric else ma) * u.rad
    for col in ("PhaseReferenceSourceFrame", "RadialPhase", "AzimuthalPhase", "PolarPhase"):
        t[col] = U(0, 2 * np.pi) * u.rad

    # times, SNR, labels
    tc = LU(1e5, 1e9)
    t["TimeCoalescenceSourceFrame"] = tc * u.s
    t["TimeCoalescenceSSBFrame"] = tc * zp1 * u.s
    t["TimeReferenceSSBFrame"] = U(0, 1e7) * u.s
    t["EstimatedSNR"] = U(5, 100) * u.one
    t["ID"] = u.Quantity(np.arange(n) + 1000, u.one, dtype=np.int64)
    t["PopulationFlag"] = np.where(rng.random(n) < 0.5, "Astro", "DA")

    return {k: v for k, v in t.items() if k in spec}


def to_qtable(columns: dict) -> QTable:
    table = QTable()
    for k, v in columns.items():
        table[k] = v
    return table
