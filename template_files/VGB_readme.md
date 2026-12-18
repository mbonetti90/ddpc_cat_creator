# VGB.hdf5 — HDF5 Catalog README

_Auto-generated from catalog_maker.py on 2025-12-15 15:16:52 UTC_

## Overview
- Top-level groups: Binaries (per-row datasets), Metadata (file/catalog metadata)
- Number of entries (rows): 55
- Each dataset in Binaries may carry a 'unit' attribute. Always read it.

## Quick start
```python
import h5py
import pandas as pd

path = 'VGB.hdf5'
with h5py.File(path, 'r') as f:
    bins = f.get('Binaries')
    if bins is None:
        raise RuntimeError('Binaries group not found')
    units = {}
    for name, ds in bins.items():
        unit = ds.attrs.get('unit')
        if isinstance(unit, (bytes, bytearray)):
            unit = unit.decode('utf-8', errors='ignore')
        units[name] = unit or ''
    data = {name: ds[()] for name, ds in bins.items() if hasattr(ds, '__array__')}
df = pd.DataFrame(data)
print(df.shape)
print('Units:', units)
```

## Structure
```
/
├── Binaries
│   ├── Amplitude
│   ├── ChirpMassSSBFrame
│   ├── Declination
│   ├── Eccentricity
│   ├── GW22FrequencyDerivativeSourceFrame
│   ├── GW22FrequencySourceFrame
│   ├── GW22FrequencySSBFrame
│   ├── ID
│   ├── InclinationAngle
│   ├── LuminosityDistance
│   ├── MassRatio
│   ├── MassRatioBig
│   ├── OrbitalFrequencySourceFrame
│   ├── OrbitalFrequencySSBFrame
│   ├── PolarisationAngle
│   ├── PrimaryMassSourceFrame
│   ├── PrimaryMassSSBFrame
│   ├── Redshift
│   ├── RightAscension
│   ├── SecondaryMassSourceFrame
│   ├── SecondaryMassSSBFrame
│   ├── TimeCoalescencePetersSourceFrame
│   ├── TimeCoalescencePetersSSBFrame
│   ├── TimeReferenceSSBFrame
│   ├── TotalMassSSBFrame
│   ├── TrueAnomaly
└── Metadata
```

## Binaries datasets
Name | dtype | shape | unit
--- | --- | --- | ---
Amplitude | float64 | 55 | 
ChirpMassSSBFrame | float64 | 55 | solMass
Declination | float64 | 55 | rad
Eccentricity | float64 | 55 | 
GW22FrequencyDerivativeSourceFrame | float64 | 55 | Hz2
GW22FrequencySourceFrame | float64 | 55 | Hz
GW22FrequencySSBFrame | float64 | 55 | Hz
ID | object | 55 | 
InclinationAngle | float64 | 55 | rad
LuminosityDistance | float64 | 55 | Mpc
MassRatio | float64 | 55 | 
MassRatioBig | float64 | 55 | 
OrbitalFrequencySourceFrame | float64 | 55 | Hz
OrbitalFrequencySSBFrame | float64 | 55 | Hz
PolarisationAngle | float64 | 55 | rad
PrimaryMassSourceFrame | float64 | 55 | solMass
PrimaryMassSSBFrame | float64 | 55 | solMass
Redshift | float64 | 55 | None
RightAscension | float64 | 55 | rad
SecondaryMassSourceFrame | float64 | 55 | solMass
SecondaryMassSSBFrame | float64 | 55 | solMass
TimeCoalescencePetersSourceFrame | float64 | 55 | s
TimeCoalescencePetersSSBFrame | float64 | 55 | s
TimeReferenceSSBFrame | float64 | 55 | s
TotalMassSSBFrame | float64 | 55 | solMass
TrueAnomaly | float64 | 55 | rad

## Metadata

### Description

LISA Verification Binaries
Candidate verification binaries are a class of binary stars with ultrashort orbital periods, consisting of a white dwarf or neutron star primary and a compact Helium-star/white dwarf/neutron star secondary that have been already discovered through electromagnetic radiation. This page collects an up-to-date sample of verification binaries based on recent re-analysis of [Kupfer et al. (2024)](https://arxiv.org/abs/2302.12719).
The sample includes 5 types of binaries:
* **Detached double white dwarfs (DWDs)** is a non-interacting binary composed of two white dwarf stars.
* **AM Canum Venaticorum (AM CVn) star** is an interacting binary in which both donor and accretor are white dwarf stars named after the first discovered AM Canum Venaticorum star.
* **Ultra-compact X-ray binary (UCXB)** is a type of X-ray binary with an accreting neutron star (or black hole; however no systems containing black holes have been unambiguously confirmed yet). Based on the orbit compactness argument, the donor star is either a white dwarf, a semi-degenerate dwarf or a helium star.
* **Hot subdwarfs (sdB)** is a compact Helium-star stripped of its Hydrogen outer layer with a white dwarf companion (neutron star or black hole companions are allowed theoretically, however non have been discovered yet).
* **Cataclismic variable (CV)**  is a type of binary star system that consists of a white dwarf and a non-degenerate secondary star,often a red dwarf. These systems are characterized by irregular and often dramatic changes in their brightness. The variability in their brightness is primarily due to the transfer of mass from the secondary star to the white dwarf through an accretion disk or direct impact, leading to occasional outbursts or more sustained periods of increased brightness.


- Version: 0.0
- SourceType: StellarBinaryWDWD
- DateCreation: 2025-12-15 15:16:52 UTC
- Owners: ["Thomas Kupfer", "Valeriya Korol"]
- Contributors: ["Stas Babak", "Antoine Petiteau"]
- Emails: ["thomas.kupfer@uni-hamburg.de", "korol@mpa-garching.mpg.de"]
- References: ["https://doi.org/10.48550/arXiv.2302.12719", "https://doi.org/10.1093/mnras/sty1545", "https://doi.org/10.1007/s41114-022-00041-y"]
- Website: https://gitlab.in2p3.fr/LISA/lisa-verification-binaries
- Waveform: XXX
- SkyCoordinateSystem: Equatorial
- NumberBinaries: 55
- LISA_EPOCH_TCB: 2035-01-01T00:00:00.000

## Conventions and notes
- Row alignment: index i across all datasets refers to the same binary/system.
- String columns: missing values may be stored as empty strings ('').
- Frames: 'SourceFrame' indicates rest-frame; 'SSBFrame' indicates observer-frame (Solar System Barycenter).
- Typical redshift relations (verify with your Metadata and units):
  - M_SSB = (1 + z) x M_source
  - f_SSB = f_source / (1 + z)
  - t_SSB = (1 + z) x t_source
- Always use the exact units from each dataset's 'unit' attribute before combining quantities.
