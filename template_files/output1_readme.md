# output1.hdf5 — HDF5 Catalog README

_Auto-generated from catalog_maker.py on 2025-11-04 20:39:22 UTC_

## Overview
- Top-level groups: Binaries (per-row datasets), Metadata (file/catalog metadata)
- Number of entries (rows): 5
- Each dataset in Binaries may carry a 'unit' attribute. Always read it.

## Quick start
```python
import h5py
import pandas as pd

path = template_files/output1.hdf5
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
│   ├── ChirpMassSSBFrame
│   ├── Declination
│   ├── Eccentricity
│   ├── EstimatedSNR
│   ├── InclinationAngle
│   ├── LuminosityDistance
│   ├── MassRatio
│   ├── OrbitalFrequencyDerivativeSourceFrame
│   ├── OrbitalFrequencySourceFrame
│   ├── OrbitalFrequencySSBFrame
│   ├── PolarisationAngle
│   ├── PrimaryMassSourceFrame
│   ├── PrimarySpinCompX
│   ├── PrimarySpinCompY
│   ├── PrimarySpinCompZ
│   ├── PrimarySpinParameter
│   ├── Redshift
│   ├── RightAscension
│   ├── SecondaryMassSourceFrame
│   ├── SecondarySpinCompX
│   ├── SecondarySpinCompY
│   ├── SecondarySpinCompZ
│   ├── SecondarySpinParameter
│   ├── TimeCoalescencePetersSSBFrame
│   ├── TimeCoalescenceSourceFrame
│   ├── TimeCoalescenceSSBFrame
│   ├── TimeReferenceSSBFrame
│   ├── TotalMassSSBFrame
│   ├── TrueAnomaly
└── Metadata
```

## Binaries datasets
Name | dtype | shape | unit
--- | --- | --- | ---
ChirpMassSSBFrame | float64 | 5 | solMass
Declination | float64 | 5 | rad
Eccentricity | float64 | 5 | 
EstimatedSNR | float64 | 5 | 
InclinationAngle | float64 | 5 | rad
LuminosityDistance | float64 | 5 | Mpc
MassRatio | float64 | 5 | 
OrbitalFrequencyDerivativeSourceFrame | float64 | 5 | Hz2
OrbitalFrequencySourceFrame | float64 | 5 | Hz
OrbitalFrequencySSBFrame | float64 | 5 | Hz
PolarisationAngle | float64 | 5 | rad
PrimaryMassSourceFrame | float64 | 5 | solMass
PrimarySpinCompX | float64 | 5 | 
PrimarySpinCompY | float64 | 5 | 
PrimarySpinCompZ | float64 | 5 | 
PrimarySpinParameter | float64 | 5 | 
Redshift | float64 | 5 | None
RightAscension | float64 | 5 | rad
SecondaryMassSourceFrame | float64 | 5 | solMass
SecondarySpinCompX | float64 | 5 | 
SecondarySpinCompY | float64 | 5 | 
SecondarySpinCompZ | float64 | 5 | 
SecondarySpinParameter | float64 | 5 | 
TimeCoalescencePetersSSBFrame | float64 | 5 | s
TimeCoalescenceSourceFrame | float64 | 5 | s
TimeCoalescenceSSBFrame | float64 | 5 | s
TimeReferenceSSBFrame | float64 | 5 | s
TotalMassSSBFrame | float64 | 5 | solMass
TrueAnomaly | float64 | 5 | rad

## Metadata

### Description
Info about content, please provide information. Put this field into **double quotes**, since it can span multiple lines.

- Version: 0.0
- SourceType: MBHB
- DateCreation: 2025-11-04:20-34-42
- DateUpdate: 2025-11-04:20-39-22
- Owners: ["Person1", "Person2"]
- Contributors: ["Person3", "Person4"]
- Emails: ["Person1@mail.com", "Person2@mail.com"]
- References: ["DOI1", "DOI2"]
- Website: www.random.com
- Waveform: TPHM
- SkyCoordinateSystem: Equatorial
- NumberBinaries: 5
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
