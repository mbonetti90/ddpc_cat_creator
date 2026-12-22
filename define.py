import numpy as np
from astropy import units as u

# array containing the supported source types
SOURCE_TYPE = [
    "MBHB",
    "EMRI",
    "StellarBinaryBHBH",
    "StellarBinaryWDWD",
    "StellarBinaryNSNS",
    "StellarBinaryBHNS",
    "StellarBinaryNSWD"
]

# array with the metadata entries. Used to provide information and document data content
METADATA = [
    'CommonDatasetName',
    'Version',
    'SourceType',
    'DateCreation',
    'DateUpdate',
    'Owners',
    'Contributors',
    'Emails',
    'References',
    'Website',
    'Waveform',
    'SkyCoordinateSystem',
    'HubbleFlow',
    'Description',
    'NumberBinaries',
    'RandomSeed',
    'NumberChunks',
    'RowsPerChunk',
    'ChunkIndex',
    'LISA_EPOCH_TCB',
]

# Reproducibility of the randomly sampled columns (filled in by the code, not by the user):
#   RandomSeed:   the seed used (process_catalog randomstate / CLI --randomstate). Each sampled column has
#                 its own generator, derived from the seed, the chunk index and the column name (see
#                 func.column_generator): its values do not depend on the other columns.
#   NumberChunks: number of chunks the catalogue was made in: 1 for a catalogue made in one pass
#                 (randomstate=seed), K for K chunks joined by merge_hdf5.
#   RowsPerChunk: rows of every chunk except the last, which may have fewer (N_per_chunk in the notebooks);
#                 the number of rows for a catalogue made in one pass.
#   ChunkIndex:   only in a single chunk, made with randomstate=(seed, chunk), chunk = 0, 1, ..., K-1;
#                 merge_hdf5 checks that the chunks are 0..K-1 in order, with the same RandomSeed and
#                 RowsPerChunk rows each (the last may have fewer), and replaces ChunkIndex with
#                 NumberChunks = K and RowsPerChunk.
# A catalogue is reproduced by splitting the same input rows, in the same order, into chunks of RowsPerChunk
# rows and running chunk k = 0, ..., NumberChunks-1 with randomstate=(RandomSeed, k)
# (randomstate=RandomSeed on the whole input when NumberChunks = 1).


# nested dictionary specifying the columns for each kind of supported sources.
# Optional columns with a "sampling" entry are drawn at random when missing:
#   "uniform":     value ~ U(range)
#   "cos_uniform": value = arccos(U(range)), for polar angles in [0, pi] (isotropic orientation)
#   "sin_uniform": value = arcsin(U(range)), for latitudes in [-pi/2, pi/2] (isotropic sky position)
COLUMNS = {
    "MBHB":{
        "REQUIRED_COLUMNS": {
            "PrimaryMassSourceFrame":{"unit":u.Unit("Msun")},            
            "SecondaryMassSourceFrame":{"unit":u.Unit("Msun")},
            "PrimarySpinParameter":{"unit":u.Unit("")},
            "SecondarySpinParameter":{"unit":u.Unit("")},
            "OrbitalFrequencySourceFrame":{"unit":u.Unit("Hz")},       
            "LuminosityDistance":{"unit":u.Unit("Mpc")},
        },
        "OPTIONAL_COLUMNS": {
            "ChirpMassSSBFrame":{"unit":u.Unit("Msun")}, 
            "TotalMassSSBFrame":{"unit":u.Unit("Msun")}, 
            "PrimaryMassSSBFrame":{"unit":u.Unit("Msun")},            
            "SecondaryMassSSBFrame":{"unit":u.Unit("Msun")},
            "MassRatio":{"unit":u.Unit("")},
            "MassRatioBig":{"unit":u.Unit("")},
            "OrbitalFrequencySSBFrame":{"unit":u.Unit("Hz")},
            "OrbitalFrequencyDerivativeSourceFrame":{"unit":u.Unit("Hz^2")},    
            "GW22FrequencySourceFrame":{"unit":u.Unit("Hz")}, 
            "GW22FrequencySSBFrame":{"unit":u.Unit("Hz")}, 
            "Redshift":{"unit":u.Unit("")},
            "Eccentricity":{"unit":u.Unit("")},
            "PolarAnglePrimarySpin":{"unit":u.Unit("rad")},
            "PolarAngleSecondarySpin":{"unit":u.Unit("rad")},
            "AzimuthalAnglePrimarySpin":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "AzimuthalAngleSecondarySpin":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "PrimarySpinCompX":{"unit":u.Unit("")},
            "PrimarySpinCompY":{"unit":u.Unit("")},
            "PrimarySpinCompZ":{"unit":u.Unit("")},
            "SecondarySpinCompX":{"unit":u.Unit("")},
            "SecondarySpinCompY":{"unit":u.Unit("")},
            "SecondarySpinCompZ":{"unit":u.Unit("")},
            "PhaseReferenceSourceFrame":{"unit":u.Unit("rad")},
            "EclipticLongitude":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "EclipticLatitude":{"unit":u.Unit("rad"),"sampling":"sin_uniform","range":[-1,1]},
            "RightAscension":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "Declination":{"unit":u.Unit("rad"),"sampling":"sin_uniform","range":[-1,1]},
            "InclinationAngle":{"unit":u.Unit("rad"),"sampling":"cos_uniform","range":[-1,1]},
            "PolarisationAngle":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,np.pi]},
            "MeanAnomaly":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "OrbitalPhase":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "TimeCoalescenceSSBFrame":{"unit":u.Unit("s")},
            "TimeCoalescenceSourceFrame":{"unit":u.Unit("s")},
            "TimeCoalescencePetersSSBFrame":{"unit":u.Unit("s")},
            "TimeCoalescencePetersSourceFrame":{"unit":u.Unit("s")},
            "TimeCoalescencePhenomTPHMSSBFrame":{"unit":u.Unit("s")},
            "TimeCoalescenceSEOBNRv5PHMSSBFrame":{"unit":u.Unit("s")},
            "EstimatedSNR":{"unit":u.Unit("")},
            "TimeReferenceSSBFrame":{"unit":u.Unit("s")},
            "ID":{"unit":u.Unit("")},
            "PopulationFlag":{"unit":u.Unit("")},
        }
    },

    "EMRI":{
        "REQUIRED_COLUMNS": {
            "PrimaryMassSourceFrame":{"unit":u.Unit("Msun")},            
            "SecondaryMassSourceFrame":{"unit":u.Unit("Msun")},          
            "PrimarySpinParameter":{"unit":u.Unit("")},          
            "InclinationAngle":{"unit":u.Unit("rad")},
            "SemiLatusRectum":{"unit":u.Unit("")},       
            "LuminosityDistance":{"unit":u.Unit("Mpc")},
            "Eccentricity":{"unit":u.Unit("")},
        },
        "OPTIONAL_COLUMNS": {
            "ChirpMassSSBFrame":{"unit":u.Unit("Msun")}, 
            "TotalMassSSBFrame":{"unit":u.Unit("Msun")}, 
            "PrimaryMassSSBFrame":{"unit":u.Unit("Msun")},            
            "SecondaryMassSSBFrame":{"unit":u.Unit("Msun")},
            "MassRatio":{"unit":u.Unit("")}, 
            "MassRatioBig":{"unit":u.Unit("")},
            "Redshift":{"unit":u.Unit("")},
            "RadialPhase":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "AzimuthalPhase":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "PolarPhase":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "PolarAnglePrimarySpin":{"unit":u.Unit("rad"),"sampling":"cos_uniform","range":[-1,1]},
            "AzimuthalAnglePrimarySpin":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "EclipticLongitude":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "EclipticLatitude":{"unit":u.Unit("rad"),"sampling":"sin_uniform","range":[-1,1]},
            "RightAscension":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "Declination":{"unit":u.Unit("rad"),"sampling":"sin_uniform","range":[-1,1]},
            "TimeCoalescenceSSBFrame":{"unit":u.Unit("s")},
            "TimeCoalescenceSourceFrame":{"unit":u.Unit("s")},
            "TimeCoalescencePetersSSBFrame":{"unit":u.Unit("s")},
            "TimeCoalescencePetersSourceFrame":{"unit":u.Unit("s")},
            "EstimatedSNR":{"unit":u.Unit("")},
            "TimeReferenceSSBFrame":{"unit":u.Unit("s")},
            "ID":{"unit":u.Unit("")},
            "PopulationFlag":{"unit":u.Unit("")},
        }
    },

    "StellarBinaryBHBH":{
        "REQUIRED_COLUMNS": {
            "PrimaryMassSourceFrame":{"unit":u.Unit("Msun")},            
            "SecondaryMassSourceFrame":{"unit":u.Unit("Msun")},
            "PrimarySpinParameter":{"unit":u.Unit("")},
            "SecondarySpinParameter":{"unit":u.Unit("")},
            "OrbitalFrequencySourceFrame":{"unit":u.Unit("Hz")},       
            "LuminosityDistance":{"unit":u.Unit("Mpc")},
        },
        "OPTIONAL_COLUMNS": {
            "ChirpMassSSBFrame":{"unit":u.Unit("Msun")}, 
            "TotalMassSSBFrame":{"unit":u.Unit("Msun")}, 
            "PrimaryMassSSBFrame":{"unit":u.Unit("Msun")},            
            "SecondaryMassSSBFrame":{"unit":u.Unit("Msun")},
            "MassRatio":{"unit":u.Unit("")},
            "MassRatioBig":{"unit":u.Unit("")},
            "GW22FrequencySourceFrame":{"unit":u.Unit("Hz")},
            "GW22FrequencySSBFrame":{"unit":u.Unit("Hz")},
            "OrbitalFrequencySSBFrame":{"unit":u.Unit("Hz")},
            "Redshift":{"unit":u.Unit("")},
            "Eccentricity":{"unit":u.Unit("")},
            "PolarAnglePrimarySpin":{"unit":u.Unit("rad")},
            "PolarAngleSecondarySpin":{"unit":u.Unit("rad")},
            "AzimuthalAnglePrimarySpin":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "AzimuthalAngleSecondarySpin":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "PrimarySpinCompX":{"unit":u.Unit("")},
            "PrimarySpinCompY":{"unit":u.Unit("")},
            "PrimarySpinCompZ":{"unit":u.Unit("")},
            "SecondarySpinCompX":{"unit":u.Unit("")},
            "SecondarySpinCompY":{"unit":u.Unit("")},
            "SecondarySpinCompZ":{"unit":u.Unit("")},
            "EclipticLongitude":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "EclipticLatitude":{"unit":u.Unit("rad"),"sampling":"sin_uniform","range":[-1,1]},
            "RightAscension":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "Declination":{"unit":u.Unit("rad"),"sampling":"sin_uniform","range":[-1,1]},
            "GalactocentricX":{"unit":u.Unit("kpc")},
            "GalactocentricY":{"unit":u.Unit("kpc")},
            "GalactocentricZ":{"unit":u.Unit("kpc")},
            "InclinationAngle":{"unit":u.Unit("rad"),"sampling":"cos_uniform","range":[-1,1]},
            "PolarisationAngle":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,np.pi]},
            "MeanAnomaly":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "OrbitalPhase":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "TimeCoalescenceSSBFrame":{"unit":u.Unit("s")},
            "TimeCoalescenceSourceFrame":{"unit":u.Unit("s")},
            "TimeCoalescencePetersSSBFrame":{"unit":u.Unit("s")},
            "TimeCoalescencePetersSourceFrame":{"unit":u.Unit("s")},
            "EstimatedSNR":{"unit":u.Unit("")},
            "TimeReferenceSSBFrame":{"unit":u.Unit("s")},
            "ID":{"unit":u.Unit("")},
            "PopulationFlag":{"unit":u.Unit("")},
        }
    },

    "StellarBinaryBHNS":{
        "REQUIRED_COLUMNS": {
            "PrimaryMassSourceFrame":{"unit":u.Unit("Msun")},            
            "SecondaryMassSourceFrame":{"unit":u.Unit("Msun")},
            "PrimarySpinParameter":{"unit":u.Unit("")},
            "OrbitalFrequencySourceFrame":{"unit":u.Unit("Hz")},       
            "LuminosityDistance":{"unit":u.Unit("Mpc")},
        },
        "OPTIONAL_COLUMNS": {
            "ChirpMassSSBFrame":{"unit":u.Unit("Msun")}, 
            "TotalMassSSBFrame":{"unit":u.Unit("Msun")}, 
            "PrimaryMassSSBFrame":{"unit":u.Unit("Msun")},            
            "SecondaryMassSSBFrame":{"unit":u.Unit("Msun")},
            "MassRatio":{"unit":u.Unit("")},
            "MassRatioBig":{"unit":u.Unit("")},
            "GW22FrequencySourceFrame":{"unit":u.Unit("Hz")},
            "GW22FrequencySSBFrame":{"unit":u.Unit("Hz")},
            "OrbitalFrequencySSBFrame":{"unit":u.Unit("Hz")},
            "Redshift":{"unit":u.Unit("")},
            "Eccentricity":{"unit":u.Unit("")},
            "PolarAnglePrimarySpin":{"unit":u.Unit("rad")},
            "AzimuthalAnglePrimarySpin":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "PrimarySpinCompX":{"unit":u.Unit("")},
            "PrimarySpinCompY":{"unit":u.Unit("")},
            "PrimarySpinCompZ":{"unit":u.Unit("")},
            "EclipticLongitude":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "EclipticLatitude":{"unit":u.Unit("rad"),"sampling":"sin_uniform","range":[-1,1]},
            "RightAscension":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "Declination":{"unit":u.Unit("rad"),"sampling":"sin_uniform","range":[-1,1]},
            "GalactocentricX":{"unit":u.Unit("kpc")},
            "GalactocentricY":{"unit":u.Unit("kpc")},
            "GalactocentricZ":{"unit":u.Unit("kpc")},
            "InclinationAngle":{"unit":u.Unit("rad"),"sampling":"cos_uniform","range":[-1,1]},
            "PolarisationAngle":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,np.pi]},
            "MeanAnomaly":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "OrbitalPhase":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "TimeCoalescenceSSBFrame":{"unit":u.Unit("s")},
            "TimeCoalescenceSourceFrame":{"unit":u.Unit("s")},
            "TimeCoalescencePetersSSBFrame":{"unit":u.Unit("s")},
            "TimeCoalescencePetersSourceFrame":{"unit":u.Unit("s")},
            "EstimatedSNR":{"unit":u.Unit("")},
            "TimeReferenceSSBFrame":{"unit":u.Unit("s")},
            "ID":{"unit":u.Unit("")},
            "PopulationFlag":{"unit":u.Unit("")},
        }
    },

    "StellarBinaryNSWD":{
        "REQUIRED_COLUMNS": {
            "PrimaryMassSourceFrame":{"unit":u.Unit("Msun")},            
            "SecondaryMassSourceFrame":{"unit":u.Unit("Msun")},
            "OrbitalFrequencySourceFrame":{"unit":u.Unit("Hz")},       
            "LuminosityDistance":{"unit":u.Unit("Mpc")},
        },
        "OPTIONAL_COLUMNS": {
            "ChirpMassSSBFrame":{"unit":u.Unit("Msun")}, 
            "TotalMassSSBFrame":{"unit":u.Unit("Msun")}, 
            "PrimaryMassSSBFrame":{"unit":u.Unit("Msun")},            
            "SecondaryMassSSBFrame":{"unit":u.Unit("Msun")},
            "MassRatio":{"unit":u.Unit("")},
            "MassRatioBig":{"unit":u.Unit("")},
            "GW22FrequencySourceFrame":{"unit":u.Unit("Hz")},
            "GW22FrequencySSBFrame":{"unit":u.Unit("Hz")},
            "OrbitalFrequencySSBFrame":{"unit":u.Unit("Hz")},
            "Redshift":{"unit":u.Unit("")},
            "Eccentricity":{"unit":u.Unit("")},
            "EclipticLongitude":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "EclipticLatitude":{"unit":u.Unit("rad"),"sampling":"sin_uniform","range":[-1,1]},
            "RightAscension":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "Declination":{"unit":u.Unit("rad"),"sampling":"sin_uniform","range":[-1,1]},
            "GalactocentricX":{"unit":u.Unit("kpc")},
            "GalactocentricY":{"unit":u.Unit("kpc")},
            "GalactocentricZ":{"unit":u.Unit("kpc")},
            "InclinationAngle":{"unit":u.Unit("rad"),"sampling":"cos_uniform","range":[-1,1]},
            "PolarisationAngle":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,np.pi]},
            "MeanAnomaly":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "OrbitalPhase":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "TimeCoalescenceSSBFrame":{"unit":u.Unit("s")},
            "TimeCoalescenceSourceFrame":{"unit":u.Unit("s")},
            "TimeCoalescencePetersSSBFrame":{"unit":u.Unit("s")},
            "TimeCoalescencePetersSourceFrame":{"unit":u.Unit("s")},
            "EstimatedSNR":{"unit":u.Unit("")},
            "TimeReferenceSSBFrame":{"unit":u.Unit("s")},
            "ID":{"unit":u.Unit("")},
            "PopulationFlag":{"unit":u.Unit("")},
        }
    },

    "StellarBinaryNSNS":{
        "REQUIRED_COLUMNS": {
            "PrimaryMassSourceFrame":{"unit":u.Unit("Msun")},            
            "SecondaryMassSourceFrame":{"unit":u.Unit("Msun")},
            "OrbitalFrequencySourceFrame":{"unit":u.Unit("Hz")},       
            "LuminosityDistance":{"unit":u.Unit("Mpc")},
        },
        "OPTIONAL_COLUMNS": {
            "ChirpMassSSBFrame":{"unit":u.Unit("Msun")}, 
            "TotalMassSSBFrame":{"unit":u.Unit("Msun")}, 
            "PrimaryMassSSBFrame":{"unit":u.Unit("Msun")},            
            "SecondaryMassSSBFrame":{"unit":u.Unit("Msun")},
            "MassRatio":{"unit":u.Unit("")},
            "MassRatioBig":{"unit":u.Unit("")},
            "GW22FrequencySourceFrame":{"unit":u.Unit("Hz")},
            "GW22FrequencySSBFrame":{"unit":u.Unit("Hz")},
            "OrbitalFrequencySSBFrame":{"unit":u.Unit("Hz")},
            "Redshift":{"unit":u.Unit("")},
            "Eccentricity":{"unit":u.Unit("")},
            "EclipticLongitude":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "EclipticLatitude":{"unit":u.Unit("rad"),"sampling":"sin_uniform","range":[-1,1]},
            "RightAscension":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "Declination":{"unit":u.Unit("rad"),"sampling":"sin_uniform","range":[-1,1]},
            "GalactocentricX":{"unit":u.Unit("kpc")},
            "GalactocentricY":{"unit":u.Unit("kpc")},
            "GalactocentricZ":{"unit":u.Unit("kpc")},
            "InclinationAngle":{"unit":u.Unit("rad"),"sampling":"cos_uniform","range":[-1,1]},
            "PolarisationAngle":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,np.pi]},
            "MeanAnomaly":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "OrbitalPhase":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "TimeCoalescenceSSBFrame":{"unit":u.Unit("s")},
            "TimeCoalescenceSourceFrame":{"unit":u.Unit("s")},
            "TimeCoalescencePetersSSBFrame":{"unit":u.Unit("s")},
            "TimeCoalescencePetersSourceFrame":{"unit":u.Unit("s")},
            "EstimatedSNR":{"unit":u.Unit("")},
            "TimeReferenceSSBFrame":{"unit":u.Unit("s")},
            "ID":{"unit":u.Unit("")},
            "PopulationFlag":{"unit":u.Unit("")},
        }
    },

    "StellarBinaryWDWD":{
        "REQUIRED_COLUMNS": {
            "GW22FrequencySourceFrame":{"unit":u.Unit("Hz")}, 
            "GW22FrequencyDerivativeSourceFrame":{"unit":u.Unit("Hz^2")}, 
        },
        "OPTIONAL_COLUMNS": {
            "Amplitude":{"unit":u.Unit("")}, 
            "ChirpMassSSBFrame":{"unit":u.Unit("Msun")}, 
            "TotalMassSSBFrame":{"unit":u.Unit("Msun")}, 
            "MassRatio":{"unit":u.Unit("")},
            "MassRatioBig":{"unit":u.Unit("")},
            "GW22FrequencySSBFrame":{"unit":u.Unit("Hz")},
            "OrbitalFrequencySourceFrame":{"unit":u.Unit("Hz")},
            "OrbitalFrequencyDerivativeSourceFrame":{"unit":u.Unit("Hz^2")}, 
            "OrbitalFrequencySSBFrame":{"unit":u.Unit("Hz")},
            "OrbitalFrequencyDerivativeSSBFrame":{"unit":u.Unit("Hz^2")},  
            "PrimaryMassSourceFrame":{"unit":u.Unit("Msun")},            
            "SecondaryMassSourceFrame":{"unit":u.Unit("Msun")},
            "PrimaryMassSSBFrame":{"unit":u.Unit("Msun")},            
            "SecondaryMassSSBFrame":{"unit":u.Unit("Msun")},
            "LuminosityDistance":{"unit":u.Unit("Mpc")},
            "Redshift":{"unit":u.Unit("")},
            "Eccentricity":{"unit":u.Unit("")},
            "EclipticLongitude":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "EclipticLatitude":{"unit":u.Unit("rad"),"sampling":"sin_uniform","range":[-1,1]},
            "RightAscension":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "Declination":{"unit":u.Unit("rad"),"sampling":"sin_uniform","range":[-1,1]},
            "GalactocentricX":{"unit":u.Unit("kpc")},
            "GalactocentricY":{"unit":u.Unit("kpc")},
            "GalactocentricZ":{"unit":u.Unit("kpc")},
            "InclinationAngle":{"unit":u.Unit("rad"),"sampling":"cos_uniform","range":[-1,1]},
            "PolarisationAngle":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,np.pi]},
            "MeanAnomaly":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "OrbitalPhase":{"unit":u.Unit("rad"),"sampling":"uniform","range":[0,2*np.pi]},
            "TimeCoalescenceSSBFrame":{"unit":u.Unit("s")},
            "TimeCoalescenceSourceFrame":{"unit":u.Unit("s")},
            "TimeCoalescencePetersSSBFrame":{"unit":u.Unit("s")},
            "TimeCoalescencePetersSourceFrame":{"unit":u.Unit("s")},
            "EstimatedSNR":{"unit":u.Unit("")},
            "TimeReferenceSSBFrame":{"unit":u.Unit("s")},
            "ID":{"unit":u.Unit("")},
            "PopulationFlag":{"unit":u.Unit("")},
        }
    },
} 



# ---------------------------------------------------------------------------------------------------
# Allowed values of every column (in the units above), used to validate the input and the output.
# (low, high, low_open, high_open): low_open/high_open = True excludes the bound itself.
# Angles outside their range are rejected (they are not wrapped).
# ---------------------------------------------------------------------------------------------------
_POSITIVE = (0.0, np.inf, True, True)        # > 0
_NON_NEGATIVE = (0.0, np.inf, False, True)   # >= 0
_ANY = (-np.inf, np.inf, True, True)
_UNIT_INTERVAL = (0.0, 1.0, False, False)    # [0, 1]
_SIGNED_UNIT = (-1.0, 1.0, False, False)     # [-1, 1]
_POLAR = (0.0, np.pi, False, False)          # [0, pi]
_FULL_ANGLE = (0.0, 2 * np.pi, False, False) # [0, 2 pi]
_LATITUDE = (-np.pi / 2, np.pi / 2, False, False)

BOUNDS = {
    # masses and mass ratios (MassRatio = m2/m1 and MassRatioBig = m1/m2 are made <= 1 and >= 1 in the output)
    **{f"{body}Mass{frame}Frame": _POSITIVE for body in ("Primary", "Secondary") for frame in ("Source", "SSB")},
    "ChirpMassSSBFrame": _POSITIVE,
    "TotalMassSSBFrame": _POSITIVE,
    "MassRatio": _POSITIVE,
    "MassRatioBig": _POSITIVE,
    # spins: magnitude in [0, 1], components in [-1, 1] (and |S| <= 1)
    "PrimarySpinParameter": _UNIT_INTERVAL,
    "SecondarySpinParameter": _UNIT_INTERVAL,
    **{f"{body}SpinComp{x}": _SIGNED_UNIT for body in ("Primary", "Secondary") for x in "XYZ"},
    "PolarAnglePrimarySpin": _POLAR,
    "PolarAngleSecondarySpin": _POLAR,
    "AzimuthalAnglePrimarySpin": _FULL_ANGLE,
    "AzimuthalAngleSecondarySpin": _FULL_ANGLE,
    # orbit
    "Eccentricity": (0.0, 1.0, False, True),  # [0, 1)
    "SemiLatusRectum": _POSITIVE,
    **{f"{kind}Frequency{frame}Frame": _POSITIVE for kind in ("Orbital", "GW22") for frame in ("Source", "SSB")},
    **{f"{kind}FrequencyDerivative{frame}Frame": _ANY for kind in ("Orbital", "GW22") for frame in ("Source", "SSB")},
    # distance
    "Redshift": _NON_NEGATIVE,
    "LuminosityDistance": _POSITIVE,
    "GalactocentricX": _ANY,
    "GalactocentricY": _ANY,
    "GalactocentricZ": _ANY,
    # angles
    "RightAscension": _FULL_ANGLE,
    "EclipticLongitude": _FULL_ANGLE,
    "Declination": _LATITUDE,
    "EclipticLatitude": _LATITUDE,
    "InclinationAngle": _POLAR,
    "PolarisationAngle": _POLAR,
    "MeanAnomaly": _FULL_ANGLE,
    "OrbitalPhase": _FULL_ANGLE,
    "PhaseReferenceSourceFrame": _FULL_ANGLE,
    "RadialPhase": _FULL_ANGLE,
    "AzimuthalPhase": _FULL_ANGLE,
    "PolarPhase": _FULL_ANGLE,
    # signal and times
    "Amplitude": _POSITIVE,
    "EstimatedSNR": _NON_NEGATIVE,
    "TimeCoalescencePetersSSBFrame": _POSITIVE,
    "TimeCoalescencePetersSourceFrame": _POSITIVE,
    "TimeCoalescenceSSBFrame": _ANY,
    "TimeCoalescenceSourceFrame": _ANY,
    "TimeCoalescencePhenomTPHMSSBFrame": _ANY,
    "TimeCoalescenceSEOBNRv5PHMSSBFrame": _ANY,
    "TimeReferenceSSBFrame": _ANY,
}

# columns that may contain text (all the others must be numeric); IDs must be unique
TEXT_COLUMNS = {"ID", "PopulationFlag"}

# Redundant input columns must agree (e.g. OrbitalFrequencySSBFrame*(1+z) and OrbitalFrequencySourceFrame,
# GW22 = 2 x orbital frequency for circular orbits, ChirpMassSSBFrame and the masses, ...):
CONSISTENCY_RTOL = 1e-5        # relative tolerance
SPIN_ATOL = 1e-5               # absolute tolerance on spin magnitudes and components
ANGLE_ATOL = 1e-5              # rad: sky positions given in two systems, phases of circular orbits
# Redshift and LuminosityDistance given together (HubbleFlow = yes) are compared with the Planck15 cosmology;
# the tolerance is loose so that catalogues built with another cosmology are accepted (e.g. H0 = 67 vs 73 km/s/Mpc
# changes the distance by 9%), while gross errors (swapped columns, Gpc vs Mpc, wrong redshift) are caught:
COSMOLOGY_RTOL = 1e-1          # on the luminosity distance

# Metadata 'HubbleFlow' (required): are the sources of the catalogue carried by the expansion of the Universe?
#   yes / true  -> cosmological sources (e.g. MBHB, EMRI, extragalactic stellar-mass binaries):
#                  Redshift > 0 (given, or from LuminosityDistance with Planck15). Source-frame and SSB-frame
#                  quantities differ by powers of (1 + Redshift): f_SSB = f_src / (1+z), m_SSB = m_src (1+z),
#                  t_SSB = t_src (1+z).
#   no / false  -> local sources, not in the Hubble flow (Milky Way, LMC, Andromeda, Local Group): no cosmological
#                  redshift, Redshift = 0 (written by the code if not given), source frame = SSB frame;
#                  LuminosityDistance is the actual distance and is never converted from/to a redshift.
# The value is stored as 'yes' or 'no'.
HUBBLE_FLOW_VALUES = {"yes": True, "true": True, "no": False, "false": False}
# Sanity threshold (Mpc): a warning is given for local sources farther than this, and for cosmological
# sources closer than this (e.g. a galactic catalogue with HubbleFlow = yes).
LOCAL_DISTANCE_MPC = 5.0
