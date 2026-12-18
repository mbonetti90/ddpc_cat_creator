from astropy import units as u

SOURCE_TYPE = ["MBHB","EMRI","StellarBinaryBHBH","StellarBinaryWDWD","StellarBinaryNSNS","StellarBinaryBHNS","StellarBinaryNSWD"]
# TODO: maybe add to columns a dict for each entry with the unit and how missing column can be sampled
COLUMNS = {
    "MBHB":{
        "REQUIRED_COLUMNS": [
            "PrimaryMass",            
            "SecondaryMass",          
            "PrimarySpinParameter",
            "SecondarySpinParameter",            
            "PolarAnglePrimarySpin",
            "PolarAngleSecondarySpin",
            "OrbitalFrequency",       
            "LuminosityDistance"
        ],
        "OPTIONAL_COLUMNS": [
            "Redshift",
            "Eccentricity",
            "AzimuthalAnglePrimarySpin",
            "AzimuthalAngleSecondarySpin",
            "EclipticLongitude",      
            "EclipticLatitude",
            "InclinationAngle",
            "PolarisationAngle",
            "OrbitalPhaseAngle",
            "TimeCoalescence"
        ]
    },

    "EMRI":{
        "REQUIRED_COLUMNS": [
            "PrimaryMass",            
            "SecondaryMass",          
            "PrimarySpinParameter",          
            "PolarAnglePrimarySpin",
            "AzimuthalAnglePrimarySpin",
            "InclinationAngle",
            "SemiLatusRectum",       
            "LuminosityDistance",
            "Eccentricity"
        ],
        "OPTIONAL_COLUMNS": [
            "Redshift",
            "EclipticLongitude",      
            "EclipticLatitude",
            "TimeCoalescence"
        ]
    },

    "StellarBinaryBHBH":{
        "REQUIRED_COLUMNS": [
            "PrimaryMass",            
            "SecondaryMass",          
            "PrimarySpinParameter",
            "SecondarySpinParameter",            
            "PolarAnglePrimarySpin",
            "PolarAngleSecondarySpin",
            "OrbitalFrequency",       
            "LuminosityDistance"
        ],
        "OPTIONAL_COLUMNS": [
            "Redshift",
            "Eccentricity",
            "AzimuthalAnglePrimarySpin",
            "AzimuthalAngleSecondarySpin",
            "EclipticLongitude",      
            "EclipticLatitude",
            "InclinationAngle",
            "PolarisationAngle",
            "OrbitalPhaseAngle",
            "TimeCoalescence"
        ]
    },

    "StellarBinaryWDWD":{
        "REQUIRED_COLUMNS": [
            "PrimaryMass",            
            "SecondaryMass",          
            "OrbitalFrequency",       
            "LuminosityDistance"
        ],
        "OPTIONAL_COLUMNS": [
            "Redshift",
            "Eccentricity",
            "EclipticLongitude",      
            "EclipticLatitude",
            "InclinationAngle",
            "PolarisationAngle",
            "OrbitalPhaseAngle",
            "TimeCoalescence"
        ]
    },

    "StellarBinaryNSNS":{
        "REQUIRED_COLUMNS": [
            "PrimaryMass",            
            "SecondaryMass",          
            "OrbitalFrequency",       
            "LuminosityDistance"
        ],
        "OPTIONAL_COLUMNS": [
            "Redshift",
            "Eccentricity",
            "EclipticLongitude",      
            "EclipticLatitude",
            "InclinationAngle",
            "PolarisationAngle",
            "OrbitalPhaseAngle",
            "TimeCoalescence"
        ]
    },

    "StellarBinaryNSWD":{
        "REQUIRED_COLUMNS": [
            "PrimaryMass",            
            "SecondaryMass",          
            "OrbitalFrequency",       
            "LuminosityDistance"
        ],
        "OPTIONAL_COLUMNS": [
            "Redshift",
            "Eccentricity",
            "EclipticLongitude",      
            "EclipticLatitude",
            "InclinationAngle",
            "PolarisationAngle",
            "OrbitalPhaseAngle",
            "TimeCoalescence"
        ]
    },

    "StellarBinaryBHNS":{
        "REQUIRED_COLUMNS": [
            "PrimaryMass",            
            "SecondaryMass",          
            "PrimarySpinParameter",
            "PolarAnglePrimarySpin",
            "OrbitalFrequency",       
            "LuminosityDistance"
        ],
        "OPTIONAL_COLUMNS": [
            "Redshift",
            "Eccentricity",
            "AzimuthalAnglePrimarySpin",
            "EclipticLongitude",      
            "EclipticLatitude",
            "InclinationAngle",
            "PolarisationAngle",
            "OrbitalPhaseAngle",
            "TimeCoalescence"
        ]
    },

}

HEADER = [
    'NumberBinaries',
    'Version',
    'Date',
    'Owners',
    'Contributors',
    'Emails',
    'References',
    'Website',
    'Description'
]

UNITS = {
    "PrimaryMass": u.Unit("Msun"),            
    "SecondaryMass": u.Unit("Msun"),          
    "PrimarySpinParameter": u.Unit(""),
    "SecondarySpinParameter": u.Unit(""),            
    "PolarAnglePrimarySpin": u.Unit("rad"),
    "AzimuthalAnglePrimarySpin": u.Unit("rad"),
    "PolarAngleSecondarySpin": u.Unit("rad"),
    "AzimuthalAngleSecondarySpin": u.Unit("rad"),
    "OrbitalFrequency": u.Unit("Hz"), 
    "Eccentricity": u.Unit(""),
    "OrbitalFrequencyDerivative": u.Unit("Hz^2"),          
    "LuminosityDistance": u.Unit("Mpc"),  
    "Redshift": u.Unit(""),     
    "EclipticLongitude": u.Unit("rad"),      
    "EclipticLatitude": u.Unit("rad"),
    "InclinationAngle": u.Unit("rad"),
    "PolarisationAngle": u.Unit("rad"),
    "OrbitalPhaseAngle": u.Unit("rad"),
    "TimeCoalescence": u.Unit("s")
}