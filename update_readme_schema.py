#!/usr/bin/env python3
"""
Regenerate the "Dataset Columns Specification" section of README.md from define.py,
so that the documentation cannot drift from the schema used by the code.

Usage:
    python update_readme_schema.py          # rewrite README.md
    python update_readme_schema.py --check  # exit with error if README.md is out of date
"""
import os
import sys

import numpy as np

import define as d

README = os.path.join(os.path.dirname(os.path.abspath(__file__)), "README.md")
MARKER = "# Dataset Columns Specification"

INTRO = """# Dataset Columns Specification

<!-- This section is generated from define.py by update_readme_schema.py: do not edit it by hand. -->

Below you can find the required and optional columns for different source types in the dataset.
Each column is associated with a physical **unit**, and can be a required column or an optional column.
In this second case, if a dataset for a certain quantity is not provided and a **sampling method** and a **range** are defined, the values are drawn randomly:
- `uniform`: value drawn uniformly in the range;
- `cos_uniform`: value = arccos(x), x uniform in the range: polar angles in [0, π] of an isotropic orientation (e.g. `InclinationAngle`);
- `sin_uniform`: value = arcsin(x), x uniform in the range: latitudes in [-π/2, π/2] of an isotropic sky position (e.g. `Declination`).

`allowed` is the range of valid values (`define.BOUNDS`): input values outside it (in the unit of the column, after unit conversion) raise an error. Angles are not wrapped: e.g. longitudes in [-π, π] must be converted to [0, 2π] before.

Note on sky coordinates: both Ecliptic (Mean) and Equatorial coordinates are supported. You can provide either one of them, and the missing one will be computed automatically from the one provided. Ecliptic coordinates (unless otherwise specified) are referred to the Mean Ecliptic of J2000.0 by default (see https://docs.astropy.org/en/stable/api/astropy.coordinates.BarycentricMeanEcliptic.html#astropy.coordinates.BarycentricMeanEcliptic).
"""

TITLES = {
    "MBHB": "MBHB (Massive Black Hole Binary)",
    "EMRI": "EMRI (Extreme mass-ratio inspirals)",
}


def _fmt_number(x):
    for value, label in ((np.pi, "π"), (2 * np.pi, "2π"), (np.pi / 2, "π/2"), (-np.pi / 2, "-π/2")):
        if np.isclose(x, value):
            return label
    return f"{x:g}"


def _fmt_unit(unit):
    s = str(unit).replace("solMass", "Msun").replace("Hz2", "Hz²")
    return s if s else "–"


def _fmt_bounds(name):
    if name not in d.BOUNDS:
        return None
    lo, hi, lo_open, hi_open = d.BOUNDS[name]
    if np.isinf(lo) and np.isinf(hi):
        return None
    fmt = lambda x: ("-∞" if x < 0 else "∞") if np.isinf(x) else _fmt_number(x)
    return f"allowed: {'(' if lo_open else '['}{fmt(lo)}, {fmt(hi)}{')' if hi_open else ']'}"


def _line(name, spec):
    parts = [f"unit: {_fmt_unit(spec['unit'])}"]
    if _fmt_bounds(name):
        parts.append(_fmt_bounds(name))
    if "sampling" in spec:
        lo, hi = spec["range"]
        parts.append(f"sampling: {spec['sampling']}, range: [{_fmt_number(lo)}, {_fmt_number(hi)}]")
    return f"- `{name}` ({', '.join(parts)})  "


def schema_markdown() -> str:
    out = [INTRO]
    for source_type, groups in d.COLUMNS.items():
        out.append(f"## {TITLES.get(source_type, source_type)}\n")
        out.append("**Required Columns**")
        out += [_line(k, v) for k, v in groups["REQUIRED_COLUMNS"].items()]
        out.append("")
        out.append("**Optional Columns**")
        out += [_line(k, v) for k, v in groups["OPTIONAL_COLUMNS"].items()]
        out.append("\n---\n")
    return "\n".join(out[:-1]).rstrip() + "\n"


def updated_readme() -> str:
    with open(README, encoding="utf-8") as f:
        text = f.read()
    head = text[: text.index(MARKER)] if MARKER in text else text.rstrip() + "\n\n"
    return head + schema_markdown()


if __name__ == "__main__":
    new = updated_readme()
    with open(README, encoding="utf-8") as f:
        old = f.read()
    if "--check" in sys.argv:
        if new != old:
            sys.exit("README.md column specification is out of date: run python update_readme_schema.py")
        print("README.md is up to date.")
    else:
        with open(README, "w", encoding="utf-8") as f:
            f.write(new)
        print("README.md updated." if new != old else "README.md already up to date.")
