"""The tables of the nine snow categories (Sect. 3.3 of the paper).

For each category the table gives, against the maximum dimension D, the
backscattering cross section at 24.2 and 94.1 GHz, the mass, the area the
particle presents to the flow, its effective density and its fall speed.
Each quantity is the median over the entries of the scattering archives in
29 bins of D, smoothed with a LOESS in log-log space, with the 16th and 84th
percentiles of the same bins beside it, unsmoothed. The table is
`data/categories.csv`. :mod:`snowhabit.databases` rebuilds it from the
archives of Kuo et al. (2016), ARTS (Eriksson et al., 2018) and snowScatt
(Ori et al., 2021), with `build_tables.py`.

Columns: `category`, `band` (K or W), `D_mm`, `n` (entries), `n_shapes`
(geometries), and for each of `sigma_b` (m2), `mass` (kg), `area` (m2),
`rho_eff` (kg m-3) and `v_t` (m s-1) the median and the columns `_p16`,
`_p50_raw` and `_p84`. Mass, area, density and fall speed do not depend on
the frequency and are the same in the K and W rows.

No category is extrapolated beyond the sizes its archives hold: outside
them :func:`curve` returns NaN, unless asked to hold the end value.
"""

from pathlib import Path

import numpy as np
import pandas as pd

#: The nine categories, ordered by their cross section at 24 GHz (Table 2).
CATEGORIES = ("density_low", "density_mid", "density_high", "rosette",
              "needle_mono", "planar", "cluster", "column", "graupel")

#: The frequency each band is carried to, Hz (Sect. 3.1). The MRR transmits
#: near 24.2 GHz and the CPR at 94.05 GHz: below 0.1 GHz the cross sections
#: are the same to the precision of the archives.
FREQUENCY = {"K": 24.2e9, "W": 94.1e9}

#: Edges of the bins of D (mm), and their centres, where the table is given.
D_BINS = np.logspace(np.log10(0.2), np.log10(25.0), 30)
D_CENTRES = 0.5 * (D_BINS[:-1] + D_BINS[1:])

QUANTITIES = ("sigma_b", "mass", "area", "rho_eff", "v_t")

TABLE_FILE = Path(__file__).resolve().parent.parent / "data" / "categories.csv"


def load(path=TABLE_FILE):
    """The table of the categories."""
    return pd.read_csv(path)


def curve(table, category, column, D, band="K", outside="nan"):
    """One column of the table for one category, at the diameters D (mm).

    The table is interpolated linearly in log-log space. Outside the sizes
    the category covers, `outside` gives NaN ("nan") or holds the end value
    ("clip"). The fall speed is held at its end value by the classifier and
    the conversion, since a power law continued beyond the archive has no
    physical meaning for it.
    """
    s = table[(table.category == category) & (table.band == band)]
    if s.empty:
        raise KeyError("no %s in band %s" % (category, band))
    s = s.sort_values("D_mm")
    x, y = np.log10(s.D_mm.values), np.log10(s[column].values)
    lD = np.log10(np.atleast_1d(np.asarray(D, float)))
    out = np.interp(lD, x, y, left=np.nan, right=np.nan)
    if outside == "clip":
        out[lD < x[0]], out[lD > x[-1]] = y[0], y[-1]
    elif outside != "nan":
        raise ValueError("outside must be nan or clip, not %r" % outside)
    return 10 ** out


def coverage(table):
    """The range of D each category covers, per band."""
    g = table.groupby(["category", "band"]).D_mm
    return pd.DataFrame({"D_min_mm": g.min(), "D_max_mm": g.max(),
                         "bins": g.size()}).reset_index()
