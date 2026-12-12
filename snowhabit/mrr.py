"""The Doppler velocity of the MRR split into sedimentation and air motion (Sect. 4.1.2 of the paper).

The mean Doppler velocity V (positive downward, corrected for the tilt of
the beam) is the fall speed of the particles plus the vertical air motion.
Its slowly varying part, the conditional mean <V> over 25 min on the
minutes whose reflectivity is within 1.5 dB of the central one (after
Protat and Williams, 2011), carries the fall speed; the rest, w = V - <V>,
is the fast air motion. The sedimentation velocity has one sign,

    S = max(<V>, S_MIN),   A = min(<V> - S_MIN, 0),

so that what S loses below the floor goes to the slow air motion A.

Two inputs, both in the deposit of the package:

* the record at 105 m, 5 min (`data/mzs_mrr105_5min.nc`), with <V>
  already computed on the minutes (:func:`read_record`);
* the column at the overpasses, 1 min (`data/mzs_column_overpasses_1min.nc`),
  from which <V> is computed here (:func:`conditional_mean`).

Reference: Protat and Williams (2011), J. Appl. Meteor. Climatol.,
doi:10.1175/JAMC-D-10-05031.1.
"""

import numpy as np
import pandas as pd
import xarray as xr

#: Width of the window of <V>, min, and the reflectivity class, dB (Sect. 4.1.2).
WINDOW = 25
DZE = 1.5
#: Fewest minutes of the window for <V>, and the longest gap a window spans, min.
WINDOW_MIN_MINUTES = 5
MAX_GAP = 8
#: Floor of the sedimentation velocity, m s-1: the slowest fall of the snow
#: at the station in calm air (Sect. 4.1.2 and Appendix A).
S_MIN = 0.5
#: Fewest minutes of a 5 min interval for its mean.
INTERVAL_MIN_MINUTES = 3


def read_record(path):
    """The record at 105 m, one row per 5 min interval (stamp at its end)."""
    with xr.open_dataset(path) as ds:
        return ds.to_dataframe()


def sedimentation(v_slow):
    """S and A from the conditional mean <V> (m s-1)."""
    v_slow = np.asarray(v_slow, float)
    return np.maximum(v_slow, S_MIN), np.minimum(v_slow - S_MIN, 0.0)


def conditional_mean(V, Ze, window=WINDOW):
    """<V> on a regular 1 min series: the mean of V over the centred window on
    the minutes whose Ze is within DZE of the central one, with at least
    WINDOW_MIN_MINUTES of them. A gap longer than MAX_GAP minutes ends the
    window, as it ends the memory of the classifier."""
    V, Ze = np.asarray(V, float), np.asarray(Ze, float)
    ok = np.isfinite(V)
    seg = np.full(V.shape, -1)
    idx = np.flatnonzero(ok)
    if idx.size:
        seg[idx] = np.cumsum(np.r_[True, np.diff(idx) - 1 > MAX_GAP]) - 1
    s, n = np.zeros(V.shape), np.zeros(V.shape)
    for off in range(-(window // 2), window // 2 + 1):
        vs, zs, ss = _shift(V, off), _shift(Ze, off), _shift(seg.astype(float), off, -1.0)
        use = (seg >= 0) & (ss == seg) & np.isfinite(vs) & (np.abs(zs - Ze) <= DZE)
        s[use] += vs[use]
        n[use] += 1
    return np.where(n >= WINDOW_MIN_MINUTES, s / np.maximum(n, 1), np.nan)


def _shift(x, off, fill=np.nan):
    """y[t] = x[t + off], filled outside the series."""
    y = np.full_like(x, fill)
    if off > 0:
        y[:-off] = x[off:]
    elif off < 0:
        y[-off:] = x[:off]
    else:
        y[:] = x
    return y


def five_minute(series):
    """Means over the 5 min that end at each stamp, with at least
    INTERVAL_MIN_MINUTES finite minutes (the minutes stamped at their end)."""
    g = series.groupby(series.index.ceil("5min"))
    return g.mean().where(g.count() >= INTERVAL_MIN_MINUTES)
