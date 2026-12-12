"""The size distribution of the Parsivel (Sect. 2.2 of the paper).

Reads the monthly files of the 5 min archive of the Parsivel at Mario
Zucchelli Station (Zenodo, doi:10.5281/zenodo.22922844; the list of files is
`data/parsivel_files.csv`), where each interval holds the counts per diameter
and velocity class summed over its minutes, the minutes with fewer than 10
particles already left out. The particles faster than raindrops of the same
diameter are removed (Atlas et al., 1973), the counts are normalised to the
particle size and velocity distribution (Angulo-Martinez et al., 2018), and
each interval is described by an exponential, N(D) = N0 exp(-Lambda D), with
Lambda fitted on 0.5-6 mm and N0 held by the measured third moment.

References: Atlas et al. (1973), Rev. Geophys., doi:10.1029/RG011i001p00001.
Angulo-Martinez et al. (2018), Hydrol. Earth Syst. Sci.,
doi:10.5194/hess-22-2811-2018. Peters et al. (2005), J. Appl. Meteor.,
doi:10.1175/JAM2316.1.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import curve_fit

FILES = Path(__file__).resolve().parent.parent / "data" / "parsivel_files.csv"

#: Height of the Parsivel, m a.s.l., for the density of the air in the
#: rain speed of Atlas et al. (1973) (Peters et al., 2005).
HEIGHT = 20.0
#: Length and width of the laser sheet, mm (Eq. 1).
LASER_L, LASER_W = 180.0, 30.0
#: Duration of an interval of the archive, s.
INTERVAL = 300.0
#: Window of the fit, mm (Sect. 2.2), and the bounds of Lambda, mm-1.
D_MIN, D_MAX = 0.5, 6.0
LAMBDA_BOUNDS = (0.05, 15.0)
#: The moment of the measured distribution the fit holds: the third, the mass.
MOMENT = 3


def files(folder, verify=False):
    """The monthly files of `data/parsivel_files.csv` found anywhere under
    `folder`, with their checksums compared if `verify`. Returns the paths in
    the order of the list and the problems found."""
    found = {p.name: p for p in Path(folder).rglob("MZS_PAR_*_5min.nc")}
    paths, problems = [], []
    for f in pd.read_csv(FILES).itertuples():
        if f.file not in found:
            problems.append("missing: " + f.file)
            continue
        if verify and hashlib.md5(found[f.file].read_bytes()).hexdigest() != f.md5:
            problems.append("checksum differs: " + f.file)
        paths.append(found[f.file])
    return paths, problems


def read_month(path):
    """One monthly file: the counts `spectrum` (time, diameter, velocity) with
    the class centres and widths as coordinates, the particles faster than
    raindrops removed."""
    ds = xr.open_dataset(path).load()
    ds = ds.drop_vars([v for v in ("PSD", "monthlyPSD", "monthlySpectrum") if v in ds])
    for v in ("diameters", "velocities", "diameters_width", "velocities_width"):
        if "time" in ds[v].dims:
            ds[v] = ds[v].isel(time=0)
    ds = ds.assign_coords(time=ds.time_UTC.values)
    D, v = ds.diameters, ds.velocities
    dens = 1.0 + 3.68e-5 * HEIGHT + 1.71e-9 * HEIGHT ** 2
    keep = v < (9.65 - 10.3 * np.exp(-0.6 * D)) * dens
    ds["spectrum"] = ds.spectrum.where(keep, 0).transpose("time", "diameter", "velocity")
    return ds


def size_distribution(ds):
    """The measured N(D) (m-3 mm-1, Eq. 1) and the counts per diameter class."""
    D, dD = ds.diameters, ds.diameters_width
    area = 1e-6 * LASER_L * LASER_W - (1e-6 * LASER_L * D + 1e-6 * LASER_W * D - 1e-6 * D ** 2)
    psvd = (1.0 / INTERVAL) * (1.0 / (area * dD)) * (1.0 / (ds.velocities * ds.velocities_width)) \
        * ds.spectrum.astype("float64")
    psd = (psvd * ds.velocities_width).sum("velocity").transpose("time", "diameter")
    return psd.values, ds.spectrum.sum("velocity").astype("float64").transpose("time", "diameter").values


def fit_exponential(D, dD, psd, counts):
    """N0 (m-3 mm-1) and Lambda (mm-1) of one interval, NaN if the fit fails.

    Lambda is fitted by least squares on the classes of 0.5-6 mm with at least
    one count, weighted by Poisson errors, with N0 tied to the number of
    particles in the window. N0 is then set by the third moment.
    """
    D, dD, psd, cnt = (np.asarray(x, float) for x in (D, dD, psd, counts))
    m = np.isfinite(psd) & (psd > 0) & (D >= D_MIN) & (D <= D_MAX) & np.isfinite(cnt) & (cnt >= 1)
    if m.sum() < 2:
        return np.nan, np.nan
    M = float(np.sum(psd[m] * D[m] ** MOMENT * dD[m]))
    n_tot = float(np.sum(psd[m] * dD[m]))
    if not M > 0:
        return np.nan, np.nan

    def model(x, lam):
        return n_tot * lam / (np.exp(-lam * D_MIN) - np.exp(-lam * D_MAX)) * np.exp(-lam * x)

    lam0 = 1.0
    if m.sum() >= 3:     # the start: the weighted log-linear fit
        slope = np.polyfit(D[m], np.log(psd[m]), 1, w=np.sqrt(cnt[m]))[0]
        lam0 = -slope if np.isfinite(slope) and slope < 0 else 1.0
    lam0 = float(np.clip(lam0, *LAMBDA_BOUNDS))
    try:
        lam = float(curve_fit(model, D[m], psd[m], p0=[lam0], sigma=psd[m] / np.sqrt(cnt[m]),
                              bounds=([LAMBDA_BOUNDS[0]], [LAMBDA_BOUNDS[1]]), method="trf",
                              absolute_sigma=True, maxfev=5000)[0][0])
    except (RuntimeError, ValueError):
        return np.nan, np.nan
    return M / float(np.sum(np.exp(-lam * D[m]) * D[m] ** MOMENT * dD[m])), lam
