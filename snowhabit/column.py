"""The microphysics of the column from the MRR and the category (Sect. 7.3 and 8 of the paper).

At each gate the exponential size distribution of the category takes its two
parameters from the MRR: Lambda from S + w0(b), because the fall speed of the
category weighted by its backscatter at 24 GHz decreases monotonically with
Lambda, then N0 from Ze. Every other quantity is an integral of
N(D) = N0 exp(-Lambda D) weighted by the tables of the category:

    IWC = int m N dD                  Ni = int N dD
    Dm  = M4 / M3                     Reff = M3 / (2 M2)
    Vt  = int v_t N dD / Ni           Dm_melt: mass-weighted melted diameter
    SR  = 3.6 IWC S                   (Eq. 15)

with D in mm, N0 in m-3 mm-1, Lambda in mm-1, IWC in g m-3, Reff in um, Ni
in m-3 and SR in mm h-1 of water equivalent.

The uncertainty of each quantity is propagated to first order, by
component: the random error of Ze and its calibration, the velocity that
fixes Lambda and S, the particle model within the category (the tables at
the 16th and 84th percentiles), and apart the bound on the slow air motion.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .classify import CONSTANT as CLASSIFY_CONSTANT
from .classify import offset
from .mrr import S_MIN
from .tables import curve

#: Diameter grid of the integrals, mm.
D_GRID = np.arange(0.1, 12.0001, 0.02)
#: The reflectivity is converted to N0 with the constant IMProToo writes Ze
#: with (24.15 GHz, |K|^2 = 0.92), as in the classifier.
CONSTANT = CLASSIFY_CONSTANT
RHO_ICE = 917.0
QUANTITIES = ("N0", "Lambda", "IWC", "Dm", "Dm_melt", "Reff", "Ni", "Vt")

# ---- the errors (Sect. 7.2 and 8) -------------------------------------------

#: Random error of Ze between adjacent gates, and calibration of the MRR, dB.
SIGMA_ZE_GATE, SIGMA_CAL = 0.33, 1.0
#: Error of the velocity that fixes Lambda and S, m s-1: the spread of the
#: alignment of the category between the intervals of the record (interquartile
#: range / 1.349); the four frequent categories, the others take their pool.
SD_V = {"cluster": 0.2569 / 1.349, "density_high": 0.2652 / 1.349,
        "density_mid": 0.4521 / 1.349, "planar": 0.2479 / 1.349}
SD_V_OTHER = 0.2697 / 1.349
#: Upper bound of the slow air motion, by height above the MRR and band of Ze
#: (the standard deviation of the rigid part of S at 25 min on the record).
SLOW_AIR_FILE = Path(__file__).resolve().parent.parent / "data" / "slow_air_bound.csv"


_CURVES = {}


def curves(table, category, D=None):
    """Mass (kg), area (m2), fall speed (m s-1) and sigma_b at 24 GHz (m2) of
    a category on D (by default D_GRID), NaN outside the sizes it holds."""
    if D is not None:
        return tuple(curve(table, category, c, D) for c in ("mass", "area", "v_t", "sigma_b"))
    key = (id(table), category)       # the table is kept with its curves, so its id stays its own
    if key not in _CURVES:
        _CURVES[key] = (table, curves(table, category, D_GRID))
    return _CURVES[key][1]


def moments(table, category, N0, Lam):
    """The quantities of one exponential distribution of the category."""
    D = D_GRID
    m, a, v, sb = curves(table, category)
    dD = np.gradient(D)
    N = float(N0) * np.exp(-float(Lam) * D)
    ok = np.isfinite(m) & np.isfinite(N)
    w = np.where(ok, N * dD, 0.0)
    mg = np.where(ok, m * 1e3, 0.0)
    okv = ok & np.isfinite(v)
    M2, M3, M4 = (float(np.sum(D ** k * w)) for k in (2, 3, 4))
    nv = float(np.sum(np.where(okv, w, 0.0)))
    d_eq = np.where(ok, (6.0 * m / (np.pi * 1000.0)) ** (1.0 / 3.0) * 1e3, 0.0)
    iwc = float(np.sum(mg * w))
    eta = float(np.sum(np.where(ok & np.isfinite(sb), sb, 0.0) * w))
    return {"IWC": iwc, "Ni": float(np.sum(w)),
            "Dm": M4 / M3 if M3 > 0 else np.nan,
            "Reff": 0.5 * M3 / M2 * 1e3 if M2 > 0 else np.nan,
            "Vt": float(np.sum(np.where(okv, v, 0.0) * w)) / nv if nv > 0 else np.nan,
            "Dm_melt": float(np.sum(d_eq * mg * w)) / iwc if iwc > 0 else np.nan,
            "Ze": 10.0 * np.log10(CONSTANT * eta) if eta > 0 else np.nan}


def lambda_for_velocity(table, category, v, lo=0.05, hi=20.0, tol=1e-4):
    """Lambda (mm-1) at which the fall speed of the category weighted by its
    backscatter at 24 GHz equals v, by bisection; NaN if v is out of reach."""
    _, _, vt, sb = curves(table, category)
    ok = np.isfinite(vt) & np.isfinite(sb)
    if ok.sum() < 4:
        return np.nan
    D, vt, sb = D_GRID[ok], vt[ok], sb[ok]
    dD = np.gradient(D)

    def vbar(lam):
        w = sb * np.exp(-lam * D) * dD
        return float((w * vt).sum() / w.sum())

    v_lo, v_hi = vbar(hi), vbar(lo)
    if not min(v_lo, v_hi) <= v <= max(v_lo, v_hi):
        return np.nan
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if (vbar(mid) - v) * (v_hi - v) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def retrieve(table, category, ze, v_slow):
    """The gate from Ze (dBZ) and the slow velocity <V> (m s-1): Lambda from
    S + w0(b), N0 from Ze, the moments and SR = 3.6 IWC S."""
    s = max(v_slow, S_MIN)
    w0 = float(offset(ze))
    lam = lambda_for_velocity(table, category, s + w0)
    out = dict.fromkeys(QUANTITIES, np.nan)
    if np.isfinite(lam):
        unit = moments(table, category, 1.0, lam)["Ze"]
        if np.isfinite(unit):
            n0 = 10.0 ** ((ze - unit) / 10.0)
            out.update(moments(table, category, n0, lam))
            out["N0"], out["Lambda"] = n0, lam
    out.pop("Ze", None)
    out["SR"] = 3.6 * out["IWC"] * s
    out["w0"] = w0
    return out


def model_tables(table):
    """The tables at the 16th and the 84th percentile of the entries."""
    out = []
    for q in ("p16", "p84"):
        t = table.copy()
        for k in ("sigma_b", "mass", "area", "v_t"):
            c = t[k + "_" + q]
            t[k] = c.where(np.isfinite(c) & (c > 0), t[k])
        out.append(t)
    return out


def slow_air_bound(path=SLOW_AIR_FILE):
    """{(height, band): bound in m s-1} and the heights of the table."""
    t = pd.read_csv(path)
    return {(int(r.height), int(r.band)): r.sd for r in t.itertuples()}, sorted(set(t.height))


def band(ze):
    """The band of Ze of w0: 0 below 0 dBZ, 1 from 0 to 10, 2 above."""
    return int(np.searchsorted((0.0, 10.0), ze, side="right"))


def uncertainty(table, tables, category, ze, v_slow, sd_v, sd_slow):
    """The components of the uncertainty of every quantity (1 sigma) and the
    total of the random error of Ze, the velocity and the particle model."""
    keys = QUANTITIES + ("SR",)
    base = retrieve(table, category, ze, v_slow)
    zr = retrieve(table, category, ze + SIGMA_ZE_GATE, v_slow)
    zc = retrieve(table, category, ze + SIGMA_CAL, v_slow)
    s0 = max(v_slow, S_MIN)

    def both(sd):        # the velocity moves S both ways, never below the floor
        if not np.isfinite(sd):
            return None
        return (retrieve(table, category, ze, s0 + sd),
                retrieve(table, category, ze, max(s0 - sd, S_MIN)))

    def larger(pair, k):
        if pair is None:
            return np.nan
        return np.nanmax([abs(pair[0][k] - base[k]), abs(pair[1][k] - base[k])])

    dv, dslow = both(sd_v), both(sd_slow)
    lo, hi = (retrieve(t, category, ze, v_slow) for t in tables)
    out = {}
    for k in keys:
        cr, cc, cv = abs(zr[k] - base[k]), abs(zc[k] - base[k]), larger(dv, k)
        cm = 0.5 * abs(hi[k] - lo[k])
        out[k + "_unc_ze_random"], out[k + "_unc_ze_cal"] = cr, cc
        out[k + "_unc_v"], out[k + "_unc_model"] = cv, cm
        out[k + "_unc_slow_air_bound"] = larger(dslow, k)
        out[k + "_unc"] = np.sqrt(np.nansum([cr ** 2, cv ** 2, cm ** 2])) if np.isfinite(base[k]) else np.nan
    return base, out
