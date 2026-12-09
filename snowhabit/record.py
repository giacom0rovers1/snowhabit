"""The record of the station: the category of every 5 min interval and the snowfall at 105 m (Sect. 5, 6 and 8).

The intervals are those in which both the MRR at 105 m and the Parsivel
measure. For each one the record keeps the exponential fit of the Parsivel,
the MRR, the category, and two snowfall rates at 105 m:

* the product, SR = 3.6 IWC S, with the IWC of the fit and the mass of the
  category (Eq. 15);
* the flux the Parsivel counts, with the mass of the category and no fall
  speed (Eq. 19).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from . import classify, mrr, parsivel, tables
from .column import D_GRID, curves

RECORD = Path(__file__).resolve().parent.parent / "data" / "mzs_mrr105_5min.nc"


def classify_record(paths, table, record=RECORD):
    """The classified record from the monthly files of the Parsivel. Returns
    the intervals, the counts of the Parsivel per diameter class (interval,
    class) with the class centres, and w0 at its fixed point."""
    mrr105 = mrr.read_record(record)
    echo = mrr105.index[np.isfinite(mrr105.Ze)]
    rows, counts, D = [], [], None
    for p in paths:
        ds = parsivel.read_month(p)
        t = pd.DatetimeIndex(ds.time.values)
        psd, cnt = parsivel.size_distribution(ds)
        D = np.asarray(ds.diameters.values, float)
        dD = np.asarray(ds.diameters_width.values, float)
        for i in np.flatnonzero(t.isin(echo)):
            if not np.isfinite(psd[i]).any() or np.nansum(psd[i]) <= 0:
                continue
            N0, lam = parsivel.fit_exponential(D, dD, psd[i], cnt[i])
            if np.isfinite(N0) and np.isfinite(lam):
                rows.append((t[i], N0, lam))
                counts.append(cnt[i])
    d = pd.DataFrame(rows, columns=["time", "N0", "Lambda"])
    d["counts"] = list(counts)
    d = d.drop_duplicates("time").set_index("time").join(mrr105, how="inner")
    d = d[np.isfinite(d.V)].sort_index()
    d["S"], d["A"] = mrr.sedimentation(d.V_slow)
    v = np.where(np.isfinite(d.S), d.S, np.maximum(d.V, mrr.S_MIN))

    ze_k, cov_k, v_k = classify.predict(d.N0.values, d.Lambda.values, classify.kernels(table))
    sig = classify.scales(table)
    raw, cat = classify.pick(ze_k, cov_k, v_k, d.Ze.values, v, d.index, sig)
    names = np.array(list(tables.CATEGORIES) + [None], dtype=object)
    d["category"], d["category_raw"] = names[cat], names[raw]
    d["v_fall"] = v
    w0 = classify.fixed_point(ze_k, cov_k, v_k, d.Ze.values, v, d.S.values, d.index, sig)
    counts = np.vstack(d.pop("counts").values)
    snowfall(d, counts, D, table)
    return d, counts, D, w0, sig


def snowfall(d, counts, D, table):
    """Adds to the record the IWC of the fit with the mass of the category, the
    product SR = 3.6 IWC S and the flux counted by the Parsivel (mm h-1)."""
    dD = np.gradient(D_GRID)
    inr = (D >= parsivel.D_MIN) & (D <= parsivel.D_MAX)
    area = 1e-6 * (parsivel.LASER_L - D) * (parsivel.LASER_W - D)
    d["IWC"] = d["flux_parsivel"] = np.nan
    for k, g in d.groupby("category"):
        if k not in tables.CATEGORIES:
            continue
        i = d.index.get_indexer(g.index)
        m = curves(table, k)[0]
        ok = np.isfinite(m)
        N = g.N0.values[:, None] * np.exp(-g.Lambda.values[:, None] * D_GRID[None, :])
        d.iloc[i, d.columns.get_loc("IWC")] = (np.where(ok, m * 1e3, 0.0) * N * dD).sum(axis=1)
        mP, vP = curves(table, k, D)[0], curves(table, k, D)[2]
        okP = inr & np.isfinite(mP) & np.isfinite(vP)
        flux = counts[i][:, okP] / (area[okP] * parsivel.INTERVAL)
        d.iloc[i, d.columns.get_loc("flux_parsivel")] = 3.6 * (mP[okP] * 1e3 * flux).sum(axis=1)
    d["SR"] = 3.6 * d.IWC * d.v_fall


def annual(d):
    """Snowfall at 105 m by year over the intervals of the record, mm w.e. The
    one interval of December 2020 goes with 2021."""
    year = d.index.year.where(d.index.year > 2020, 2021)
    g = d.groupby(year)
    return pd.DataFrame({"months": g.apply(lambda x: x.index.to_period("M").nunique()),
                         "intervals": g.size(), "product": g.SR.sum() / 12.0,
                         "parsivel": g.flux_parsivel.sum() / 12.0})
