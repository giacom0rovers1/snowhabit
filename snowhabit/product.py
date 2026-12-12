"""The microphysical product around an EarthCARE overpass (Sect. 5.2 of the paper).

Every 5 min over t0 +- 6 h, on every gate of the MRR from 105 m to about
1 km: the category, the split V = S + A + w, the size distribution and the
geophysical quantities of :func:`snowhabit.column.retrieve` with their
uncertainty by component, the moments converted to 94 GHz
(:mod:`snowhabit.k2w`), and the Parsivel at the ground on the same
intervals.

The category comes from 105 m. Where the Parsivel gives none, the interval
takes the category of the nearest classified interval within 25 min, the
memory of the classifier; beyond that, the climatology of the categories on
the record, P(category | Ze, S, height band), and the conversions of the
categories are averaged with these probabilities, their spread entering the
uncertainty as the error of the category.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from . import column, k2w, mrr
from .tables import curve

HALF = pd.Timedelta(hours=6)
#: Fewest minutes with Ze of a gate in a 5 min interval.
MIN_MINUTES = 3
#: The persistence of the category, min, and its error against the measured
#: category on the record, dB (Sect. 5.2; one year left out at a time).
PERSIST = 25
PERSIST_RMS = {"IWC": 1.6163, "SR": 1.6163}
#: The climatology: bands of height above the MRR (m), bins of Ze (dBZ) and of
#: S (m s-1), and the fewest values for a bin to be used.
CLIM_FILE = Path(__file__).resolve().parent.parent / "data" / "category_climatology.csv"
CLIM_ORDER = ("cluster", "planar", "density_mid", "density_high", "rosette", "needle_mono",
              "density_low", "column", "graupel")
H_BANDS = (0, 250, 600, 2000)
ZE_BINS = np.arange(-21, 37, 3.0)
S_BINS = np.round(np.arange(0.5, 2.61, 0.1), 2)
CLIM_N_MIN = 30
#: The ground: laser sheet of the Parsivel, mm.
LASER = (180.0, 30.0)

QUANTITIES = column.QUANTITIES + ("SR",)
UNITS = {"Ze": "dBZ", "V": "m s-1", "V_slow": "m s-1", "S": "m s-1", "A": "m s-1", "w_sd": "m s-1",
         "width": "m s-1", "w0": "m s-1", "N0": "m-3 mm-1", "Lambda": "mm-1", "IWC": "g m-3", "Dm": "mm",
         "Dm_melt": "mm", "Reff": "um", "Ni": "m-3", "Vt": "m s-1", "SR": "mm h-1", "Ze_94": "dBZ",
         "V_94": "m s-1"}


class Climatology:
    """P(category | Ze, S, height band) on the record, with coarser bins where
    a bin holds fewer than CLIM_N_MIN values."""

    def __init__(self, path=CLIM_FILE):
        c = pd.read_csv(path)
        self.t3 = c.pivot_table(index=["height_band", "ze_bin", "s_bin"], columns="category", values="n",
                                aggfunc="sum", fill_value=0).reindex(columns=CLIM_ORDER, fill_value=0)
        self.t2 = self.t3.groupby(level=[0, 1]).sum()
        self.g = self.t3.sum().values

    def p(self, h, ze, s):
        key3 = (int(np.digitize(h, H_BANDS)), int(np.digitize(ze, ZE_BINS)), int(np.digitize(s, S_BINS)))
        if key3 in self.t3.index and self.t3.loc[key3].sum() >= CLIM_N_MIN:
            row = self.t3.loc[key3].values
        elif key3[:2] in self.t2.index and self.t2.loc[key3[:2]].sum() >= CLIM_N_MIN:
            row = self.t2.loc[key3[:2]].values
        else:
            row = self.g
        return row / row.sum()


def persisted(times, category):
    """The category of the nearest classified interval within PERSIST minutes,
    and its distance in minutes."""
    c = category.dropna()
    tt = c.index.values.astype("datetime64[m]").astype(np.int64)
    out, dist = [], np.full(len(times), np.nan)
    for i, t in enumerate(times):
        x = np.datetime64(t, "m").astype(np.int64)
        j = np.searchsorted(tt, x)
        near = [k for k in (j - 1, j) if 0 <= k < len(tt)]
        k = min(near, key=lambda k: abs(tt[k] - x)) if near else None
        if k is not None and abs(tt[k] - x) <= PERSIST:
            out.append(c.iloc[k])
            dist[i] = float(abs(tt[k] - x))
        else:
            out.append(None)
    return out, dist


def minutes(ds, t0):
    """The minutes of the product with <V> at every gate (noise minutes keep Ze
    and V but get no <V> and no width), and the 5 min interval of each."""
    noise = ds.p1_class.values == 3
    Ze, V = ds.Ze.values.astype(float), ds.V.values.astype(float)
    slow = np.full(V.shape, np.nan)
    for j in range(V.shape[1]):
        v, z = np.where(noise, np.nan, V[:, j]), np.where(noise, np.nan, Ze[:, j])
        ok = np.isfinite(v) & np.isfinite(z)
        slow[:, j] = mrr.conditional_mean(np.where(ok, v, np.nan), np.where(ok, z, np.nan))
    slow[noise] = np.nan
    t = pd.DatetimeIndex(ds.time.values)
    keep = (t > t0 - HALF - pd.Timedelta(minutes=5)) & (t <= t0 + HALF)
    return t[keep], Ze[keep], V[keep], slow[keep], ds.width.values[keep].astype(float)


def five(ze, v, slow, width):
    """The 5 min values of one gate from its minutes, None with fewer than MIN_MINUTES."""
    ok = np.isfinite(ze)
    if ok.sum() < MIN_MINUTES:
        return None
    s = slow[ok]
    with np.errstate(invalid="ignore"):
        return {"Ze": 10 * np.log10(np.mean(10 ** (ze[ok] / 10))), "V": np.nanmean(v[ok]),
                "V_slow": np.nanmean(s) if np.isfinite(s).any() else np.nan,
                "w_sd": np.nanstd(v[ok] - s), "width": np.nanmean(width[ok]), "n_min": int(ok.sum())}


def build(ds, rec, counts, D, table, tables, slow_air, clim):
    """The product around one overpass from its minutes (`ds`, a group of
    data/mzs_column_overpasses_1min.nc) and the classified record (`rec`,
    `counts`, `D` from :func:`snowhabit.record.classify_record`)."""
    t0 = pd.Timestamp(ds.attrs["t0"])
    t, Ze, V, SL, W = minutes(ds, t0)
    heights = ds.height.values.astype(float)
    times = pd.date_range(t0.ceil("5min") - HALF, t0.ceil("5min") + HALF, freq="5min")
    cat = rec.category.reindex(times)
    pers, pers_dist = persisted(times, rec.category)
    source = np.where([isinstance(c, str) for c in cat.values], 0,
                      np.where([p is not None for p in pers], 1, 2)).astype(np.int8)
    bound, bound_h = slow_air
    names = ["Ze", "V", "V_slow", "S", "A", "w_sd", "width", "n_min", "w0", "SR", "sd_v",
             "sd_slow_air_bound", "class_prob", "Ze_94", "V_94", *column.QUANTITIES]
    names += [k + s for k in QUANTITIES for s in ("_unc", "_unc_ze_random", "_unc_ze_cal", "_unc_v",
                                                  "_unc_model", "_unc_slow_air_bound", "_unc_class")]
    A = {k: np.full((len(times), len(heights)), np.nan) for k in names}
    models = {}
    bins = t.ceil("5min")
    for i, b in enumerate(times):
        sel = bins == b
        if not sel.any():
            continue
        for j, h in enumerate(heights):
            f = five(Ze[sel, j], V[sel, j], SL[sel, j], W[sel, j])
            if f is None:
                continue
            for k, x in f.items():
                A[k][i, j] = x
            if not np.isfinite(f["V_slow"]):
                continue
            A["S"][i, j], A["A"][i, j] = (float(x) for x in mrr.sedimentation(f["V_slow"]))
            P = None
            if source[i] == 0:
                k_ = cat.iloc[i]
            elif source[i] == 1:
                k_ = pers[i]
            else:
                P = clim.p(h, f["Ze"], max(f["V_slow"], mrr.S_MIN))
                k_ = CLIM_ORDER[int(np.argmax(P))]
                A["class_prob"][i, j] = float(np.max(P))
            sd_v = column.SD_V.get(k_, column.SD_V_OTHER)
            hh = min(bound_h, key=lambda x: abs(x - h))
            sd_slow = bound.get((hh, column.band(f["Ze"])), np.nan)
            A["sd_v"][i, j], A["sd_slow_air_bound"][i, j] = sd_v, sd_slow
            r, unc = column.uncertainty(table, tables, k_, f["Ze"], f["V_slow"], sd_v, sd_slow)
            conv = [(1.0, k_, r)]
            if P is not None:
                conv = [(p, c, column.retrieve(table, c, f["Ze"], f["V_slow"]))
                        for c, p in zip(CLIM_ORDER, P) if p > 0.005]
            for c in {c for _, c, _ in conv}:
                models.setdefault(c, k2w.Category(table, c))
            for _, c, x in conv:
                x["Ze_94"], x["V_94"] = k2w.convert(models[c], f["Ze"], f["V"], x["Lambda"])
            if P is not None:     # the categories averaged, their spread as the error of the category
                for k in QUANTITIES + ("Ze_94", "V_94"):
                    vals = np.array([x[k] for _, _, x in conv], float)
                    ws = np.array([p for p, _, _ in conv], float)
                    ok = np.isfinite(vals)
                    if ok.any():
                        w = ws[ok] / ws[ok].sum()
                        r[k] = float(np.sum(w * vals[ok]))
                        if k in QUANTITIES:
                            unc[k + "_unc_class"] = float(np.sqrt(np.sum(w * (vals[ok] - r[k]) ** 2)))
            elif source[i] == 1:  # the measured error of the persistence
                for k in ("IWC", "SR"):
                    unc[k + "_unc_class"] = r[k] * (10 ** (PERSIST_RMS[k] / 10.0) - 1.0)
            for k in QUANTITIES:
                c_ = unc.get(k + "_unc_class", np.nan)
                if np.isfinite(c_) and np.isfinite(unc[k + "_unc"]):
                    unc[k + "_unc"] = float(np.hypot(unc[k + "_unc"], c_))
            for k, x in {**r, **unc}.items():
                A[k][i, j] = x

    out = xr.Dataset(coords={"time": times, "height": heights})
    for k, a in A.items():
        out[k] = (("time", "height"), a.astype("float32"))
        if k in UNITS:
            out[k].attrs["units"] = UNITS[k]
    has = np.isfinite(A["IWC"]).any(axis=1)
    lab = [c if s == 0 else (pers[i] if s == 1 else "climatology")
           for i, (c, s) in enumerate(zip(cat.values, source))]
    out["class"] = ("time", np.array([l if h else "none" for l, h in zip(lab, has)], dtype=object))
    out["class_source"] = ("time", np.where(has, source, -1).astype(np.int8))
    out["class_distance_min"] = ("time", np.where(has & (source == 1), pers_dist, np.nan).astype("float32"))
    ground(out, rec, counts, D, table, tables, times)
    p1 = pd.Series(ds.p1_class.values, index=pd.DatetimeIndex(ds.time.values))
    out["p1_class"] = ("time", p1.reindex(times).fillna(-1).astype("int8").values)
    attributes(out, t0)
    return out


def ground(out, rec, counts, D, table, tables, times):
    """The Parsivel at the ground on the intervals of the product: the moments
    of its fit with the mass of the category, the error of the particle model
    and the Poisson error of the counts weighted by the mass."""
    g = rec.reindex(times)
    for k, src in (("N0", "N0"), ("Lambda", "Lambda"), ("IWC", "IWC"), ("SR", "SR"), ("Ze", "Ze")):
        out["ground_" + k] = ("time", g[src].values.astype("float32"))
    keys = ("Dm", "Reff", "Ni", "Dm_melt")
    val = {k: np.full(len(times), np.nan) for k in keys}
    model = {k: np.full(len(times), np.nan) for k in ("IWC", "SR", "Dm", "Reff", "Ni")}
    rel = np.full(len(times), np.nan)
    inr = (D >= 0.5) & (D <= 6.0)
    area = (LASER[0] - D) * (LASER[1] - D)
    pos = rec.index.get_indexer(times)
    for i in np.flatnonzero(pos >= 0):
        k, r = rec.category.iloc[pos[i]], rec.iloc[pos[i]]
        if not isinstance(k, str):
            continue
        m = column.moments(table, k, r.N0, r.Lambda)
        for q in keys:
            val[q][i] = m[q]
        lo, hi = (column.moments(t, k, r.N0, r.Lambda) for t in tables)
        for q in ("IWC", "Dm", "Reff", "Ni"):
            model[q][i] = 0.5 * abs(hi[q] - lo[q])
        model["SR"][i] = 3.6 * np.float32(model["IWC"][i]) * r.v_fall
        w = curve(table, k, "mass", D) / area
        ok = inr & np.isfinite(w)
        c = np.nan_to_num(counts[pos[i]])[ok]
        s = np.sum(w[ok] * c)
        if s > 0:
            rel[i] = np.sqrt(np.sum(w[ok] ** 2 * c)) / s
    for q in ("Dm", "Reff", "Ni", "Dm_melt"):
        out["ground_" + q] = ("time", val[q].astype("float32"))
    for q in model:
        out["ground_%s_unc_model" % q] = ("time", model[q].astype("float32"))
    for q in ("IWC", "SR"):
        cnt = rel * out["ground_" + q].values
        out["ground_%s_unc_counts" % q] = ("time", cnt.astype("float32"))
        tot = np.sqrt(np.nansum([out["ground_%s_unc_model" % q].values ** 2, cnt ** 2], axis=0))
        out["ground_%s_unc" % q] = ("time", np.where(np.isfinite(out["ground_" + q].values), tot,
                                                      np.nan).astype("float32"))


def attributes(out, t0):
    """Names, units and descriptions of the variables."""
    for k in out.data_vars:
        base = k.replace("ground_", "").split("_unc")[0]
        if base in UNITS and "units" not in out[k].attrs:
            out[k].attrs["units"] = UNITS[base]
    out["n_min"].attrs["long_name"] = "minutes with Ze in the 5 min interval"
    out["V_slow"].attrs["long_name"] = "conditional mean of V over 25 min, mean of the minutes of the interval"
    out["Ze_94"].attrs["long_name"] = "Ze converted to 94 GHz with the category (Eq. 8), |K|2 = 0.75"
    out["V_94"].attrs["long_name"] = "Doppler velocity converted to 94 GHz with the category (Eq. 8)"
    out["Vt"].attrs["long_name"] = "terminal velocity weighted by number"
    out["Dm"].attrs["long_name"] = "fourth over third moment of N(D) in maximum dimension"
    out["Dm_melt"].attrs["long_name"] = "mass-weighted mean diameter of the melted particle"
    out["sd_v"].attrs.update(units="m s-1", long_name="error of the velocity that fixes Lambda and S")
    out["sd_slow_air_bound"].attrs.update(units="m s-1", long_name="upper bound of the slow air motion; not in "
                                                                    "the total uncertainty")
    out["class_prob"].attrs["long_name"] = "probability of the most probable category, where the climatology is used"
    for k in QUANTITIES:
        out[k + "_unc"].attrs["long_name"] = ("uncertainty (1 sigma), quadrature sum of the random error of Ze, "
                                              "the velocity, the particle model and the category")
        out[k + "_unc_ze_random"].attrs["long_name"] = "from the random error of Ze, %.2f dB" % column.SIGMA_ZE_GATE
        out[k + "_unc_ze_cal"].attrs["long_name"] = ("from the calibration of Ze, %.1f dB; systematic, not in the "
                                                     "total" % column.SIGMA_CAL)
        out[k + "_unc_v"].attrs["long_name"] = "from the velocity that fixes Lambda and S (sd_v)"
        out[k + "_unc_model"].attrs["long_name"] = ("from the particle model: half the change between the tables "
                                                    "at the 16th and 84th percentiles")
        out[k + "_unc_slow_air_bound"].attrs["long_name"] = "from sd_slow_air_bound; not in the total"
        out[k + "_unc_class"].attrs["long_name"] = ("from the category, where the Parsivel gives none: the spread "
                                                    "of the categories of the climatology, or for IWC and SR the "
                                                    "error of the persistence")
    out["class"].attrs["long_name"] = ("category: from the Parsivel, persisted from the nearest classified interval, "
                                       "or 'climatology'; 'none' where nothing is converted")
    out["class_source"].attrs.update(long_name="origin of the category", flag_values=np.array([-1, 0, 1, 2], "int8"),
                                     flag_meanings="none parsivel persistence_within_25_min climatology")
    out["class_distance_min"].attrs.update(units="min", long_name="distance of the interval the category persists "
                                                                  "from")
    out["p1_class"].attrs.update(long_name="class of the interval by snowreach (Roversi et al., 2026)",
                                 flag_values=np.array([-1, 0, 1, 2, 3], "int8"),
                                 flag_meanings="not_classified no_signal precipitation virga noise")
    out["time"].attrs["long_name"] = "end of the 5 min interval, UTC"
    out["height"].attrs.update(units="m", long_name="height of the range gate above the MRR, 20 m a.s.l.")
    out.attrs.update(title="Snowfall in the column above Mario Zucchelli Station around an EarthCARE overpass",
                     overpass_time=str(t0), license="CC BY 4.0",
                     method="category at 105 m; V = S + A + w; Lambda from S + w0(b), N0 from Ze; 94 GHz by Eq. 8")
