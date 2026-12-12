"""The tables of the categories, rebuilt from the scattering archives (Sect. 3 of the paper).

Three public archives, downloaded by the user (README):

* Kuo et al. (2016), through OpenSSP: the three files `023.816GHz.h5`,
  `035.525GHz.h5` and `094.065GHz.h5`;
* the single-scattering database of ARTS (Eriksson et al., 2018), the
  folder `SSD/TotallyRandom/Ice`;
* snowScatt (Ori et al., 2021), for the aggregates at a riming degree
  M = 0.82 of Maherndl et al. (2023) that enter `graupel`, computed by
  snowScatt itself (:func:`snowscatt`), installed by the user.

Every entry of an archive is one size of one geometry. Each entry is given
its cross section at the frequency of each band, its mass, the area it
presents to the flow and its fall speed (Heymsfield and Westbrook, 2010),
and is assigned to a category by the rules of Sect. 3.3. The table is then
the median per bin of D, smoothed with a LOESS (:func:`table`).

References: Kuo et al. (2016), J. Appl. Meteor. Climatol.,
doi:10.1175/JAMC-D-15-0130.1. Eriksson et al. (2018), Earth Syst. Sci.
Data, doi:10.5194/essd-10-1301-2018. Heymsfield and Westbrook (2010),
J. Atmos. Sci., doi:10.1175/2010JAS3379.1. Cleveland (1979), J. Am. Stat.
Assoc., doi:10.1080/01621459.1979.10481038.
"""

import re
from pathlib import Path

import h5py
import netCDF4
import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess

from .tables import CATEGORIES, D_BINS, D_CENTRES, FREQUENCY, QUANTITIES

RHO_ICE = 917.0                  # kg m-3
C_LIGHT = 2.99792458e8           # m s-1

# ---- the categories (Sect. 3.3 and Table 2) ----------------------------------

#: Effective densities that divide the three density categories, kg m-3.
RHO_LOW, RHO_HIGH = 30.0, 100.0
#: Below this effective density an entry is not a hydrometeor, kg m-3.
RHO_MIN = 2.0
#: Lower limit of the aggregates of ARTS, of needle_mono and of graupel, mm.
AGG_DMIN = NEEDLE_DMIN = GRAUPEL_DMIN = 1.0
#: Upper limit of the pristine column of Kuo, mm.
COLUMN_DMAX = 4.0
#: Fewest sizes a geometry needs for its score in the split of planar and
#: cluster (Sect. 3.3); every geometry of the archive has more.
SPLIT_MIN_SIZES = 4

#: The pristine crystals of Kuo by habit (Kuo et al., 2016, Table 1, and the
#: images of OpenSSP for the crystals the table does not describe).
KUO_HABITS = {
    "dendrite": ("p-04", "p-08", "p-09", "p-10", "p-13", "p-14", "p-16", "p-17",
                 "p-19", "p-39", "p-40", "p-42", "p-44", "p-46"),
    "plate": ("p-20", "p-41", "p-43", "p-45"),
    "needle": ("p-29",),
    "column": ("p-31",),
}
#: The habits of ARTS, by the category they enter. The aggregates and the
#: porous columns are sorted by effective density, the Brown-Francis rosette
#: with them, because it carries the mass law of an aggregate.
ARTS_DENSITY = {"8ColumnAggregate", "EvansSnowAggregate", "GemSnow", "IconSnow",
                "LargeBlockAggregate", "LargeColumnAggregate",
                "LargePlateAggregate", "SmallBlockAggregate",
                "SmallColumnAggregate", "SmallPlateAggregate",
                "TyynelaDendriteAggregate", "BrownFrancis6ColumnRosette"}
ARTS_COLUMNS = {"BlockColumn", "ShortColumn", "LongColumn", "ColumnType1"}
ARTS_ROSETTES = {"5bulletRosette", "6BulletRosette", "Flat3BulletRosette",
                 "Flat4BulletRosette", "Perpendicular3BulletRosette",
                 "Perpendicular4BulletRosette"}
ARTS_GRAUPEL = {"SphericalGraupel", "IconGraupel", "GemGraupel", "GemHail",
                "IconHail"}

# ---- the archives (Sect. 3.1) -------------------------------------------------

#: Frequencies read from ARTS (GHz) and its temperature (K).
ARTS_FREQUENCIES = (24.0, 35.6, 94.1)
ARTS_TEMPERATURE = 270.0
#: The three files of Kuo, by nominal frequency (GHz).
KUO_FILES = {24: "023.816GHz.h5", 35: "035.525GHz.h5", 94: "094.065GHz.h5"}
#: Area ratio A / (pi D^2 / 4) of the particles of ARTS, which stores no area,
#: as a power law of effective density and size calibrated on the archives
#: that store one: Kuo for the single crystals (on the areas normal to the
#: fall, :func:`kuo_area`), snowScatt for the aggregates, graupel and hail.
AREA_RATIO_CRYSTALS = (2.511e-2, 0.659, 0.298)
AREA_RATIO_AGGREGATES = (1.170e-1, 0.276, -0.006)

# ---- the fall speed (Heymsfield and Westbrook, 2010) --------------------------

#: Air at the surface of the station: -10 C and 980 hPa.
T_AIR, P_AIR = 263.15, 98000.0
HW10_DELTA0, HW10_C0, HW10_K = 8.0, 0.35, 0.5

#: LOESS: fraction of the points in the local window, widened where a curve
#: is short so that the window holds at least LOESS_MIN_POINTS bins.
LOESS_FRAC, LOESS_MIN_POINTS = 0.35, 5


def fall_speed(mass, D, area):
    """Fall speed (m s-1) of Heymsfield and Westbrook (2010), eqs. 9-11, from
    the mass (kg), the maximum dimension (m) and the projected area (m2)."""
    rho = P_AIR / (287.05 * T_AIR)
    eta = 1.716e-5 * (T_AIR / 273.15) ** 1.5 * (273.15 + 110.4) / (T_AIR + 110.4)
    ar = np.clip(area / (np.pi / 4.0 * D ** 2), 1e-6, 1.0)
    X = 8.0 * mass * 9.81 * rho / (np.pi * eta ** 2 * ar ** (1.0 - HW10_K))
    Re = (HW10_DELTA0 ** 2 / 4.0) * (np.sqrt(1.0 + 4.0 * np.sqrt(X) / (
        HW10_DELTA0 ** 2 * np.sqrt(HW10_C0))) - 1.0) ** 2
    return Re * eta / (rho * D)


# ---- Kuo et al. (2016) ------------------------------------------------------


def read_kuo(path):
    """One file of Kuo: one row per entry (geometry, size).

    The cross section is sigma_b = 4 pi Q_bk pi a^2, with a the radius of the
    sphere of equal ice volume: OpenSSP stores the differential
    backscattering efficiency, per steradian.
    """
    group = {p: h for h, ps in KUO_HABITS.items() for p in ps}
    rows = []
    with h5py.File(path, "r") as f:
        for sid in sorted(f["shape"]):
            for size_id, s in f["shape"][sid]["size"].items():
                c, p = s["orientation/average/compact"], s["pblock"]
                a = float(p["EVOL_RADIUS"][()]) * 1e-6
                D = float(p["MAX_DIM"][()]) * 1e-6
                vol = float(p["VOL"][()]) * 1e-18
                ax = np.sort(np.asarray(p["CIRC_ELLIPSOID_SEMI_AXIS_LENGTH"][...], float))
                pid = p.attrs.get("PRISTINE_SHAPE_ID", b"")
                pid = pid.decode() if isinstance(pid, bytes) else str(pid)
                pid = pid or (sid if sid.startswith("p-") else "")
                if pid.startswith("p-") and len(pid) == 3:
                    pid = "p-0" + pid[2]
                rows.append(dict(
                    shape_id=sid, size_id=size_id, pristine_id=pid,
                    aggregated=sid.startswith("a-"), habit=group.get(pid),
                    freq_Hz=C_LIGHT / (float(c["WAVE"][()]) * 1e-6),
                    D_mm=D * 1e3, ar_minmax=ax[0] / ax[2], ar_minmid=ax[0] / ax[1],
                    vol=vol, mass=vol * RHO_ICE,
                    rho_eff=vol * RHO_ICE / (np.pi / 6.0 * D ** 3),
                    sigma_b=4.0 * np.pi * float(c["Q_bk"][()]) * np.pi * a ** 2,
                    proj_area=float(p["PROJ_AREA"][()]) * 1e-12))
    return pd.DataFrame(rows)


def kuo_area(d):
    """Area normal to the fall (m2) of the entries of Kuo (Sect. 3.1).

    The archived area is the projection along the intermediate axis. A
    pristine dendrite or plate falls flat and is one layer of ice, so its
    area is its volume over its thickness, within its face-on ellipse; the
    other entries keep the archived area, turned to face the flow.
    """
    D = d.D_mm.values * 1e-3
    disc = np.pi / 4.0 * D ** 2
    ellipse = disc * np.clip(d.ar_minmax.values / d.ar_minmid.values, 0.0, 1.0)
    layer = d.vol.values / (D * d.ar_minmax.values)
    flat = ~d.aggregated.values & d.habit.isin(["dendrite", "plate"]).values
    area = np.where(flat, np.minimum(layer, ellipse),
                    np.minimum(d.proj_area.values / d.ar_minmid.values, ellipse))
    return np.clip(area, 1e-3 * disc, disc)


def _loess(D, y):
    """LOESS of y against D in log-log space, with the robustifying
    iterations; below four bins the medians themselves."""
    if len(D) < 4:
        return y
    frac = max(LOESS_FRAC, LOESS_MIN_POINTS / len(D))
    return 10 ** lowess(np.log10(y), np.log10(D), frac=frac, return_sorted=False)


def _split_planar(kuo24):
    """planar and cluster: the dendrites and plates of Kuo split by fall speed
    (Sect. 3.3). Each geometry is scored by the median over its sizes of
    log10(v_t / v_ref), v_ref the LOESS median of the population, and the
    entry-weighted median of the scores is the cut. Returns {shape_id: category}."""
    d = kuo24[kuo24.habit.isin(["dendrite", "plate"])].copy()
    d["area"] = kuo_area(d)
    d = d[(d.area > 0) & (d.mass > 0) & (d.sigma_b > 0) & (d.rho_eff >= RHO_MIN)]
    d["v_t"] = fall_speed(d.mass.values, d.D_mm.values * 1e-3, d.area.values)
    med = d.groupby(pd.cut(d.D_mm, D_BINS, labels=False)).v_t.median()
    x = D_CENTRES[med.index.values.astype(int)]
    ref = 10 ** np.interp(np.log10(d.D_mm.values), np.log10(x),
                          np.log10(_loess(x, med.values)))
    g = d.assign(s=np.log10(d.v_t.values / ref)).groupby("shape_id").s.agg(["median", "size"])
    o = g[g["size"] >= SPLIT_MIN_SIZES].sort_values("median")
    w = (o["size"].cumsum() / o["size"].sum()).values
    cut = float(o["median"].values[min(int(np.searchsorted(w, 0.5)), len(o) - 1)])
    return dict(zip(g.index, np.where(g["median"] <= cut, "planar", "cluster")))


def _fill(n, D, width=0.25):
    """An entry without an exponent takes the median of the entries of its size."""
    n = np.asarray(n, float).copy()
    bad = ~np.isfinite(n)
    if bad.any():
        edges = np.arange(0.0, np.nanmax(D) + width, width)
        idx = np.clip(np.digitize(D, edges) - 1, 0, len(edges) - 2)
        for i in np.unique(idx[bad]):
            here = (idx == i) & ~bad
            n[bad & (idx == i)] = np.median(n[here]) if here.any() else np.nanmedian(n)
        n[~np.isfinite(n)] = np.nanmedian(n)
    return n


def kuo(folder):
    """The entries of Kuo that enter the categories, in the K and W bands.

    The cross sections are carried from the frequency of the archive to that
    of each band with the local power law of each entry, fitted on the two
    tabulated frequencies adjacent to the band (Sect. 3.1).
    """
    df = pd.concat([read_kuo(Path(folder) / f) for f in KUO_FILES.values()],
                   ignore_index=True)
    df["nominal"] = (df.freq_Hz * 1e-9).round(0).astype(int)
    df["category"] = df.habit.map({"dendrite": "planar", "plate": "planar",
                                   "needle": "needle_mono", "column": "column"})
    df = df[df.category.notna()].copy()
    split = _split_planar(df[df.nominal == 24])
    planar = df.category == "planar"
    df.loc[planar, "category"] = df.loc[planar, "shape_id"].map(split)
    # the five aggregates of needles lie within the spread of planar (Sect. 3.3)
    df = df[df.category.notna() & ~((df.category == "needle_mono") & df.aggregated)].copy()

    f = df.groupby("nominal").freq_Hz.first()
    sigma = df.pivot_table(index=["shape_id", "size_id"], columns="nominal", values="sigma_b")
    out = []
    for band, (lo, hi), nominal in (("K", (24, 35), 24), ("W", (35, 94), 94)):
        with np.errstate(divide="ignore", invalid="ignore"):
            n = np.log(sigma[hi] / sigma[lo]) / np.log(f[hi] / f[lo])
        sub = df[df.nominal == nominal].copy()
        key = pd.MultiIndex.from_arrays([sub.shape_id, sub.size_id])
        n = _fill(n.reindex(key).values, sub.D_mm.values)
        sub["sigma_b"] = sub.sigma_b.values * (FREQUENCY[band] / f[nominal]) ** n
        sub["area"] = kuo_area(sub)
        sub["shape"] = "Kuo:" + sub.shape_id
        sub["source"] = "Kuo"
        sub["band"] = band
        out.append(sub)
    return pd.concat(out, ignore_index=True)


# ---- ARTS (Eriksson et al., 2018) ---------------------------------------------


def read_arts(folder):
    """The habits of ARTS the categories use, in random orientation at 270 K:
    one row per particle and frequency. sigma_b = 4 pi Z11 at 180 deg."""
    keep = ARTS_DENSITY | ARTS_COLUMNS | ARTS_ROSETTES | ARTS_GRAUPEL
    rows = []
    for nc in sorted(Path(folder).glob("*/*/*_Id*/TotallyRandom/*.nc")):
        habit = re.sub(r"_Id\d+$", "", nc.parent.parent.name)
        if habit not in keep:
            continue
        with netCDF4.Dataset(nc) as ds:
            for name, g in ds.groups.items():
                fpart, tpart = name.split("_")
                fGHz = round(float(fpart[4:-3]), 1)
                if fGHz not in ARTS_FREQUENCIES or round(float(tpart[1:-1]), 1) != ARTS_TEMPERATURE:
                    continue
                s = g["ShapeData"]
                D, m = float(s["diameter_max"][...]), float(s["mass"][...])
                rows.append(dict(habit=habit, freq_GHz=fGHz, D_mm=D * 1e3, mass=m,
                                 rho_eff=m / (np.pi / 6.0 * D ** 3),
                                 sigma_b=4.0 * np.pi * float(
                                     g["SingleScatteringData/phaMat_data"][0, 0, 0, 0, -1])))
    return pd.DataFrame(rows)


def arts(folder):
    """The entries of ARTS, in the K and W bands, with the categories of the
    habits (the density categories are assigned in :func:`entries`)."""
    df = read_arts(folder)
    df["key"] = df.D_mm.round(6)
    sigma = df.pivot_table(index=["habit", "key"], columns="freq_GHz", values="sigma_b")
    out = []
    for band, (lo, hi), fGHz in (("K", (24.0, 35.6), 24.0), ("W", (35.6, 94.1), 94.1)):
        with np.errstate(divide="ignore", invalid="ignore"):
            n = np.log(sigma[hi] / sigma[lo]) / np.log(hi / lo)
        sub = df[df.freq_GHz == fGHz].copy()
        key = pd.MultiIndex.from_arrays([sub.habit, sub.key])
        n = _fill(n.reindex(key).values, sub.D_mm.values)
        sub["sigma_b"] = sub.sigma_b.values * (FREQUENCY[band] / (fGHz * 1e9)) ** n
        crystal = sub.habit.isin(ARTS_COLUMNS | ARTS_ROSETTES | {"BrownFrancis6ColumnRosette"})
        a = np.where(crystal.values[:, None], AREA_RATIO_CRYSTALS, AREA_RATIO_AGGREGATES)
        ratio = np.clip(a[:, 0] * sub.rho_eff.values ** a[:, 1] * sub.D_mm.values ** a[:, 2], 1e-3, 1.0)
        sub["area"] = ratio * np.pi / 4.0 * (sub.D_mm.values * 1e-3) ** 2
        sub["category"] = np.select(
            [sub.habit.isin(ARTS_DENSITY), sub.habit.isin(ARTS_COLUMNS),
             sub.habit.isin(ARTS_ROSETTES)],
            ["density", "arts_column", "rosette"], "graupel")
        sub["shape"] = "ARTS:" + sub.habit
        sub["source"] = "ARTS"
        sub["band"] = band
        out.append(sub)
    return pd.concat(out, ignore_index=True)


# ---- snowScatt (Ori et al., 2021) -------------------------------------------------

#: The aggregates of Maherndl et al. (2023) at the riming degree M = 0.82, by
#: the label snowScatt gives them, and the sizes they are evaluated at (m).
SNOWSCATT = {"column": "Maherndl_columnsM08155", "dendrite": "Maherndl_dendritesM08155",
             "needle": "Maherndl_needlesM08155", "plate": "Maherndl_platesM08155",
             "mixed": "Maherndl_mixturesM08155", "rosette": "Maherndl_rosettesM08155"}
SNOWSCATT_D = np.logspace(np.log10(0.3e-3), np.log10(10e-3), 50)
#: Temperature of the refractive index of ice, K.
SNOWSCATT_T = 263.15


def snowscatt():
    """The rows of snowScatt for graupel, in both bands: the cross section of
    the self-similar Rayleigh-Gans approximation at vertical incidence, the
    mass and the area of each habit, at the sizes its table of coefficients
    covers (outside them snowScatt extends the coefficients, and the rows are
    left out). Requires snowScatt (README)."""
    import snowScatt
    from snowScatt.snowProperties._readProperties import snowList

    rows = []
    for habit, label in SNOWSCATT.items():
        tab = pd.read_csv(snowList[label]["path"], comment="#")
        D = SNOWSCATT_D[(SNOWSCATT_D >= tab.Diam_max.min()) & (SNOWSCATT_D <= tab.Diam_max.max())]
        for band, f in FREQUENCY.items():
            out = snowScatt.calcProperties(D, C_LIGHT / f, label, temperature=SNOWSCATT_T, theta=0.0)
            sigma, mass, area = out[3], out[6], out[8]
            rows.append(pd.DataFrame({"band": band, "D_mm": D * 1e3, "sigma_b": sigma, "mass": mass,
                                      "area": area, "rho_eff": mass / (np.pi / 6.0 * D ** 3),
                                      "shape": "snowScatt:" + habit}))
    return pd.concat(rows, ignore_index=True)


# ---- the categories -------------------------------------------------------------


def _by_density(rho):
    return np.where(rho < RHO_LOW, "density_low",
                    np.where(rho < RHO_HIGH, "density_mid", "density_high"))


def entries(kuo_folder, arts_folder, graupel_extra=None):
    """Every entry that enters a category, in both bands (Sect. 3.3).

    `graupel_extra` holds the aggregates of snowScatt at M = 0.82, by default
    those of :func:`snowscatt`, with the columns `D_mm`, `sigma_b`, `mass`,
    `area`, `rho_eff`, `shape` and `band`.
    """
    graupel_extra = snowscatt() if graupel_extra is None else graupel_extra
    cols = ["category", "band", "D_mm", "sigma_b", "mass", "area", "rho_eff", "shape", "source"]
    df = pd.concat([kuo(kuo_folder)[cols], arts(arts_folder)[cols]], ignore_index=True)
    df = df[df.rho_eff >= RHO_MIN].copy()
    agg = df.category == "density"
    df.loc[agg, "category"] = _by_density(df.loc[agg, "rho_eff"].values)
    # the size limits act on the aggregates and pristine crystals, before the
    # porous columns of ARTS join the density categories
    drop = (((df.category == "column") & (df.D_mm > COLUMN_DMAX))
            | ((df.category == "needle_mono") & (df.D_mm < NEEDLE_DMIN))
            | (df.category.str.startswith("density_") & (df.D_mm < AGG_DMIN)))
    df = df[~drop].copy()
    col = df.category == "arts_column"
    df.loc[col, "category"] = _by_density(df.loc[col, "rho_eff"].values)
    g = graupel_extra.assign(category="graupel", source="snowScatt")[cols]
    df = pd.concat([df, g], ignore_index=True)
    df = df[~((df.category == "graupel") & (df.D_mm < GRAUPEL_DMIN))]
    # graupel stops at the upper edge of the last bin that holds every habit of ARTS
    out = []
    for band, b in df.groupby("band"):
        ga = b[(b.category == "graupel") & (b.source == "ARTS")]
        per_bin = ga.groupby(pd.cut(ga.D_mm, D_BINS, labels=False), observed=True)["shape"].nunique()
        top = float(D_BINS[int(per_bin[per_bin == ga["shape"].nunique()].index.max()) + 1])
        out.append(b[~((b.category == "graupel") & (b.D_mm >= top))])
    df = pd.concat(out, ignore_index=True)
    df["v_t"] = fall_speed(df["mass"].values, df.D_mm.values * 1e-3, df["area"].values)
    return df


def table(df):
    """The table of the categories from their entries: per bin of D the
    median, smoothed with the LOESS, and the 16th and 84th percentiles."""
    out = []
    for band in FREQUENCY:
        for category in CATEGORIES:
            s = df[(df.category == category) & (df.band == band)]
            g = s.groupby(pd.cut(s.D_mm, D_BINS, labels=False))
            rec = pd.DataFrame({"D_mm": D_CENTRES[g.size().index.values.astype(int)],
                                "n": g.size().values, "n_shapes": g["shape"].nunique().values})
            for q in QUANTITIES:
                rec[q + "_p16"] = g[q].quantile(0.16).values
                rec[q + "_p50_raw"] = g[q].median().values
                rec[q + "_p84"] = g[q].quantile(0.84).values
            rec = rec[(rec.D_mm > 0) & (rec.sigma_b_p50_raw > 0)]
            for q in QUANTITIES:
                rec[q] = _loess(rec.D_mm.values, rec[q + "_p50_raw"].values)
            out.append(rec.assign(category=category, band=band))
    cols = ["category", "band", "D_mm", "n", "n_shapes", *QUANTITIES]
    cols += [q + s for q in QUANTITIES for s in ("_p16", "_p50_raw", "_p84")]
    return pd.concat(out, ignore_index=True)[cols]
