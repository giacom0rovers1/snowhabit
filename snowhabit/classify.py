"""The category of each 5 min interval (Sect. 4 of the paper).

Each category k predicts, from the exponential fit of the Parsivel, a
reflectivity Z_k and an MDV V_k at 24 GHz (Eqs. 4 and 6). The interval takes the
category that minimises the mean of two z-scores (Eq. 7),

    score_k = ( |Z_k - Z_MRR| / sigma_Z + |V_k - w0(b) - S| / sigma_v ) / 2,

with S the sedimentation velocity of the MRR at 105 m (:mod:`snowhabit.mrr`)
and w0(b) the offset between the fall speeds of the categories and S, one
value per band b of reflectivity, at the fixed point of the classifier. The
scales are set a priori, from the calibration of the MRR, its Doppler bin
and the spread of the categories. A memory of 25 min with a margin of 1 dB
then keeps the category from changing on noise (Sect. 4.2).
"""

import numpy as np
import pandas as pd

from .tables import CATEGORIES, curve

#: Wavelength and |K|^2 the reflectivity of the MRR is written with (IMProToo).
WAVELENGTH = 299792458.0 / 24.15e9
K2 = 0.92
#: Prefactor of Eq. (3) for sigma_b in m2, N in m-3 mm-1 and dD in mm.
CONSTANT = 1e18 * WAVELENGTH ** 4 / (np.pi ** 5 * K2)
#: Diameter grid of the integrals of Eqs. (4) and (6), the window of the fit, mm.
D_GRID = np.arange(0.5, 6.0 + 1e-9, 0.05)
DD = 0.05
#: Share of the integral of D^6 N(D) a category has to cover to compete.
MIN_COVERED = 0.5
#: Instrumental halves of the scales: calibration of the MRR (dB) and its
#: Doppler bin (m s-1).
SIGMA_CAL = 1.0
SIGMA_BIN = 0.1894
#: The offset w0 per band of reflectivity (below 0, 0 to 10, above 10 dBZ),
#: m s-1, at the fixed point of the record (Sect. 4.2; :func:`fixed_point`).
W0_EDGES = (0.0, 10.0)
W0 = (0.34, 0.44, 0.47)
#: The memory: intervals on each side, margin (dB), longest gap (min).
MEMORY_HALF, MEMORY_MARGIN, MEMORY_MAX_GAP = 2, 1.0, 8.0


def kernels(table):
    """sigma_b at 24 GHz and v_t of every category on D_GRID, NaN outside the
    sizes the category holds: two arrays (category, D)."""
    sb = np.array([curve(table, k, "sigma_b", D_GRID) for k in CATEGORIES])
    vt = np.array([curve(table, k, "v_t", D_GRID) for k in CATEGORIES])
    return sb, vt


def predict(N0, Lam, kern):
    """Z_k (dBZ), the covered share of D^6 N and V_k (m s-1) of every category
    for exponential distributions (N0, Lambda): three arrays (interval, category)."""
    sb, vt = kern
    N = np.atleast_1d(N0)[:, None] * np.exp(-np.atleast_1d(Lam)[:, None] * D_GRID) * DD
    N = np.where(np.isfinite(N) & (N > 0), N, 0.0)
    good = np.isfinite(sb) & (sb > 0)
    s = N @ np.where(good, sb, 0.0).T
    with np.errstate(divide="ignore", invalid="ignore"):
        ze = np.where(s > 0, 10.0 * np.log10(CONSTANT * s), np.nan)
        m6 = (N * D_GRID ** 6).sum(axis=1)[:, None]
        cov = np.where(m6 > 0, ((N * D_GRID ** 6) @ good.T) / m6, np.nan)
        g = np.isfinite(sb) & np.isfinite(vt)
        w = N @ np.where(g, sb, 0.0).T
        v = np.where(w > 0, (N @ np.where(g, sb * vt, 0.0).T) / w, np.nan)
    return ze, cov, v


def scales(table):
    """The two scales (sigma_Z in dB, sigma_v in m s-1): the instrumental half
    and, in quadrature, the median over the categories of the half-width of
    the 16-84 band of the category, itself the median over its sizes."""
    z, v = [], []
    for k in CATEGORIES:
        s = table[(table.category == k) & (table.band == "K")]
        z.append(np.nanmedian(0.5 * 10 * np.log10(s.sigma_b_p84 / s.sigma_b_p16)))
        v.append(np.nanmedian(0.5 * (s.v_t_p84 - s.v_t_p16)))
    return float(np.hypot(SIGMA_CAL, np.median(z))), float(np.hypot(SIGMA_BIN, np.median(v)))


def offset(ze, w0=W0):
    """w0 at each reflectivity (dBZ)."""
    return np.asarray(w0, float)[np.digitize(np.asarray(ze, float), W0_EDGES)]


def memory(score, times, half=MEMORY_HALF, margin=MEMORY_MARGIN, max_gap=MEMORY_MAX_GAP):
    """The category after the memory: in a centred window of +-half intervals
    the category with the lowest mean squared score, which takes over from the
    current one only if it wins by more than `margin` dB. A gap longer than
    `max_gap` minutes starts a new sequence. Returns the indices of the raw
    and of the retained category (-1 where none competes)."""
    r2 = np.asarray(score, float) ** 2
    t = pd.to_datetime(np.asarray(times)).values
    ok = np.isfinite(r2)
    raw = np.where(ok.any(axis=1), np.argmin(np.where(ok, r2, np.inf), axis=1), -1)
    seq = np.cumsum(np.r_[True, (t[1:] - t[:-1]) > np.timedelta64(int(max_gap * 60), "s")])
    out = np.full(len(t), -1)
    for s in np.unique(seq):
        pos = np.flatnonzero(seq == s)
        cur = -1
        for a, i in enumerate(pos):
            with np.errstate(invalid="ignore"):
                mu = np.nanmean(r2[pos[max(0, a - half):min(len(pos), a + half + 1)]], axis=0)
            if not np.isfinite(mu).any():
                out[i] = cur
                continue
            mu = np.where(np.isfinite(mu), mu, np.inf)
            best = int(np.argmin(mu))
            if cur < 0 or not np.isfinite(mu[cur]):
                cur = best
            elif best != cur and 10.0 * np.log10(np.sqrt(mu[cur]) / np.sqrt(mu[best])) > margin:
                cur = best
            out[i] = cur
    return raw, out


def pick(ze_k, cov_k, v_k, ze, v, times, sigmas, w0=W0):
    """Raw and retained category indices of a sequence of intervals: ze_k,
    cov_k and v_k (n, 9) from :func:`predict`, ze and v (n) of the MRR."""
    use = cov_k >= MIN_COVERED
    dz = np.where(use, ze_k - np.asarray(ze)[:, None], np.nan)
    dv = np.where(use, v_k - np.asarray(v)[:, None], np.nan) - offset(ze, w0)[:, None]
    return memory(0.5 * (np.abs(dz) / sigmas[0] + np.abs(dv) / sigmas[1]), times)


def fixed_point(ze_k, cov_k, v_k, ze, v, S, times, sigmas, start=W0, rounds=40):
    """w0 at its fixed point: the median of V_k - S per band of reflectivity
    on the categories the classifier retains with that w0."""
    band = np.digitize(np.asarray(ze, float), W0_EDGES)
    w = np.asarray(start, float)
    for _ in range(rounds):
        c = pick(ze_k, cov_k, v_k, ze, v, times, sigmas, w)[1]
        ok = (c >= 0) & np.isfinite(S)
        e = np.full(len(c), np.nan)
        e[ok] = v_k[np.flatnonzero(ok), c[ok]] - np.asarray(S)[ok]
        new = np.array([np.nanmedian(e[band == b]) for b in range(3)])
        if np.abs(new - w).max() < 1e-3:
            return new
        w = new
    return w
