"""The two moments of the MRR converted to 94 GHz with the category (Eq. 18 of the paper).

    Ze_94 = Ze + Z_k^94(Lambda) - Z_k(Lambda),
    V_94  = V + V_k^94(Lambda) - V_k(Lambda),

with Z_k and V_k the reflectivity and the fall speed weighted by the
backscatter of the category at 24 GHz, Z_k^94 and V_k^94 the same at
94 GHz, and Lambda the slope of the size distribution of the gate
(:func:`snowhabit.column.retrieve`). The difference of reflectivities does
not depend on N0. The moments are converted, not the spectrum bin by bin: a
symmetric broadening by the air changes neither the power nor the mean
velocity of a spectrum (Sect. 7.3). V keeps the air motion, which the CPR
measures too.

The reflectivity at 94 GHz is written with |K|^2 = 0.75 at 94.05 GHz, as in
the products of EarthCARE.
"""

import numpy as np

from .column import D_GRID, curves
from .tables import curve

WAVELENGTH = {"K": 299792458.0 / 24.15e9, "W": 299792458.0 / 94.05e9}
K2 = {"K": 0.92, "W": 0.75}
CONSTANT = {b: 1e18 * WAVELENGTH[b] ** 4 / (np.pi ** 5 * K2[b]) for b in WAVELENGTH}


class Category:
    """The spectral model of one category: sigma_b at 24 and 94 GHz and v_t on
    the diameters where all three are tabulated."""

    def __init__(self, table, category):
        _, _, v, sk = curves(table, category)
        sw = curve(table, category, "sigma_b", D_GRID, band="W")
        ok = np.isfinite(v) & np.isfinite(sk) & np.isfinite(sw)
        self.D, self.v, self.sk, self.sw = D_GRID[ok], v[ok], sk[ok], sw[ok]
        self.dD = np.gradient(self.D)

    def _w(self, lam, band):
        return np.exp(-lam * self.D) * self.dD * (self.sk if band == "K" else self.sw)

    def fall_speed(self, lam, band="K"):
        """V_k: the fall speed weighted by the backscatter, m s-1."""
        w = self._w(lam, band)
        return float(np.sum(w * self.v) / np.sum(w))

    def ratio(self, lam):
        """Z_k^94 - Z_k, dB."""
        return 10.0 * np.log10(CONSTANT["W"] * np.sum(self._w(lam, "W"))
                               / (CONSTANT["K"] * np.sum(self._w(lam, "K"))))

    def width(self, lam):
        """Spectral width of the category alone at 24 GHz, m s-1."""
        w = self._w(lam, "K")
        vb = np.sum(w * self.v) / np.sum(w)
        return float(np.sqrt(np.sum(w * (self.v - vb) ** 2) / np.sum(w)))


def convert(model, ze, v, lam):
    """Ze_94 (dBZ) and V_94 (m s-1) from Ze and V at 24 GHz, for a
    :class:`Category` and its Lambda."""
    if not np.isfinite(lam):
        return np.nan, np.nan
    return (ze + model.ratio(lam),
            v + model.fall_speed(lam, "W") - model.fall_speed(lam, "K"))
