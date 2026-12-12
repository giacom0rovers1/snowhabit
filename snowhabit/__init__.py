"""snowhabit: the category of the falling snow and the microphysics of the column above a Micro Rain Radar.

The method of Roversi et al. (in preparation) at Mario Zucchelli Station:

* :mod:`snowhabit.tables` holds the tables of the nine snow categories, and
  :mod:`snowhabit.databases` rebuilds them from the scattering archives;
* :mod:`snowhabit.parsivel` fits the size distribution of the Parsivel;
* :mod:`snowhabit.mrr` splits the Doppler velocity of the MRR into
  sedimentation and air motion;
* :mod:`snowhabit.classify` picks the category of each interval;
* :mod:`snowhabit.record` classifies the record of the station and gives
  its snowfall at 105 m;
* :mod:`snowhabit.column` retrieves the size distribution and the
  geophysical quantities at each gate, with their uncertainty;
* :mod:`snowhabit.k2w` converts the two moments of the MRR to 94 GHz;
* :mod:`snowhabit.product` builds the microphysical product around an overpass.
"""

# snowhabit.databases is left out of the imports: it needs the archives
from . import classify, column, k2w, mrr, parsivel, product, record, tables  # noqa: F401

__all__ = ["classify", "column", "databases", "k2w", "mrr", "parsivel", "product", "record", "tables"]

__version__ = "1.0.2"
