"""The microphysical product around the six EarthCARE overpasses of the paper, Sect. 5.2.

    python column_overpasses.py path/to/parsivel OUT [--verify]

The folder holds the monthly files of the Parsivel listed in
data/parsivel_files.csv. The script classifies the record (as
classify_record.py), then builds the product from the one-minute column of
the MRR in data/mzs_column_overpasses_1min.nc and writes one NetCDF per
overpass to OUT, MZS_column_<overpass>.nc.
"""

import argparse
import sys
import warnings
from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr

from snowhabit import column, parsivel, product, record, tables

COLUMN = Path(__file__).resolve().parent / "data" / "mzs_column_overpasses_1min.nc"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("parsivel", help="folder with the monthly files of the Parsivel")
    ap.add_argument("out", help="folder for the NetCDF of the product")
    ap.add_argument("--verify", action="store_true", help="check the files against their checksums")
    args = ap.parse_args(argv)

    paths, problems = parsivel.files(args.parsivel, verify=args.verify)
    if problems:
        print("\n".join(problems))
        sys.exit("%d files of the Parsivel are not usable" % len(problems))
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    table = tables.load()
    rec, counts, D, _, _ = record.classify_record(paths, table)
    print("record: %d intervals" % len(rec))
    tabs = column.model_tables(table)
    slow, clim = column.slow_air_bound(), product.Climatology()
    with netCDF4.Dataset(COLUMN) as nc:
        overpasses = list(nc.groups)
    for f in overpasses:
        with xr.open_dataset(COLUMN, group=f) as ds:
            p = product.build(ds.load(), rec, counts, D, table, tabs, slow, clim)
        p.attrs["overpass"] = f
        enc = {k: {"zlib": True, "complevel": 4} for k in p.data_vars if p[k].dtype != object}
        p.to_netcdf(out / ("MZS_column_%s.nc" % f), encoding=enc)
        src = p.class_source.values
        print("%s: %d intervals with a category (Parsivel %d, persistence %d, climatology %d), IWC on %d gates"
              % (f, int((src >= 0).sum()), int((src == 0).sum()), int((src == 1).sum()), int((src == 2).sum()),
                 int(np.isfinite(p.IWC).sum())), flush=True)


if __name__ == "__main__":
    main()
