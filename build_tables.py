"""The tables of the categories rebuilt from the scattering archives, Sect. 3 and 4 of the paper.

    python build_tables.py path/to/kuo path/to/arts [--out categories.csv]

`kuo` holds the three files of Kuo et al. (2016) distributed through OpenSSP,
023.816GHz.h5, 035.525GHz.h5 and 094.065GHz.h5; `arts` the folder
SSD/TotallyRandom/Ice of the single-scattering database of ARTS. snowScatt
has to be installed (README). The script rebuilds the tables and prints, for
every column, the largest relative difference from data/categories.csv; with
--out it writes the tables it built. About ten minutes, most of them to read
the files of ARTS.
"""

import argparse
import warnings

import numpy as np

from snowhabit import databases, tables


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("kuo", help="folder with the three files of Kuo et al. (2016)")
    ap.add_argument("arts", help="the folder SSD/TotallyRandom/Ice of the database of ARTS")
    ap.add_argument("--out", help="CSV for the tables built")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    e = databases.entries(args.kuo, args.arts)
    print("entries per category and band:")
    print(e.groupby(["category", "band"]).size().unstack().to_string())
    new = databases.table(e)
    if args.out:
        new.to_csv(args.out, index=False)
    ref = tables.load()
    key = ["category", "band", "D_mm"]
    m = new.merge(ref, on=key, how="outer", suffixes=("", "_ref"), indicator=True)
    print("\nrows: built %d, in the package %d, in both %d" % (len(new), len(ref), (m._merge == "both").sum()))
    b = m[m._merge == "both"]
    worst = {c: (np.abs(b[c] / b[c + "_ref"] - 1)).groupby(b.category).max()
             for c in new.columns if c not in key}
    print("largest relative difference from data/categories.csv, and the categories above 1e-10:")
    for c, w in worst.items():
        above = {k: "%.1e" % x for k, x in w.items() if x > 1e-10}
        print("  %-16s %.1e  %s" % (c, w.max(), above if above else ""))


if __name__ == "__main__":
    main()
