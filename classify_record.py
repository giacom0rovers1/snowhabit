"""The category of every 5 min interval of the record, Sect. 5, 6 and 8 of the paper.

    python classify_record.py path/to/parsivel [--verify] [--out record.csv]

The folder holds the monthly files of the Parsivel listed in
data/parsivel_files.csv, in any layout. The MRR at 105 m is the record of the
package, data/mzs_mrr105_5min.nc. The script fits the size distribution of
every interval in which both instruments measure, picks the category with
the offset w0 of the paper, and prints the share of each category, the fixed
point of w0 on the record and the snowfall at 105 m by year (Table 7, without
the column of ERA5). With --out it writes the intervals as CSV.
"""

import argparse
import sys
import warnings

import pandas as pd

from snowhabit import classify, parsivel, record, tables


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("parsivel", help="folder with the monthly files of the Parsivel")
    ap.add_argument("--verify", action="store_true", help="check the files against their checksums")
    ap.add_argument("--out", help="CSV of the intervals")
    args = ap.parse_args(argv)

    paths, problems = parsivel.files(args.parsivel, verify=args.verify)
    if problems:
        print("\n".join(problems))
        sys.exit("%d files of the Parsivel are not usable" % len(problems))
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    d, _, _, w0, sig = record.classify_record(paths, tables.load())
    print("%d intervals, %s to %s" % (len(d), d.index.min(), d.index.max()))
    print("scales: %.2f dB, %.3f m/s" % sig)
    print("w0 at the fixed point: %s m/s (adopted %s)" % (" ".join("%.3f" % x for x in w0), classify.W0))
    share = d.category.value_counts(normalize=True).reindex(tables.CATEGORIES).fillna(0.0)
    print("\nshare of the intervals (%):")
    print((100 * share).round(1).to_string())
    t = record.annual(d)
    print("\nsnowfall at 105 m by year, mm w.e.:")
    print(t.round(0).astype(int).to_string())
    print("total: product %.0f, Parsivel %.0f" % (t["product"].sum(), t.parsivel.sum()))
    if args.out:
        d.to_csv(args.out, float_format="%.6g")


if __name__ == "__main__":
    main()
