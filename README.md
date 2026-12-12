# snowhabit

What is falling, and how much of it, in the atmospheric column above a Micro Rain
Radar? The method of Roversi et al., *A categorisation of ice particles
resolvable by a Micro Rain Radar and disdrometer pair* (in preparation), at
Mario Zucchelli Station, Antarctica.

From the public archive of the Parsivel and the radar data it carries, the
package reproduces the classification of the record of the paper, its
snowfall at 105 m by year, and the microphysical product around six EarthCARE
overpasses.

## Run it

```
pip install -r requirements.txt
python classify_record.py path/to/parsivel
python column_overpasses.py path/to/parsivel path/to/output
```

The 47 monthly files of the 5 min Parsivel archive listed in
`data/parsivel_files.csv`, January 2021 to June 2025, are downloaded first
from version 1.0.2 of <https://doi.org/10.5281/zenodo.22922844>. They can
sit in any layout under the folder given to the scripts.

`classify_record.py` fits the size distribution of every 5 min interval in
which the MRR and the Parsivel both measure, picks the category of each, and
prints the share of each category, the offset w0 at its fixed point and the
snowfall at 105 m by year, in about a minute and a half.
`column_overpasses.py` classifies the record in the same way and then builds
the microphysical product around each overpass, one NetCDF per overpass, in about
three minutes. Both take `--verify` to check the files against their
checksums.

## What is in it

* `snowhabit.tables`: the tables of the nine categories and their
  interpolation; `snowhabit.databases` rebuilds them from the scattering
  archives.
* `snowhabit.parsivel`: the exponential fit of the size distribution of the
  Parsivel.
* `snowhabit.mrr`: the Doppler velocity of the MRR split into the
  sedimentation velocity and the air motion.
* `snowhabit.classify`: the category of each interval, from the reflectivity
  and the sedimentation velocity at the lowest gate.
* `snowhabit.record`: the classified record and its snowfall at 105 m.
* `snowhabit.column`: at each gate, the size distribution, the geophysical
  quantities and their uncertainty by component.
* `snowhabit.k2w`: the two moments of the MRR converted to 94 GHz.
* `snowhabit.product`: the microphysical product around an overpass.

The data:

* `data/mzs_mrr105_5min.nc`: the MRR at its lowest gate, 105 m above the
  radar, every 5 min from November 2019 to June 2025: the reflectivity, the
  Doppler velocity corrected for the tilt of the beam, its slowly varying
  part over 25 min, the correction applied, and the class of each interval
  by snowreach.
* `data/mzs_column_overpasses_1min.nc`: the MRR on every range gate from
  105 to 1050 m, every minute over 12 h around each of the six overpasses:
  reflectivity, Doppler velocity, spectral width, the correction of the tilt
  and the class of snowreach.
* `data/categories.csv`: the tables of the nine categories.
* `data/category_climatology.csv` and `data/slow_air_bound.csv`: two tables
  of the record of the station that the product uses where the Parsivel
  gives no category, and for the uncertainty of the slow air motion.
* `data/parsivel_files.csv`: the files of the Parsivel archive, with their
  checksums.

## Reproducing the published numbers

`classify_record.py` gives the classification of the paper interval by
interval: 19 652 intervals, of which 51.7 % `cluster`, 24.2 % `planar` and
9.8 % `density_mid` (Sect. 6.1), the offset at its fixed point 0.342, 0.441
and 0.470 m/s against the 0.34, 0.44 and 0.47 adopted (Sect. 4.2), and the
columns of the product and of the Parsivel of Table 4, 379 and 333 mm over
the record.

`column_overpasses.py` gives the product of Sect. 5.2 around the six
overpasses, with the reflectivity and the Doppler velocity converted to
94 GHz (Eq. 8) at every gate.

## The scattering archives

The tables of the categories are in `data/categories.csv`. The archives
they come from are not redistributed. With them downloaded,

```
python build_tables.py path/to/kuo path/to/arts
```

rebuilds the tables and prints their largest difference from those of the
package. It needs

* the three files of Kuo et al. (2016, doi:10.1175/JAMC-D-15-0130.1),
  `023.816GHz.h5`, `035.525GHz.h5` and `094.065GHz.h5`, from OpenSSP
  (<https://particlescattering.org/OpenSSP/>);
* the folder `SSD/TotallyRandom/Ice` of the single-scattering database of
  ARTS (Eriksson et al., 2018, doi:10.5194/essd-10-1301-2018);
* snowScatt (Ori et al., 2021, doi:10.5194/gmd-14-1511-2021), installed
  from <https://github.com/OPTIMICe-team/snowScatt>, which computes the
  aggregates of Maherndl et al. (2023) at a riming degree of 0.82 that
  enter `graupel`. snowScatt is under the GNU GPL v3, and snowhabit only
  calls it.

## Observations

The MRR-2 and Parsivel records of Mario Zucchelli Station are openly
available as monthly archives at 5 min:

* <https://doi.org/10.5281/zenodo.22923006> (MRR-2)
* <https://doi.org/10.5281/zenodo.22922844> (Parsivel)

The radar data of the package come from the daily files at 1 min behind
the MRR archive, processed with IMProToo (Maahn and Kollias, 2012) with the
gate at 105 m recovered, and carry the class of each interval by the rule
of snowreach (<https://doi.org/10.5281/zenodo.23087597>), whose noise the
method leaves out. The correction for the tilt of the beam follows the
technical report on the MRR record of the station (Roversi et al., in
preparation), with the wind of ERA5 scaled to that of the Eneide station of
the Italian Antarctic Meteo-Climatological Observatory
(<https://www.climantartide.it/>); the package carries the correction, not
the winds.

## At another station

The method is meant for any station with a vertically pointing radar and a
disdrometer side by side. Some of its constants are measured on the record
of Mario Zucchelli Station and are recomputed from the record of another
station: the offset w0 per band of reflectivity (`classify.W0`, with
`classify.fixed_point`), the floor of the sedimentation velocity
(`mrr.S_MIN`), the spread of the alignment of the categories
(`column.SD_V`), the bound of the slow air motion, the climatology of the
categories and the error of the persistence (`product.PERSIST_RMS`).

## Methods that are not ours

The package carries the method of the paper, and several of its parts come
from others. The code names them where they enter:

* the scattering archives of Kuo et al. (2016), ARTS (Eriksson et al., 2018)
  and snowScatt (Ori et al., 2021; Maherndl et al., 2023);
* the fall speed of Heymsfield and Westbrook (2010);
* the particle size and velocity distribution and the effective area of the
  Parsivel of Angulo-Martinez et al. (2018), and the mask of the fall speed
  of Atlas et al. (1973);
* the split of the Doppler velocity at fixed reflectivity after Protat and
  Williams (2011);
* the MRR spectra of IMProToo (Maahn and Kollias, 2012).

## Citing

`CITATION.cff` gives the paper, which is what to cite for the method, and the
package, which is what to cite for the code, by the DOI of the version used.

## Support

This is research code released alongside a paper. Questions and reports of
things that do not work are welcome through the issue tracker, and are
answered when the author can.

## Licence

BSD 3-Clause. See `LICENSE`. The data in `data/` are under CC BY 4.0.

## Acknowledgements

The package was assembled from the analysis code of the paper with Claude
Opus 5.5 (Anthropic), used through Claude Code: it extracted the method from
a larger working repository, wrote the command-line scripts and the
documentation, and checked the result against the production of the paper.
The methods are those of the paper, and the decisions about what to release
and the verification of the outcome are the author's.
