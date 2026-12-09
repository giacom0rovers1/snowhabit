# Releasing

## Where the code lives

The working copy of this package is a folder inside the author's research
repository, where it sits next to the analysis it was extracted from. This
repository receives one commit per release, whose content is that folder as
it stands in the working repository. Nothing is edited here directly.

From the working repository, with `snowhabit` a remote pointing at this
repository (`git remote add snowhabit https://github.com/giacom0rovers1/snowhabit.git`
the first time):

```bash
git fetch snowhabit
parent=$(git rev-parse --verify -q snowhabit/main)     # empty before the first release
commit=$(git commit-tree HEAD:snowhabit ${parent:+-p $parent} -m "snowhabit X.Y.Z")
git push snowhabit $commit:refs/heads/main
```

The commit carries the tree of the folder at `HEAD` and has the previous
release as its parent, so the history of this repository is the sequence of
the releases.

## Repository metadata

The GitHub *About* field, capped at 350 characters:

> Frozen hydrometeor categories from three scattering archives, the category
> of each interval from a K-band Micro Rain Radar and a Parsivel, and the
> size distribution, ice water content, snowfall rate and 94 GHz moments of
> the column above, with their uncertainty, at Mario Zucchelli Station,
> Antarctica.

Topics: `snowfall`, `radar`, `antarctica`, `micro-rain-radar`, `disdrometer`,
`hydrometeor-classification`, `scattering`, `earthcare`, `xarray`.

## Cutting a release

Zenodo archives this repository on every GitHub release and mints a DOI for
it. The metadata come from `.zenodo.json`: the author and the contributors
with their ORCIDs, the licence, the keywords and the related identifiers.
The code has one author. The co-authors of the paper are listed as
contributors and are credited as authors through the paper, which
`CITATION.cff` names as the preferred citation.

1. Bump `__version__` in `snowhabit/__init__.py` and `version` in
   `.zenodo.json` and in `CITATION.cff`. The three must agree.
2. Update `CITATION.cff` if the author list or the status of the paper
   changed, and check the sections, equations and tables the code cites
   against the version of the paper the release goes with.
3. From a clean folder, install the requirements and run
   `classify_record.py --verify` and `column_overpasses.py --verify`: the
   first has to print the shares and the fixed point of Sect. 6 and the
   snowfall of Table 7, the second the product of Sect. 8. With snowScatt
   installed, `build_tables.py` has to reproduce `data/categories.csv`.
4. Commit the changes in the working repository and push the folder out as
   above.
5. On GitHub, draft a release with the tag `vX.Y.Z`. Zenodo ingests it and
   publishes a new version of the record, under the same concept DOI.
6. Put the new version DOI wherever it is cited, starting with the code and
   data availability of the paper.

The integration archives the repository as it stands at the tag, so anything
not committed is not in the deposit. That is why the data of the package are
tracked files, and why this folder carries a `.gitattributes` that keeps them
out of Git LFS: an LFS pointer would travel instead of the data.

## A record cannot be linked afterwards

Zenodo cannot attach a GitHub repository to a record that already exists. A
manual deposit and a release-born one are two records with two concept DOIs
and no way to merge them, so the package is deposited only through releases.
