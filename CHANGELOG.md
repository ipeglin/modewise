# Changelog

All notable changes to modewise. Versions follow [semantic versioning](https://semver.org); while
the major version is 0, minor versions may change the API.

## 0.3.0

Confound regression, a task GLM and general group statistics.

### Pipelines

- `regress` step: removes the mean, a linear trend, slow drifts (cosines below `high_pass_hz`) and
  confounds from every channel in one fit.
- `glm` step: task GLM with the canonical haemodynamic response and AR(1) noise, with betas and t per
  condition. `feature_table(..., "coefficients")` takes the betas to the group level.
- `timeseries_tsv` input: confounds and other time series from TSV files, with columns chosen by name
  or pattern.
- Steps can have optional inputs.
- Pipeline inputs stay in memory instead of being copied to the results folder, which makes result
  folders smaller.

### Statistics

- `test_glm`: any contrast of your own design matrix, with t for one row and F for several.
- `test_groups` takes more than two groups (F), and `welch=True` now works with covariates and with
  more than two groups.
- Exchangeability blocks: permute within blocks or exchange whole blocks, such as subjects with
  several runs.
- Variance groups: the v and G statistics of Winkler et al. (2014).
- Small permutation designs are enumerated completely, so their p-values are exact. They can differ
  slightly from 0.2.0.
- Reports name their statistic (`report.statistic`, `report.rank`), and `to_pandas` names the column
  after it: `t`, `F`, `v` or `G`. With `welch=True` this column was `t` and is now `v` or `G`.
- Fixed: constant features could get a small p-value; they now give NaN. Large offsets in the data
  could make permutation p-values too small.

### Documentation

- Method pages explain how each method works and list their references.
- New pages for confound regression and the task GLM.
- New case study: resting-state connectivity of patients and the general population, with head motion
  as a covariate. The faces case study also uses the task GLM.

## 0.2.0

The first public release.

### Methods

- Decompositions: VMD and noise-assisted MVMD (with a `uniform` start), EMD, EEMD, CEEMDAN and
  MEMD on one sifting engine, and the MODWT multiresolution analysis (25 wavelets). Methods that
  decompose each channel on its own keep per-channel centre frequencies.
- Functional connectivity (Pearson, phase locking value), per mode and per epoch.
- Power spectra (periodogram and Welch).
- NIfTI runs parcellated with label atlases at load time (nilearn-compatible).

### Analysis

- Regions: channel tables from several atlases, `select` and `region_average`.
- Cohorts: participants tables and feature tables (edges, mode power, band amplitude (ALFF and
  fALFF), block averages, or your own values), with pandas and TSV handover.
- Statistics: GLM permutation tests (groups, paired, correlation) with family-wise error, FDR and
  the network-based statistic.

### Pipelines

- `keep = false` keeps a step's outputs in memory instead of the results folder.
- Results folders store arrays in chunks of a few megabytes: writes are about 30 times faster.
  Folders from 0.1.0 still read.

### Documentation

- A documentation site with getting-started pages for Python, Rust and the command line, a user
  guide, method pages with their sources and evidence, a generated operation reference
  (`modewise ops --json`, `modewise.operations()`), the Python and Rust APIs, an examples gallery,
  and pages and `llms.txt` for agents. All code in the docs runs in CI.
- Three case studies on public data reproduce published findings: frequency-specific amplitude
  (Zuo et al. 2010), faces against shapes in the amygdala (Hariri et al. 2002) and connectome
  fingerprinting (Finn et al. 2015).

## 0.1.0

MVMD and STFT, Hilbert and Morlet time–frequency maps, VLMD, epochs with an explicit
haemodynamic lag, the pipeline engine with content-addressed caching, datasets found by file
patterns, results folders with HDF5 export, the command line and the Python package.
