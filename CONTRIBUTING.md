# Contributing

Bug reports, documentation fixes and new code are all welcome.

## Reporting a bug

Open an issue on the
[issue tracker](https://github.com/Sea-Meets-the-Stars/llc4320-native-grid-preprocessing/issues).
Please include the command or YAML config you ran, the full traceback, and your
Python and package versions.

## Asking a question

Open an issue for anything that is not a bug. Before asking about data access or
credentials, see [docs/Data_Organization.md](docs/Data_Organization.md) and
[docs/nautilus/s3_DBOF.md](docs/nautilus/s3_DBOF.md), which cover which stores
are public and which need credentials.

## Setting up a development install

```bash
git clone https://github.com/Sea-Meets-the-Stars/llc4320-native-grid-preprocessing.git
cd llc4320-native-grid-preprocessing
conda create -n dbof python=3.12
conda activate dbof
pip install -e ".[test]"
```

A conda environment is recommended rather than plain pip, because several
dependencies pull in compiled geospatial libraries (Cartopy, pyproj,
pyresample) that are easier to install from conda-forge. Dependencies
themselves are declared in `pyproject.toml`.

## Running the tests

```bash
pytest tests/ --ignore=tests/test_zarr_to_netcdf.py
```

The offline suite needs no network and no credentials. Tests that touch real
data stores are skipped unless you pass `--run-integration`, and most of those
need credentials for the internal S3 bucket. The ones marked `osn` use the
public anonymous store and run for anyone. See
[docs/Testing.md](docs/Testing.md) for the details.

## Submitting changes

1. Branch from `main`.
2. Keep the offline test suite passing, and add tests covering new behaviour.
3. Update the relevant page in `docs/` if you change how something works.
4. Open a pull request saying what changed and why.

New grid, gradient or field code should come with a test against the synthetic
thirteen-face fixtures in `tests/synthetic_llc.py`, so that it can be verified
without touching a real data store.
