# Dataset preparation

The paper uses the Paderborn University (PU) and HUST bearing datasets. Download the raw data directly from their providers and follow their terms:

- [Paderborn University Bearing DataCenter](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter): CC BY-NC 4.0; cite the data source and respect its noncommercial terms.
- [HUST bearing, Mendeley Data](https://data.mendeley.com/datasets/cbv7jyx4p9/1): CC BY 4.0. HUST is Hanoi University of Science and Technology.

No raw signals are distributed in this repository. Model window length is 4,096 samples. Paths below are examples; put new cache and audit outputs in an independent location.

## PU H1 profile and normalized cache

`pu_h1/H1_MODERATE80_metadata.zip` contains the six frozen metadata files required by the native training and cache-builder inputs. It does not include raw vibration signals. `pu_h1/profile_manifest.json` records exact member and archive SHA-256 values. Extract to a *new* directory:

```bash
python3 data_preparation/pu_h1/extract_metadata.py --output-parent /data/fed_kdsr/pu_profile
```

The result is `/data/fed_kdsr/pu_profile/H1_MODERATE80`. Obtain the PU MAT files and arrange them below a raw root matching the manifest's `relative_path` entries; for example `K001/N15_M07_F10_K001_1.mat`. The program verifies all required paths and the frozen metadata before building. The native reader accesses the `Y[6].Data` vibration channel.

The native cache recovery implementation is retained unmodified from the frozen P1-D5 implementation. Install NumPy, pandas, SciPy and, for MAT v7.3, h5py. Reserve at least 2.3 GiB. Run preflight and build:

```bash
python3 data_preparation/pu_h1/rebuild_cache.py --mode preflight \
  --profile-dir /data/fed_kdsr/pu_profile/H1_MODERATE80 \
  --raw-root /data/PUFull \
  --cache-root /data/fed_kdsr/pu_cache \
  --audit-root /data/fed_kdsr/pu_cache_audit

python3 data_preparation/pu_h1/rebuild_cache.py --mode build \
  --profile-dir /data/fed_kdsr/pu_profile/H1_MODERATE80 \
  --raw-root /data/PUFull \
  --cache-root /data/fed_kdsr/pu_cache \
  --audit-root /data/fed_kdsr/pu_cache_audit
```

Preflight checks required files; build recomputes the T0 training-only normalization statistics from raw records, verifies them against the frozen reference and uses the frozen mean/std to write the cache. A successful build reports `H1_CACHE_REBUILT_AND_SHA256_MATCHED`. The cache is `/data/fed_kdsr/pu_cache/5a3734d529e69334/development/windows_float32.dat`, with shape `[113756,4096]`, 1,863,778,304 bytes, and SHA-256 `becf07f49dc79465561d704ffb29f83d414c769cf9261f3744213bcb99d426f1`. Pass that file and profile to the experiment runner. Data construction is separate from training and does not require PyTorch or CUDA.

`python3 data_preparation/pu_h1/selftest.py` exercises the native reader and cache logic with synthetic MAT signals only; it does not read the PU dataset.

## HUST

Download and extract the provider's MAT files and pass their containing root as `--hust-data-root`. The original loader searches recursively by MAT basename and rejects duplicates. The paper's frozen partition files are in `sources/fed_kdsr/native/hust_mother/frozen/scheme1_partition.csv` and `scheme2_partition.csv`. Strict normalization uses only 2,400 T0 qualification-training windows. Native workers generate their own HUST cache under the chosen output root; run the worker preflight for structural and partition checks before training.
