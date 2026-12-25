# Dataset

The experiments use the combined CSV release of the mixed-attack scenario of **VeReMi Extension**
(Kamel et al., IEEE ICC 2020), published on Mendeley Data by Slama et al.: https://doi.org/10.17632/k62n4z9gdz.1 (v1, CC BY 4.0).

1. Download the combined CSV file (3,194,808 messages) from https://doi.org/10.17632/k62n4z9gdz.1.
2. Save it here as `data/mixalldata_clean.csv`.
3. Check the file before running:

| Property | Value |
|---|---|
| File | `mixalldata_clean.csv` |
| Size | 1,213,467,430 bytes |
| SHA-256 | `884e4567c39c1ee2560e09c48b7c6319baffab5a8ba5ff6149b071f8bfad9f1d` |
| Messages / vehicles | 3,194,808 / 24,663 |

```bash
sha256sum data/mixalldata_clean.csv            # Linux
shasum -a 256 data/mixalldata_clean.csv        # macOS
certutil -hashfile data\mixalldata_clean.csv SHA256   # Windows
```

The dataset is not redistributed in this repository.

## Original VeReMi (optional, for exp17)

`exp17_veremi_receiver_intervals.py` measures beacon intervals in the receiver logs of the original
**VeReMi** data set (van der Heijden et al., SecureComm 2018). Download `VeReMi_Dataset.zip` (3.6 GB) from
https://zenodo.org/records/20081895 and save it here, unopened, as `data/VeReMi_Dataset.zip`.

## VeReMi NextGen (optional, for exp25)

`exp25_nextgen_audit.py` uses the urban 2 AM subset of **VeReMi NextGen** (Hermann et al., IEEE VNC 2026),
https://doi.org/10.5281/zenodo.19665762. Download the unmodified archive `InTAS_urban_2.zip` and the 15 attack
archives `InTAS_urban_2_<attack>.zip` and save them, unopened, in `data/nextgen/`. If `InTAS_highway_2.zip` is
also placed there, the benchmark check covers the highway subset as well. For the urban 7 AM subset, add
`InTAS_urban_7.zip` and its 15 attack archives and run the script with `--scenario InTAS_urban_7`.
