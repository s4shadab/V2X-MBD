# V2X-MBD

Experiment code for misbehavior detection on the VeReMi Extension and VeReMi NextGen data sets.

## Setup

```bash
conda env create -f environment.yml      # or: pip install -r requirements.txt   (Python 3.12)
conda activate v2x-mbd
```
Download the data set as described in `data/README.md` and save it as `data/mixalldata_clean.csv`.
Hardware used: 16 CPU cores, 32 GB RAM, about 25 GB of free disk for the feature cache. No GPU is needed.

## Run

```bash
./run_all.sh          # Linux / macOS
run_all.bat           # Windows
```
All experiments together take most of a day on a 16-core desktop. Results are written to `results/`, and
`summary/` collects them into tables and plots in `summary/output/`. Every step caches its work and resumes
where it stopped if interrupted.

`results_paper/` holds the result files of one complete run of this code with the package versions listed in
`requirements.txt`, on VeReMi Extension and on the urban 2 AM and urban 7 AM subsets of VeReMi NextGen
(`--scenario InTAS_urban_7` for the second). `python summary/make_tables.py results_paper` collects them into
the summary tables. Local paths in `R00_config_main.json` and `R34_provenance.json` are given relative to the
repository root. `R89_nextgen_model_manifest.csv` lists the model files trained for the two NextGen scenarios with
their time of writing and SHA-256 value; each scenario has its own fifteen models.

Both NextGen scenarios can share one output folder: every cached table and model carries the scenario in its
file name. The cache of the main data file is tied to the SHA-256 of that file, which is computed again at every
start; a changed data file is refused. `exp26_dataset_coherence.py` tests whether the data file is one simulation
(Table S3).

Quick test on synthetic data (a few minutes per step):
```bash
python scripts/exp00_synthetic_data.py --out synthetic.csv --genuine 400 --per-attack 12
python scripts/exp01_linker_tests.py
python scripts/unit_tests.py
python scripts/exp02_policy_experiment.py --csv synthetic.csv --out results_smoke --split none --quick
python scripts/exp25_nextgen_audit.py --nextgen synthetic_nextgen --make-synthetic
python scripts/exp25_nextgen_audit.py --nextgen synthetic_nextgen --out results_smoke --quick
```

## Layout

| Folder | Contents |
|---|---|
| `scripts/` | `core.py` (shared code), `nn_models.py` (sequence and plausibility-check detectors), `nextgen.py` (VeReMi NextGen reader), `unit_tests.py` and the experiments `exp01` … `exp25` |
| `summary/` | `make_tables.py` and `make_figures.py` |
| `splits/` | `vehicle_split.csv`, the vehicle-disjoint 70/15/15 split (seed 42) |
| `results_paper/` | Result files of the complete run behind the paper; a new run writes to `results/`, which it creates |
| `data/` | Place the data set here (see `data/README.md`); `exp17` also reads the original VeReMi archive and `exp25` the VeReMi NextGen archives |

Seeds are fixed and the split file is included. Trained models depend on the package versions: with other
versions of XGBoost or PyTorch the results differ slightly (macro-F1 by up to about 0.01 in the main tables), so
`requirements.txt` pins the versions used for `results_paper/`.

## License

Code: MIT (see `LICENSE`). The data sets are distributed by their authors under their own terms.
