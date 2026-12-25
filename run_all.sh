#!/usr/bin/env bash
# Runs every experiment. Most of a day on a 16-core desktop; every step resumes
# where it stopped if interrupted (re-run this script).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}

$PY scripts/exp01_linker_tests.py            # linker correctness tests (seconds)
$PY scripts/unit_tests.py                    # helper-function tests (seconds)
$PY scripts/exp15_pseudonym_behaviour.py
$PY scripts/exp02_policy_experiment.py
$PY scripts/exp03_linkability.py
$PY scripts/exp05_adaptive_attacks.py
$PY scripts/exp07_single_receivers.py
$PY scripts/exp06_kalman_frontend.py
$PY scripts/exp04_sensitivity.py
$PY scripts/exp08_road_map.py                # road-map check and traffic periods
$PY scripts/exp09_explanations.py
$PY scripts/exp10_runtime.py
$PY scripts/exp12_paired_tests.py            # paired tests for the main comparisons
$PY scripts/exp13_ablation_and_periods.py
$PY scripts/exp14_protocol_checks.py
$PY scripts/exp16_shortcut_audit.py           # shortcut audit across detector families
$PY scripts/exp18_cache_and_count_check.py   # bounded replay cache and distinct identity count
$PY scripts/exp19_seeds_and_unseen_policies.py        # training seeds, policy draws, unseen policies
$PY scripts/exp20_equivalence_and_vehicle_level.py    # equivalence test for linking, vehicle-level false alarms
$PY scripts/exp21_shortcut_cause.py                   # which attack classes induce the identity shortcut
$PY scripts/exp22_receiver_burst_loss.py              # correlated loss, receiver-level false alarms, confusion matrices
$PY scripts/exp23_deletion_replacement.py             # deletion test with two replacement rules
$PY scripts/exp24_bounded_runtime.py                  # complete detector as one stream with bounded state
$PY scripts/exp26_dataset_coherence.py                 # is the data file one coherent simulation?
[ -f data/nextgen/InTAS_urban_2.zip ] && $PY scripts/exp25_nextgen_audit.py --nextgen data/nextgen   # VeReMi NextGen
[ -f data/nextgen/InTAS_urban_7.zip ] && $PY scripts/exp25_nextgen_audit.py --nextgen data/nextgen --scenario InTAS_urban_7
$PY scripts/exp11_provenance.py              # provenance, data checks, payload recurrence, manifest

$PY summary/make_tables.py
$PY summary/make_figures.py
[ -f data/VeReMi_Dataset.zip ] && $PY scripts/exp17_veremi_receiver_intervals.py --data data/VeReMi_Dataset.zip
echo "Finished. Results: results/   Tables and figures: summary/output/"
