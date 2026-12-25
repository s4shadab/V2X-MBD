@echo off
REM Runs every experiment (Windows). Most of a day on a 16-core desktop.
REM Every step resumes where it stopped if interrupted: run this file again.
cd /d %~dp0
if "%PYTHON%"=="" set PYTHON=python

%PYTHON% scripts\exp01_linker_tests.py || goto :fail
%PYTHON% scripts\unit_tests.py || goto :fail
%PYTHON% scripts\exp15_pseudonym_behaviour.py || goto :fail
%PYTHON% scripts\exp02_policy_experiment.py || goto :fail
%PYTHON% scripts\exp03_linkability.py || goto :fail
%PYTHON% scripts\exp05_adaptive_attacks.py || goto :fail
%PYTHON% scripts\exp07_single_receivers.py || goto :fail
%PYTHON% scripts\exp06_kalman_frontend.py || goto :fail
%PYTHON% scripts\exp04_sensitivity.py || goto :fail
%PYTHON% scripts\exp08_road_map.py || goto :fail
%PYTHON% scripts\exp09_explanations.py || goto :fail
%PYTHON% scripts\exp10_runtime.py || goto :fail
%PYTHON% scripts\exp12_paired_tests.py || goto :fail
%PYTHON% scripts\exp13_ablation_and_periods.py || goto :fail
%PYTHON% scripts\exp14_protocol_checks.py || goto :fail
%PYTHON% scripts\exp16_shortcut_audit.py || goto :fail
%PYTHON% scripts\exp18_cache_and_count_check.py || goto :fail
%PYTHON% scripts\exp19_seeds_and_unseen_policies.py || goto :fail
%PYTHON% scripts\exp20_equivalence_and_vehicle_level.py || goto :fail
%PYTHON% scripts\exp21_shortcut_cause.py || goto :fail
%PYTHON% scripts\exp22_receiver_burst_loss.py || goto :fail
%PYTHON% scripts\exp23_deletion_replacement.py || goto :fail
%PYTHON% scripts\exp24_bounded_runtime.py || goto :fail
%PYTHON% scripts\exp26_dataset_coherence.py || goto :fail
if exist data\nextgen\InTAS_urban_2.zip %PYTHON% scripts\exp25_nextgen_audit.py --nextgen data\nextgen || goto :fail
if exist data\nextgen\InTAS_urban_7.zip %PYTHON% scripts\exp25_nextgen_audit.py --nextgen data\nextgen --scenario InTAS_urban_7 || goto :fail
%PYTHON% scripts\exp11_provenance.py || goto :fail
%PYTHON% summary\make_tables.py || goto :fail
%PYTHON% summary\make_figures.py || goto :fail
if exist data\VeReMi_Dataset.zip %PYTHON% scripts\exp17_veremi_receiver_intervals.py --data data\VeReMi_Dataset.zip || goto :fail
echo Finished. Results: results\   Tables and figures: summary\output\
goto :eof
:fail
echo A step stopped with an error. Run run_all.bat again: finished steps are kept.
