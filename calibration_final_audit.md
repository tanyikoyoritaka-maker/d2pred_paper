# Calibration audit and prediction-interval reliability

The active manuscript uses strict-v1 ACAll predictions and public_release_v2_20261112. The reconstruction reproduces 99 public radii, 5,313 public test bands and 33 ACAll radii. [Result manifest](calibration_audit/result_manifest.json)

## Source of the discrepancy

| Archive | Radius and interval artifacts | Verified aggregation |
|---|---|---|
| Historical mixed-public archive | d2pred_final/results/public_benchmark_final/seed_ensemble_predictions_with_intervals.csv. The helper computes the radius in memory before writing the test table. | The available helper in d2pred_final/run_ac_nested_gru_rerun.py retains outer fold and model and omits dataset in both the validation aggregation and radius lookup. The pooled quantile reproduces 99/99 archived radii. The dataset-specific quantile on those predictions reproduces 0/99 archived radii. |
| Selected public release | statistics/validation_radii.csv and statistics/prediction_intervals.csv under public_release_v2_20261112 | source_snapshot/finalize_public_strict_release.py computes and applies each radius using dataset, outer fold and model. The release includes different source runs from the historical archive. Both the main paper and supplement use the selected release for public point and band results. |
| Strict-v1 ACAll | main_comparison/ACAll/seed_ensemble_predictions_with_intervals.csv | Radii reproduce from the saved ACAll validation predictions. ACSim and ACCom partition the resulting test bands by lifetime. |

The historical shared values came from pooling validation residuals in memory. The dataset identifier survived in the test table and was omitted from the radius key. This mechanism reproduces the repeated values without copying any radius file. For the Full model, the pooled values by outer fold are 46.06, 34.94 and 27.97. The two dataset-specific reconstructions below use their respective prediction archives.

| Dataset | Corrected historical radii, folds 0 / 1 / 2 | Selected release radii, folds 0 / 1 / 2 |
|---|---:|---:|
| IMS | 19.85 / 24.57 / 19.51 | 39.89 / 33.74 / 20.54 |
| PRONOSTIA | 47.32 / 36.94 / 31.26 | 46.43 / 40.51 / 35.61 |
| XJTU-SY | 46.72 / 28.06 / 25.99 | 45.14 / 25.04 / 27.73 |

Values are normalised-RUL percentage points. The selected release radii are the ones used in the regenerated manuscript bands. [All historical radius comparisons](calibration_audit/historical_radius_comparison.csv) · [Selected release radii](calibration_audit/validation_radii.csv)

## Reconstruction and units

The prediction writer restores output units using the inner-training target scale before saving each seed's prediction. This scale was checked against the cached inner-training targets. Rebuilding the bands averages the saved predictions across seeds, computes the 0.95 empirical quantile of absolute validation-ensemble errors with linear interpolation, and applies the matching radius to each test centre. AC targets use operation cycles. Public targets use normalised-RUL percentage points. The reconstruction checks prediction keys, device-role separation, targets, centres, bounds, coverage, and widths.

MPIW uses the actual width after clipping the lower bound at zero. N-MPIW divides each width by the dataset- and fold-specific reporting scale before aggregation. The reporting scale uses the median inner-training device lifetime for AC and the median inner-training bearing target at its first forecast prefix for public benchmarks. Prefix-weighted results average test prefixes. Equal-device results average within device before averaging across devices. The older helper's mean width used the nominal value 2q. [Reference scales](calibration_audit/training_reference_scales.csv)

## Selected public results

| Dataset | PICP, prefix / device | MPIW, prefix / device | N-MPIW, prefix / device |
|---|---:|---:|---:|
| IMS | 0.833 / 0.833 | 58.99 / 58.99 | 0.629 / 0.629 |
| PRONOSTIA | 0.910 / 0.885 | 77.21 / 77.16 | 0.882 / 0.881 |
| XJTU-SY | 0.933 / 0.936 | 63.72 / 56.23 | 1.204 / 1.004 |

ACAll prefix-weighted and device-equal coverage is 0.929 and 0.928. With the same ACAll fold radii, coverage is 0.962 and 0.961 for ACSim, and 0.894 under both weightings for ACCom. Inner validation supports checkpoint selection and contains one to five devices per fold. A 0.95 split-conformal rank with one score per device requires at least 19 independent calibration devices for a finite order statistic. The paper reports validation-residual empirical uncertainty bands.

The main interval table and Supplementary Tables S12, S18, S22, S23 and S29 have been verified against the reconstruction. Table S22 now includes stage-specific widths and normalised widths under both weightings. In the current layout, Supplementary Tables S5–S7 contain point-prediction results. [Test bands](calibration_audit/prediction_intervals.csv) · [Public stage results](calibration_audit/stage_intervals.csv) · [AC stage results](calibration_audit/strict_ac_stage_intervals.csv)

## Point predictions and reproducibility

Point metrics are computed from the per-seed prediction tables. The ACAll and public point means match their archives. The ACSim and ACCom point estimates are computed from the ACAll held-out predictions. [Verified point means](calibration_audit/point_metrics_recheck.csv)

The ACAll replay uses NumPy, pandas, SciPy and PyTorch. Run it on a working copy of the package to rebuild its tables.

    python device_rmse_audit/rebuild_acall_strata.py /path/to/D2Pred /path/to/working/package

The result manifest includes the input and generated SHA-256 values. The manuscript package's SHA256SUMS covers the rebuilt PDFs, LaTeX sources and audit outputs.
