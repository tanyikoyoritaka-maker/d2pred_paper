# ACAll retrospective lifetime-stratum audit

ACAll uses the 33 eligible contactors in the strict-v1 archive. Each physical device appears once in outer testing. Its 658 held-out prefixes per model and seed split into 338 from 17 ACSim devices with final lifetime below 1000 cycles and 320 from 16 ACCom devices with final lifetime at least 1000 cycles. Final lifetime was used for balance in the frozen folds and for retrospective reporting. A single selected predictor per architecture, fold and seed covered all test devices in that fold using DI-derived inputs.

| Scope | Devices | D2Pred RMSE | MAE | P90AE | Lowest-RMSE baseline | Baseline RMSE | D2Pred wins | Holm-adjusted Wilcoxon p |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| ACAll | 33 | 272.74 | 228.60 | 435.29 | PM2FN | 303.00 | 21 | 0.0507 |
| ACSim | 17 | 235.69 | 202.39 | 372.11 | PM2FN | 252.39 | 10 | 0.6121 |
| ACCom | 16 | 312.12 | 256.45 | 502.43 | TCN_BiGRU | 355.80 | 13 | 0.0269 |

Point metrics use cycles. Per-seed device errors are averaged within device and then equally across devices. The audit checked prediction endpoints, seeds, RUL labels, fold disjointness and the archived pooled scores. The subgroup Wilcoxon families are exploratory. Exact signed-rank p-values were verified by counting rank sums, then Holm-adjusted separately over ten contrasts in each scope.

The eight ablations and the 19 one-factor settings are regrouped from their pooled ACAll predictions. The manuscript shows every one-factor setting with all three metrics. The paired ablation audit reports eight RMSE contrasts with the Full model per scope, with exact Wilcoxon tests, Holm adjustment and paired device bootstrap intervals. The pooled contrasts agree with the archived ACAll statistics. [Paired ablation results](device_rmse_audit/acall_ablation_paired_rmse.csv)

The joint sensitivity grid selects each setting on all ACAll validation devices in the corresponding fold. Its ACSim and ACCom rows summarise the selected-setting test predictions. Stage results and uncertainty bands use the three-seed ensemble. The 33 ACAll validation radii match the frozen test bands before the lifetime split. The accompanying script rebuilds the analyses from the authorised downstream prediction archives. [Result manifest](device_rmse_audit/acall_strata_result_manifest.json) · [Rebuild script](device_rmse_audit/rebuild_acall_strata.py)
