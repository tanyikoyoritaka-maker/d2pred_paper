# Industrial contactor evaluations

The research team describes two test settings, a nominally linear degradation setting (ACSim) and a complex degradation setting (ACCom). The frozen experimental manifest assigns the 17 ACSim devices below 1,000 cycles and the 16 ACCom devices at or above 1,000 cycles. The DI statistics describe variation over two observation windows. The archive supports checking the lifetime-based membership. Checking pre-test assignment would require a device-level protocol record.

The current paper uses separate ACSim, ACAll and ACCom fits. ACSim and ACCom use their own development partitions, while ACAll is a directly fitted mixed-cohort evaluation on the same 33 devices. Each task uses three physical-device outer folds and three seeds. The matching test totals are 338, 658 and 320 endpoints. Archived results were re-aggregated from test predictions and checked against saved summaries. The replay also checked 24 ablation variants, 57 separate one-factor settings, the ACCom factorial selected held-out predictions, and the task-specific empirical bands. Training and validation prediction files in the experiment archives retain each task's scope. No historical result files were changed.

## Combined comparator table

`industrial_comparison.csv` contains D2Pred, ten Track A baselines, and
six Track B scalar-DI controls for each task. The replay checks the shared
D2Pred and PM2FN means and device counts in the Track A reference and Track B
summaries before assembling the comparison. The LaTeX table displays four
Track B controls and ranks the displayed methods on their unrounded means
within each task and metric. The paired comparison records retain the
ten-comparator Track A family. See `track_b/README.md` for the fitted-control
records and the separate PRONOSTIA comparison.

## Trajectory diagnostics

The replay reads the authorised HI field as the DI and checks the retained unit-cycle-DI table against each task's recorded hash. For each device and window, it computes population variance of DI, population variance of residuals from ordinary least-squares regression on cycle, linear-fit R-squared and the population standard deviation of first differences. One device contributes one value. The tabulated statistics are medians and interquartile ranges, separately for the full records and the common first 300 cycles. The fixed window makes the comparison less dependent on the complete-record length and also describes a different portion of each device's life. No trajectory statistic was used for fitting or reassignment.

## Replay

From the source package root, use the existing experiment workspace and Python environment.

```bash
PYTHONDONTWRITEBYTECODE=1 python industrial_evidence/rebuild.py --workspace /path/to/experiment-root --output /tmp/d2pred-industrial-replay
```

Use `--sections` with an empty scratch directory to emit the core LaTeX result rows. The packaged manifest maps replay inputs and outputs to SHA-256 values. The result files contain derived statistics and no restricted raw waveforms or raw-to-DI components.
