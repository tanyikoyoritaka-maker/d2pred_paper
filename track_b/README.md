# Track B comparator experiments

ACSim, ACAll and ACCom use 17, 33 and 16 held-out devices and 338, 658 and
320 endpoints, respectively. Each evaluation fits six local controls on
authorised scalar DI. The separately fitted comparisons replay the eleven
matching archived predictors, including D2Pred. ACSim and ACCom retain
the frozen lifetime membership used in the stratum-specific runs. The
derived pooled-stratum CSV also preserves the historical ACAll analysis.
The current manuscript uses the independent fits for the two group columns.

PRONOSTIA uses 16 held-out bearings and 289 test prefixes. PM2FN uses two vibration axes. The Weibull network uses horizontal vibration spectra and the authors' code. Both public comparators use the manuscript's frozen PRONOSTIA endpoints and RUL targets.

Methods, exact search spaces, parameter counts and fitting rules appear in the supplement and the `run_manifest.json` files. Each `search_trials.csv` records tested settings, selected checkpoint epochs, validation RMSE and parameter counts. Each `test_predictions.csv` and `validation_predictions.csv` records the selected disjoint-device forecasts for every fold and seed. `verification.json` records the replay checks. `acall_and_strata_summary.csv`, `pronostia_cross_input_summary.csv` and `separate_stratum_summary.csv` contain the fit summaries. Main Table 2 and Supplementary Table S5 report all six scalar controls together with D2Pred and the ten Track A baselines. The industrial replay script combines the ACAll and separately fitted task summaries with the Track A reference results. The native-input PRONOSTIA results appear in Main Table 10.

## Verify reported metrics and regenerate the LaTeX rows

Run from the package root with Python 3.11 and the dependencies in the run manifests.

```bash
PYTHONDONTWRITEBYTECODE=1 python track_b/summarise.py
```

The script checks endpoint and target keys, the minimum validation score for each fold and seed, the validation-prediction replay and the frozen industrial summaries. It regenerates the historical pooled-stratum rows, the separate-stratum rows and the current PRONOSTIA rows under `sections/`. The full author-checkpoint replay uses the separate command below.

## Refit the comparators

The `--workspace` argument is the experiment root containing the paths in each run manifest. The workspace needs the frozen AC and PRONOSTIA caches and prediction archives, the authorised AC DI for the scalar controls, the public PRONOSTIA acquisition files for the two native-input experiments and the existing scalar STL and token descriptor utilities. The manuscript package carries the run scripts, aligned prediction records and manifests. Retraining also requires those experiment inputs. The industrial experiment reads only unit ID, cycle, the frozen scalar HI supplied as DI, and the RUL label. The commands write to new, empty result directories. Use the CUDA and PyTorch versions in the manifest for matching GPU results.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1
python track_b/history/run_initial.py --workspace /path/to/experiment-root --output /tmp/track-b-acall --track scalar
python track_b/run.py --workspace /path/to/experiment-root --output /tmp/track-b-acsim --track scalar --ac-task ACSim
python track_b/run.py --workspace /path/to/experiment-root --output /tmp/track-b-accom --track scalar --ac-task ACCom
python track_b/history/run_r8.py --workspace /path/to/experiment-root --output /tmp/track-b-pm2fn --track native
git clone https://github.com/tvhahn/weibull-knowledge-informed-ml.git /tmp/weibull-author
git --git-dir=/tmp/weibull-author/.git --work-tree=/tmp/weibull-author checkout c430d4b710450a1661e528675a6c1ccc64bc98e2
python track_b/run_official_weibull.py --workspace /path/to/experiment-root --upstream /tmp/weibull-author --output /tmp/track-b-weibull
```

The author-code runner adds h5py 3.12.1 and seaborn 0.13.2. Its manifest specifies the pinned source, model checkpoint and test-array hashes. The two original author checkpoint RMSEs and MAEs match to six decimals on 3,350 processed test acquisitions. This check covers inference with the released weights. The device-matched experiment independently refits the two author profiles. [Author repository](https://github.com/tvhahn/weibull-knowledge-informed-ml/tree/c430d4b710450a1661e528675a6c1ccc64bc98e2) [Paper](https://doi.org/10.22215/jphm.v2i1.3162)

The PM2FN local implementation follows the published vibration window and branch topology. The paper describes same-condition training on the other bearings. The comparison here uses the manuscript's fixed device splits, with local choices for layers whose settings were unspecified. The publication and GitHub searches for PM2FN and its full method name yielded no verified author repository. Original Table 6 equivalence remains unverified. The initial two-rate trial results are archived in `history/`; the formal four-rate table includes a deterministic repeat of those candidates plus two smaller rates selected for testing after validation collapse in the pilot. The aggregate pilot test results played no role in candidate selection. [PM2FN paper](https://doi.org/10.1007/s10845-024-02399-y)

The formal searches comprise 324 scalar-control fits (108 each in ACAll, ACSim and ACCom), 36 PM2FN fits and 18 Weibull network fits. The 18 earlier PM2FN pilot fits are additional runs of settings repeated in the final grid. Original Track A reference rows use their archived fits.
