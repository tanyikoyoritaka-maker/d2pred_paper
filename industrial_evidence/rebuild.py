"""Rebuild industrial results from each frozen fit, and profile the authorised DI."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "calibration_audit"))
from rebuild_bands import Inputs, assert_matches, read_scales, rebuild, reliability

TASKS = ("ACSim", "ACAll", "ACCom")
MODEL = "d2pred_expert_exact_v1"
METRICS = ["RMSE", "MAE", "P90AE"]
SCORES = {f"device_mean_{metric}_cycles": metric for metric in METRICS}
KEYS = ["outer_fold", "seed", "unit", "endpoint", "prefix_length", "true_rul_cycles"]
SEEDS = {17, 42, 73}
RNG_SEED = 20260915
TRACK_A = ("CNN", "DAG_network", "PM2FN", "Transformer", "TCN_BiGRU", "KGHM",
           "ATCN", "MDFA", "SBi_Transformer", "Attn_ResDSCNN")
TRACK_B = {
    "lstm": "LSTM (raw DI)",
    "gru": "GRU (raw DI)",
    "moving_average": "Moving average",
    "stl": "Rolling-prefix STL",
    "binary_segmentation": "Binary segmentation",
    "one_token": "One residual token",
}
TRACK_B_SUMMARIES = ("acall_and_strata_summary.csv", "separate_stratum_summary.csv")
VARIANTS = {
    "no_wiener": "w/o Wiener mean", "no_stl": "w/o STL",
    "no_autoencoder_fusion": "w/o trend fusion", "no_dwc": "w/o DWC",
    "no_edc": "w/o EDC", "no_decomposition": "w/o decomposition",
    "no_fusion": "w/o attention fusion", "no_aep": "w/o AEP",
}
FACTORS = {
    "gamma": (r"\(\gamma\)", 2.5), "minimum_segment_length": (r"\(m\)", 8),
    "maximum_change_points": (r"\(K_{cp}\)", 15), "maximum_tokens": (r"\(K\)", 16),
    "prefix_start": ("Start", 30), "prefix_stride": ("Stride", 20), "maximum_prefixes": ("Prefix cap", 20),
}


def metric_table(frame, keys):
    residual = frame["predicted_rul_cycles"] - frame["true_rul_cycles"]
    grouped = frame.assign(squared=residual.pow(2), absolute=residual.abs()).groupby(keys)
    values = grouped.agg(RMSE=("squared", "mean"), MAE=("absolute", "mean"))
    values["RMSE"] = np.sqrt(values["RMSE"])
    values["P90AE"] = grouped["absolute"].quantile(.9)
    return values


def device_scores(frame):
    return metric_table(frame, ["model", "unit", "seed"]).groupby(level=["model", "unit"]).mean()


def ci(values):
    generator = np.random.default_rng(RNG_SEED)
    draws = generator.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
    return tuple(np.quantile(draws, [.025, .975]))


def label(name):
    if name == MODEL:
        return r"\DtwoPred{}"
    return name.replace("_", r"\_")


def highlights(value, ranking, decimals=2):
    raw = f"{value:.{decimals}f}"
    rank = sorted(set(ranking))[0:2]
    if value == rank[0]:
        return rf"\textbf{{{raw}}}"
    if len(rank) > 1 and value == rank[1]:
        return rf"\underline{{{raw}}}"
    return raw


def row(cells):
    return " & ".join(map(str, cells)) + r" \\"


def save_rows(destination, name, rows):
    (destination / name).write_text("\n".join(rows) + "\n")


def check_keys(predictions, fold_manifest):
    assert set(predictions["seed"]) == SEEDS
    assert not predictions.duplicated(["model", *KEYS[:-1]]).any()
    assert np.isfinite(predictions["predicted_rul_cycles"]).all()
    for fold in fold_manifest:
        part = predictions[predictions["outer_fold"] == fold["outer_fold"]]
        assert set(part["unit"]) == set(fold["test_units"])
        assert not set(fold["test_units"]) & (set(fold["train_units"]) | set(fold["validation_units"]))
    for _, model in predictions.groupby("model"):
        assert model.groupby(["outer_fold", "unit", "endpoint"])["seed"].nunique().eq(3).all()


def read_main(inputs, result, task):
    folder = result / "main_comparison" / task
    folds = inputs.json(folder / "folds.json")
    frame = inputs.csv(folder / "test_predictions.csv")
    assert frame["group"].eq(task).all() and frame["role"].eq("test").all()
    check_keys(frame, folds)
    manifest = inputs.json(folder / "strict_two_stage_manifest.json")
    canonical = json.dumps(folds, sort_keys=True, separators=(",", ":")).encode()
    assert manifest["folds_sha256"] == hashlib.sha256(canonical).hexdigest()
    scores = device_scores(frame)
    archived = inputs.csv(folder / "summary_metrics.csv").set_index("model").rename(columns=SCORES)
    means = scores.groupby(level="model").mean()
    np.testing.assert_allclose(means.loc[archived.index], archived[METRICS], rtol=0., atol=1e-8)
    return folder, frame, scores, archived, folds, manifest


def holm(values):
    ordered = np.argsort(values)
    adjusted = np.maximum.accumulate(values[ordered] * np.arange(len(ordered), 0, -1))
    result = np.empty_like(values)
    result[ordered] = adjusted.clip(0, 1)
    return result


def pair_metrics(scores, reference):
    base = scores.xs(reference, level="model")["RMSE"]
    summary = []
    for name in scores.index.unique("model").drop(reference):
        difference = scores.xs(name, level="model")["RMSE"] - base
        assert np.isfinite(difference).all()
        low, high = ci(difference)
        test = wilcoxon(difference, method="exact")
        summary.append(dict(comparison=name, devices=len(base), reference_RMSE=base.mean(),
                            comparison_RMSE=base.mean()+difference.mean(), mean=difference.mean(),
                            median=difference.median(), CI_low=low, CI_high=high,
                            wins=int(difference.gt(0).sum()), losses=int(difference.lt(0).sum()),
                            ties=int(difference.eq(0).sum()), W=test.statistic, p=test.pvalue))
    paired = pd.DataFrame(summary)
    paired["holm_p"] = holm(paired["p"].to_numpy())
    return paired


def performance_rows(panel, order, col_labels=None):
    by_task = {task: panel.loc[task] for task in TASKS}
    for model in order:
        cells = [highlights(by_task[task].at[model, metric], by_task[task][metric])
                 for task in TASKS for metric in METRICS]
        yield row([(col_labels or {}).get(model, label(model)), *cells])


def combined_comparison(track_a):
    reference = track_a.rename(columns={"num_test_devices": "devices"})
    fields = ["task", "model", "devices", *METRICS]
    reference = reference[fields]
    pooled, separate = [pd.read_csv(PACKAGE / "track_b" / name) for name in TRACK_B_SUMMARIES]
    scalar = pd.concat([pooled.loc[pooled["task"].eq("ACAll")],
                        separate.loc[separate["task"].isin(("ACSim", "ACCom"))]])
    matched = scalar[scalar["model"].isin((MODEL, "PM2FN"))].set_index(["task", "model"])
    expected = reference.set_index(["task", "model"]).loc[matched.index]
    pd.testing.assert_frame_equal(matched[["devices", *METRICS]], expected,
                                  check_exact=False, atol=1e-9, rtol=0)
    controls = scalar.loc[scalar["model"].isin(TRACK_B), fields]
    assert len(controls) == len(TASKS) * len(TRACK_B)
    combined = pd.concat([reference, controls], ignore_index=True)
    combined["track"] = combined["model"].map({MODEL: "D2Pred", **dict.fromkeys(TRACK_A, "A"),
                                               **dict.fromkeys(TRACK_B, "B")})
    for task, scores in combined.groupby("task"):
        assert set(scores["model"]) == {MODEL, *TRACK_A, *TRACK_B}
        assert scores["model"].is_unique and scores["devices"].nunique() == 1, task
    return combined


def comparison_rows(table):
    shown_controls = [model for model in TRACK_B if model not in ("lstm", "moving_average")]
    shown = table["model"].isin((MODEL, *TRACK_A, *shown_controls))
    panel = table.loc[shown].set_index(["task", "model"])
    yield from performance_rows(panel, (MODEL,))
    yield r"\addlinespace[2pt]"
    yield row([r"\multicolumn{10}{@{}l}{\textit{Track A architecture baselines}}"])
    yield from performance_rows(panel, TRACK_A)
    yield r"\addlinespace[2pt]"
    yield row([r"\multicolumn{10}{@{}l}{\textit{Track B scalar-DI controls}}"])
    yield from performance_rows(panel, shown_controls, TRACK_B)
    yield r"\bottomrule"


def trajectory_profile(inputs, workspace, manifest, task_units):
    grouping = inputs.csv(workspace / "d2pred_code_store/protocols/group_manifest.csv")
    assert set(grouping["unit"]) == task_units["ACAll"]
    di_path = workspace / "d2pred_code_store/data/DI/DI_df.csv"
    di = inputs.read(di_path, lambda p: pd.read_csv(p, usecols=["unit", "time_cycles", "HI"]))
    di = di.astype({"unit": int}).rename(columns={"time_cycles": "cycle", "HI": "DI"})
    for task in TASKS:
        candidate = di[di["unit"].isin(task_units[task])]
        digest = hashlib.sha256(pd.util.hash_pandas_object(
            candidate[["unit", "cycle", "DI"]], index=False).values.tobytes()).hexdigest()
        assert manifest[task]["di_source_sha256"] == digest
    data = di.merge(grouping[["unit", "group", "lifetime", "grouping_reason"]],
                    on="unit", validate="many_to_one")
    values = []
    for (group, unit), records in data.sort_values("cycle").groupby(["group", "unit"]):
        assert unit in task_units[group]
        assert records["cycle"].max() == records["lifetime"].iloc[0]
        assert ((group == "ACSim") == (records["lifetime"].iloc[0] < 1000))
        for window, points in (("complete", records), ("first_300_cycles", records.iloc[:300])):
            cycles, signal = points["cycle"].to_numpy(), points["DI"].to_numpy()
            assert np.array_equal(cycles, np.arange(1, len(cycles) + 1))
            if window == "first_300_cycles":
                assert len(cycles) == 300
            line = np.polyval(np.polyfit(cycles, signal, 1), cycles)
            variance, error = np.var(signal), np.var(signal - line)
            values.append(dict(task=group, unit=unit, window=window, samples=len(cycles),
                               DI_variance=variance, detrended_variance=error, linear_R2=1-error/variance,
                               difference_SD=np.std(np.diff(signal))))
    return pd.DataFrame(values)


def main(workspace, destination, sections):
    result = workspace / "d2pred_code_store/results/two_stage_strict_v1"
    inputs = Inputs()
    outputs, manifests, units = {}, {}, {}
    main_summaries, main_pairs, ablation_scores, ablation_pairs, sensitivity_scores = {}, {}, {}, {}, {}
    main_keys = {}
    device_metrics, stage_metrics, stage_pairs, lead_results = [], [], [], []
    ac_radii, ac_bands, ac_scales = [], [], []
    sensitivity_archive = inputs.csv(result / "sensitivity/sensitivity_summary.csv")
    ablation_archive = inputs.csv(result / "metrics/ablation_summary.csv")
    for task in TASKS:
        folder, predictions, scores, main_summary, folds, manifest = read_main(inputs, result, task)
        primary = predictions.loc[predictions["model"].eq(MODEL)]
        original = primary[KEYS].sort_values(KEYS).reset_index(drop=True)
        main_keys[task] = original
        units[task], manifests[task] = set(predictions["unit"]), manifest
        main_summaries[task] = main_summary
        pair = pair_metrics(scores, MODEL)
        main_pairs[task] = pair
        device_metrics.append(scores.assign(task=task).reset_index())
        archived_tests = inputs.csv(result / "statistics/main_comparison_paired_holm.csv")
        expected = archived_tests[archived_tests["dataset"] == task]
        assert_matches(pair, expected.rename(columns={"p_value":"p","holm_adjusted_p":"holm_p"}),
                       ["comparison"], ["p", "holm_p"])
        best = main_summary.drop(index=MODEL)["RMSE"].idxmin()

        validation = inputs.csv(folder / "validation_predictions.csv")
        caches = {(task, fold): folder / "cache" / f"outer_fold_{fold}_rows.pt" for fold in range(3)}
        scales = read_scales(inputs, caches, validation, predictions, public=False)
        radii, bands = rebuild(validation, predictions, scales, public=False)
        old_bands = inputs.csv(folder / "seed_ensemble_predictions_with_intervals.csv").rename(
            columns={"calibration_radius":"radius", "interval_low":"lower", "interval_high":"upper",
                     "true_rul_cycles":"target", "ensemble_prediction":"prediction"})
        assert_matches(bands, old_bands, ["group","outer_fold","model","unit","endpoint"],
                       ["target","prediction","radius","lower","upper","covered"])
        ac_radii.append(radii)
        ac_bands.append(bands)
        ac_scales.append(scales)
        phase = metric_table(bands.rename(columns={"prediction":"predicted_rul_cycles","target":"true_rul_cycles"}),
                             ["model", "stage", "unit"]).reset_index()
        stage_metrics.append(phase.assign(task=task))
        for name, group in phase.groupby("stage"):
            base = group[group["model"] == MODEL].set_index("unit")
            comp = group[group["model"] == best].set_index("unit")
            delta = comp["RMSE"] - base["RMSE"]
            assert np.isfinite(delta).all()
            stage_pairs.append(dict(task=task, stage=name, baseline=best, devices=len(delta),
                                    mean=delta.mean(), median=delta.median(), wins=int(delta.gt(0).sum()),
                                    losses=int(delta.lt(0).sum())))
        for (name, model_bands) in bands[bands["model"].isin([MODEL,best])].groupby("model"):
            errors = model_bands.assign(absolute=(model_bands["target"]-model_bands["prediction"]).abs())
            for lead in (200, 400):
                eligible = errors[errors["target"] >= lead]
                for tol in (100, 200, 300):
                    lead_results.append(dict(task=task, model=name, lead=lead, tolerance=tol,
                                             eligible=eligible["unit"].nunique(),
                                             count=eligible.loc[eligible["absolute"] <= tol, "unit"].nunique()))

        components = [scores.xs(MODEL, level="model").assign(model=MODEL).reset_index()]
        for variant in VARIANTS:
            variant_predictions = inputs.csv(result / "ablations" / task / variant / "test_predictions.csv")
            check_keys(variant_predictions, folds)
            pd.testing.assert_frame_equal(variant_predictions[KEYS].sort_values(KEYS).reset_index(drop=True),
                                          original, check_dtype=False)
            per_device = device_scores(variant_predictions).reset_index().assign(model=variant)
            components.append(per_device)
        components = pd.concat(components).set_index(["model","unit"])
        means = components.groupby(level="model").mean()
        expected = ablation_archive[ablation_archive["dataset"] == task].set_index("variant").rename(columns=SCORES)
        np.testing.assert_allclose(means.loc[expected.index], expected[METRICS], rtol=0., atol=1e-8)
        ablation_scores[task] = means
        rel = pair_metrics(components, MODEL)
        expected = inputs.csv(result / "statistics/ablation_full_paired_holm.csv").query("dataset == @task")
        assert_matches(rel, expected.rename(columns={"variant":"comparison","p_value":"p","holm_adjusted_p":"holm_p"}),
                       ["comparison"], ["p","holm_p"])
        ablation_pairs[task] = rel

        settings = []
        subset = sensitivity_archive[sensitivity_archive["dataset"] == task]
        assert len(subset) == 19 and subset["predictor_runs"].eq(9).all()
        for setting in subset.to_dict("records"):
            factor, value = setting["factor"], setting["value"]
            suffix = f"{value:.1f}".replace(".", "p") if factor == "gamma" else str(int(value))
            home = result / "sensitivity" / task / f"{factor}_{suffix}"
            status = inputs.json(home / "run_status.json")
            assert status["status"] == "VERIFIED_COMPLETED" and status["predictor_runs"] == 9
            setting_predictions = inputs.csv(home / "test_predictions.csv")
            check_keys(setting_predictions, folds)
            if not factor.startswith("prefix_") and factor != "maximum_prefixes":
                pd.testing.assert_frame_equal(setting_predictions[KEYS].sort_values(KEYS).reset_index(drop=True),
                                              original, check_dtype=False)
            per_device = device_scores(setting_predictions)
            means = per_device.mean()
            low, high = ci(per_device["RMSE"])
            for source, dest in SCORES.items():
                np.testing.assert_allclose(means[dest], setting[source], atol=1e-8, rtol=0.)
            np.testing.assert_allclose([low,high],
                                       [setting["RMSE_95CI_low"],setting["RMSE_95CI_high"]], atol=1e-8, rtol=0.)
            settings.append(dict(factor=factor,value=value,default=False,**means.to_dict(),low=low,high=high))
        full = main_summary.loc[MODEL]
        for factor, (_, value) in FACTORS.items():
            settings.append(dict(factor=factor,value=value,default=True,**full[METRICS].to_dict(),
                                 low=full["RMSE_95CI_low"],high=full["RMSE_95CI_high"]))
        sensitivity_scores[task] = pd.DataFrame(settings).set_index(["factor","value"]).sort_index()

    assert units["ACSim"].isdisjoint(units["ACCom"])
    assert units["ACSim"].union(units["ACCom"]) == units["ACAll"]
    profile = trajectory_profile(inputs, workspace, manifests, units)
    outputs["DI_trajectory_features.csv"] = profile
    diagnostic = ["DI_variance", "detrended_variance", "linear_R2", "difference_SD"]
    quantiles = profile.groupby(["window","task"])[diagnostic].quantile([.25,.5,.75])
    outputs["DI_trajectory_quantiles.csv"] = quantiles.reset_index(names=["window","task","quantile"])
    outputs["main_comparison.csv"] = pd.concat(main_summaries,names=["task","model"]).reset_index()
    outputs["industrial_comparison.csv"] = combined_comparison(outputs["main_comparison.csv"])
    outputs["main_paired.csv"] = pd.concat(main_pairs,names=["task"]).reset_index(level=0).reset_index(drop=True)
    outputs["device_metrics.csv"] = pd.concat(device_metrics)
    outputs["ablation.csv"] = pd.concat(ablation_scores,names=["task","model"]).reset_index()
    outputs["ablation_paired.csv"] = pd.concat(ablation_pairs,names=["task"]).reset_index(level=0).reset_index(drop=True)
    outputs["one_factor.csv"] = pd.concat(sensitivity_scores,names=["task","factor","value"]).reset_index()
    outputs["stage_device_metrics.csv"] = pd.concat(stage_metrics)
    outputs["stage_paired.csv"] = pd.DataFrame(stage_pairs)
    outputs["early_error_tolerance.csv"] = pd.DataFrame(lead_results)
    outputs["validation_radii.csv"] = pd.concat(ac_radii)
    outputs["training_reference_scales.csv"] = pd.concat(ac_scales)
    combined_bands = pd.concat(ac_bands)
    outputs["interval_summary.csv"] = reliability(combined_bands)
    outputs["stage_intervals.csv"] = reliability(combined_bands, by_stage=True)
    phase_summary = outputs["stage_device_metrics.csv"].groupby(["task","stage","model"])[METRICS].mean().reset_index()
    outputs["stage_summary.csv"] = phase_summary
    outputs.update(factorial_results(inputs, workspace, main_keys, manifests))

    destination.mkdir(exist_ok=True, parents=True)
    for name, frame in outputs.items():
        frame.to_csv(destination / name, index=False)
    if sections is not None:
        save_rows(sections, "industrial_baseline_rows.tex",
                  comparison_rows(outputs["industrial_comparison.csv"]))
        save_rows(sections,"industrial_ablation_rows.tex",[*performance_rows(pd.concat(ablation_scores),
                  (MODEL,*VARIANTS),{MODEL:r"Full \DtwoPred",**VARIANTS}),r"\bottomrule"])
        sensitivity_rows(sections, sensitivity_scores)
        generate_detail_rows(sections, outputs)
    def sha(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream,"sha256").hexdigest()
    audit = {"grouping_record": "Archived manifest uses final lifetime cutoff; no pre-test device-to-setting log was available for this audit.",
             "tasks": {task: {"devices":len(units[task]),"fold_manifest_sha256":manifests[task]["folds_sha256"],
                              "DI_table_sha256":manifests[task]["di_source_sha256"]} for task in TASKS},
             "reanalysis_only": True, "replayed_ablation_variants":24, "replayed_one_factor_settings":57,
             "inputs": {path.relative_to(workspace).as_posix(): value for path,value in inputs.hashes.items()},
              "packaged_inputs": {f"track_b/{name}": sha(PACKAGE / "track_b" / name)
                                 for name in TRACK_B_SUMMARIES},
             "outputs": {name:sha(destination / name) for name in outputs}, "script_sha256":sha(Path(__file__))}
    (destination / "result_manifest.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(profile.groupby(["window","task"])[diagnostic].median().round(6).to_string())
    print(outputs["main_paired.csv"].sort_values("comparison_RMSE").groupby("task").head(1).to_string(index=False))


def factorial_results(inputs, workspace, main_keys, manifests):
    source = workspace / "eaaipaper/generated/final_mandatory_evidence"
    cells = inputs.csv(source / "factorial_validation_cells.csv")
    archived = inputs.csv(source / "factorial_selected_test_summary.csv")
    for task in ("ACAll","ACCom"):
        task_cells = cells.loc[cells["task"].eq(task)]
        assert len(task_cells) == 45
        expected = archived.loc[archived["task"].eq(task) & archived["fold"].ne("pooled")]
        for record in expected.to_dict("records"):
            fold = int(record["fold"])
            fold_cells = task_cells[task_cells["fold"] == fold].sort_values(["RMSE_cycles","K_cp","K"])
            chosen = fold_cells.iloc[0]
            assert (chosen.K_cp,chosen.K) == (record["K_cp"],record["K"])
            np.testing.assert_allclose(chosen.RMSE_cycles,record["validation_RMSE_cycles"])
    accom_runs = ("ACCom","ACCom_fold_1","ACCom_fold_2_resume")
    selected = []
    for fold, home in enumerate(accom_runs):
        path = source / home
        protocol = inputs.json(path / "protocol.json")
        assert protocol["task"] == "ACCom"
        assert protocol["fold_manifest_sha256"] == manifests["ACCom"]["folds_sha256"]
        assert protocol["di_rows_sha256"] == manifests["ACCom"]["di_source_sha256"]
        frame = inputs.csv(path / f"selected_test_fold_{fold}.csv")
        original = main_keys["ACCom"]
        pd.testing.assert_frame_equal(frame[KEYS].sort_values(KEYS).reset_index(drop=True),
                                      original.loc[original["outer_fold"].eq(fold)].reset_index(drop=True),
                                      check_dtype=False)
        selected.append(frame)
        expected = archived.loc[archived["task"].eq("ACCom") & archived["fold"].eq(str(fold))].iloc[0]
        np.testing.assert_allclose(device_scores(frame).mean()[METRICS],
                                   expected[[metric+"_cycles" for metric in METRICS]].astype(float))
    result = device_scores(pd.concat(selected))
    expected = archived.loc[archived["task"].eq("ACCom") & archived["fold"].eq("pooled")].iloc[0]
    np.testing.assert_allclose(result.mean()[METRICS],
                               expected[[metric+"_cycles" for metric in METRICS]].astype(float))
    means = cells.groupby(["task","K_cp","K"],as_index=False).mean(numeric_only=True).drop(columns=["fold"])
    return {"factorial_validation_cells.csv":cells,"factorial_validation_means.csv":means,
            "factorial_test_summary.csv":archived}


def generate_detail_rows(sections, outputs):
    main = outputs["main_comparison.csv"]
    effects = outputs["main_paired.csv"]
    best = {task: effects.loc[effects["task"].eq(task)].sort_values("comparison_RMSE").iloc[0] for task in TASKS}
    attributes = {
        "Paired devices": lambda r: r.devices,
        "Strongest Track A baseline": lambda r: label(r.comparison),
        r"Mean RMSE, \DtwoPred": lambda r: rf"\textbf{{{r.reference_RMSE:.2f}}}",
        "Mean RMSE, baseline": lambda r: rf"\underline{{{r.comparison_RMSE:.2f}}}",
        "Mean paired difference": lambda r: f"{r['mean']:.2f}",
        "Median paired difference": lambda r: f"{r['median']:.2f}",
        r"95\% CI for mean difference": lambda r: f"[{r.CI_low:.2f}, {r.CI_high:.2f}]",
        r"\DtwoPred{} wins / losses / ties": lambda r: f"{r.wins} / {r.losses} / {r.ties}",
        r"Wilcoxon $p$": lambda r: f"{r.p:.4f}",
        r"Holm-adjusted $p$": lambda r: f"{r.holm_p:.4f}",
    }
    save_rows(sections,"industrial_paired_rows.tex",
              [*[row([title, *(fmt(best[task]) for task in TASKS)]) for title,fmt in attributes.items()],r"\bottomrule"])
    values = outputs["DI_trajectory_quantiles.csv"]
    diagnostics = []
    for window,title in (("complete","Complete life"),("first_300_cycles","First 300 cycles")):
        for task in ("ACSim","ACCom"):
            part = values.loc[values["window"].eq(window) & values["task"].eq(task)].set_index("quantile")
            for index,(metric,name,decimals) in enumerate(
                    (("DI_variance","DI variance",3),("detrended_variance","Detrended variance",3),
                     ("linear_R2",r"Linear fit \(R^2\)",3),("difference_SD","First-difference SD",4))):
                if task == "ACSim":
                    other = values.loc[values["window"].eq(window) & values["task"].eq("ACCom")].set_index("quantile")
                    columns = [f"{q.at[.5,metric]:.{decimals}f} [{q.at[.25,metric]:.{decimals}f}, {q.at[.75,metric]:.{decimals}f}]"
                               for q in (part,other)]
                    diagnostics.append(row([title if index==0 else "",name,*columns]))
    save_rows(sections,"industrial_diagnostic_rows.tex",[*diagnostics,r"\bottomrule"])

    task_stage = ("early","middle","late")
    points = outputs["stage_summary.csv"].query("model == @MODEL").set_index(["task","stage"])
    bands = outputs["stage_intervals.csv"].query("model == @MODEL").set_index(["group","stage"])
    point_rows, stage_rows, phase_pairs = [], [], []
    for task in TASKS:
        for stage in task_stage:
            count = main.loc[main["task"].eq(task),"num_test_devices"].iloc[0]
            p = points.loc[task,stage]; b = bands.loc[task,stage]
            head = [task,stage.capitalize(),f"{int(b.devices)}/{int(count)}"]
            point_rows.append(row([*head,*(f"{p[k]:.2f}" for k in METRICS)]))
            stage_rows.append(row([*head,int(b.N),*(f"{p[k]:.2f}" for k in METRICS),
                                   f"{b.device_PICP:.3f}",f"{b.device_MPIW:.2f}",f"{b.device_N_MPIW:.3f}"]))
            r = outputs["stage_paired.csv"].set_index(["task","stage"]).loc[task,stage]
            phase_pairs.append(row([task,stage.capitalize(),label(r.baseline),r.devices,
                                    f"{r['mean']:.2f}",f"{r['median']:.2f}",r.wins,r.losses]))
    save_rows(sections,"industrial_point_stage_rows.tex",point_rows)
    save_rows(sections,"industrial_full_stage_rows.tex",stage_rows)
    save_rows(sections,"industrial_stage_pair_rows.tex",phase_pairs)
    coverage = outputs["interval_summary.csv"].query("model == @MODEL").set_index("group")
    save_rows(sections,"industrial_interval_rows.tex",[row([
        task,int(coverage.at[task,"N"]),*(f"{coverage.at[task,k]:.{d}f}" for k,d in
        (("PICP",3),("MPIW",2),("N_MPIW",3),("device_PICP",3),("device_MPIW",2),("device_N_MPIW",3)))
        ]) for task in TASKS])

    save_rows(sections,"industrial_wilcoxon_rows.tex",[*[row([
        task,label(r.comparison),r.devices,f"{r.mean:.2f}",f"{r.W:.1f}",f"{r.p:.4f}",f"{r.holm_p:.4f}"
        ]) for task in TASKS for r in effects.loc[effects["task"].eq(task)].itertuples()],r"\bottomrule"])
    paired_ablation = outputs["ablation_paired.csv"].set_index(["task","comparison"])
    save_rows(sections,"industrial_paired_ablation_rows.tex",[*[row([
        task,VARIANTS[name],int(r.devices),f"{r['mean']:.2f}",f"[{r.CI_low:.2f}, {r.CI_high:.2f}]",f"{r.holm_p:.4f}"
        ]) for task in TASKS for name in VARIANTS for r in [paired_ablation.loc[task,name]]],r"\bottomrule"])

    radii = outputs["validation_radii.csv"].query("model == @MODEL").pivot(index="group",columns="outer_fold",values="radius")
    save_rows(sections,"industrial_radius_rows.tex",[row([task,*(f"{v:.6f}" for v in radii.loc[task])]) for task in TASKS])


def sensitivity_rows(sections, by_task):
    wide, detailed = [], []
    for factor,(title,default) in FACTORS.items():
        scoped = {task: by_task[task].loc[factor] for task in TASKS}
        for index, value in enumerate(scoped[TASKS[0]].index):
            displayed = f"{value:g}" + (r"\textsuperscript{*}" if value == default else "")
            cells = [highlights(tab.at[value,metric],tab[metric]) for tab in scoped.values() for metric in METRICS]
            wide.append(row([title if index == 0 else "",displayed,*cells]))
        wide.append(r"\addlinespace")
    for task in TASKS:
        for factor,(title,default) in FACTORS.items():
            frame = by_task[task].loc[factor]
            for value, entry in frame.iterrows():
                displayed = f"{value:g}" + (r"\textsuperscript{*}" if value == default else "")
                cells = [highlights(entry[metric],frame[metric]) for metric in METRICS]
                cells[0] += f" [{entry.low:.2f}, {entry.high:.2f}]"
                detailed.append(row([task,title,displayed,*cells]))
            detailed.append(r"\addlinespace")
    save_rows(sections,"industrial_sensitivity_rows.tex",[*wide[:-1],r"\bottomrule"])
    save_rows(sections,"industrial_sensitivity_long_rows.tex",[*detailed[:-1],r"\bottomrule"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--sections",type=Path)
    args = parser.parse_args()
    main(args.workspace.resolve(),args.output.resolve(),args.sections)
