"""Recompute the AC lifetime-stratum results from the strict-v1 ACAll outputs."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

SCOPES = ("ACAll", "ACSim", "ACCom")
MODEL = "d2pred_expert_exact_v1"
METRICS = ["RMSE", "MAE", "P90AE"]
SEEDS = {17, 42, 73}
BOOT_SEED = 20260915
BOOT_DRAWS = 2000
DEFAULTS = dict(gamma=2.5, minimum_segment_length=8, maximum_change_points=15,
                maximum_tokens=16, prefix_start=30, prefix_stride=20, maximum_prefixes=20)


def bootstrap(values):
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.choice(values, size=(BOOT_DRAWS, len(values)), replace=True)
    return np.quantile(draws.mean(axis=1), [0.025, 0.975])


def signed_rank(delta):
    assert (delta != 0).all() and len(np.unique(np.abs(delta))) == len(delta)
    result = wilcoxon(delta, method="exact")
    ranks = rankdata(np.abs(delta)).astype(int)
    # Count attainable signed rank sums to verify the exact p-value.
    total = ranks.sum()
    rank_sums = np.zeros(total + 1, dtype=np.int64)
    rank_sums[0] = 1
    for rank in ranks:
        rank_sums[rank:] += rank_sums[:-rank].copy()
    signed_sum = ranks[delta > 0].sum()
    statistic = min(signed_sum, total - signed_sum)
    p = min(1, 2 * rank_sums[:statistic + 1].sum() / 2 ** len(delta))
    assert result.pvalue == p and result.statistic == statistic
    return statistic, p


def adjust_holm(records):
    family = pd.DataFrame(records).sort_values("p_value_two_sided", kind="stable")
    descending = np.arange(len(family), 0, -1)
    family["holm_adjusted_p_value"] = family.p_value_two_sided.mul(descending).cummax().clip(upper=1)
    return family


def scores(frame, keys):
    error = frame.prediction - frame.target
    grouped = frame.assign(square=error.pow(2), absolute=error.abs()).groupby(keys)
    result = grouped.agg(prefixes=("absolute", "size"), RMSE=("square", "mean"), MAE=("absolute", "mean"))
    result["RMSE"] = result.RMSE.pow(0.5)
    result["P90AE"] = grouped.absolute.quantile(0.90)
    return result.reset_index()


def check_means(values, recorded, key):
    names = {f"device_mean_{metric}_cycles": metric for metric in METRICS}
    a = values.set_index(key).sort_index()
    b = recorded.rename(columns=names).set_index(key).sort_index()
    pd.testing.assert_index_equal(a.index, b.index, check_names=False)
    np.testing.assert_allclose(a[METRICS], b[METRICS], rtol=0, atol=1e-8)


def main(root, package):
    archive = root / "d2pred_code_store/results/two_stage_strict_v1"
    pooled = archive / "main_comparison/ACAll"
    audit = package / "device_rmse_audit"
    calibration = package / "calibration_audit"
    inputs = {}

    def checked(path, expected=None):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected is not None:
            assert digest == expected, path
        inputs[path.relative_to(root).as_posix()] = digest
        return path

    checks = pd.read_csv(checked(pooled / "checksum_manifest.csv")).set_index("path").sha256

    def frozen(name):
        return checked(pooled / name, checks[name])

    cohort = pd.read_csv(checked(root / "d2pred_code_store/protocols/group_manifest.csv")).set_index("unit")
    grouping = pd.Series(np.where(cohort.lifetime.lt(1000), "ACSim", "ACCom"), index=cohort.index)
    pd.testing.assert_series_equal(grouping, cohort.group, check_names=False)
    assert grouping.value_counts().to_dict() == {"ACSim": 17, "ACCom": 16}
    folds = json.loads(frozen("folds.json").read_text())
    protocol = json.loads(frozen("protocol.json").read_text())
    test_folds = {}
    for split in folds:
        train, val, test = (set(split[role + "_units"]) for role in ("train", "validation", "test"))
        assert (len(train), len(val), len(test)) == (17, 5, 11)
        assert train | val | test == set(cohort.index)
        assert not (train & val or train & test or val & test or test & test_folds.keys())
        test_folds.update({unit: split["outer_fold"] for unit in test})
    assert set(test_folds) == set(cohort.index) == set(protocol["retained_units"])
    assert protocol["groups"] == {"ACAll": 33} and protocol["scenario"]["only_group"] is None

    keys = ["outer_fold", "seed", "model", "unit", "endpoint"]

    def test_rows(path, models, matched=None):
        frame = pd.read_csv(path)
        assert frame.group.eq("ACAll").all() and frame.role.eq("test").all()
        assert set(frame.model) == set(models) and set(frame.unit) == set(cohort.index)
        assert frame.outer_fold.eq(frame.unit.map(test_folds)).all()
        assert not frame.duplicated(keys).any()
        assert frame.groupby(["unit", "endpoint", "model"]).seed.agg(set).map(lambda s: s == SEEDS).all()
        assert frame.groupby(["unit", "endpoint", "seed"]).model.nunique().eq(len(models)).all()
        np.testing.assert_allclose(frame.endpoint + frame.true_rul_cycles, frame.unit.map(cohort.lifetime))
        np.testing.assert_allclose(frame.predicted_rul_cycles - frame.true_rul_cycles, frame.error_cycles, atol=1e-8)
        if matched is not None:
            shared = ["outer_fold", "unit", "seed", "endpoint", "true_rul_cycles", "target_scale_cycles"]
            a = frame[shared].drop_duplicates().sort_values(shared).reset_index(drop=True)
            b = matched[shared].drop_duplicates().sort_values(shared).reset_index(drop=True)
            pd.testing.assert_frame_equal(a, b)
        return frame.rename(columns={"true_rul_cycles": "target", "predicted_rul_cycles": "prediction"})

    def scope_rows(frame):
        return pd.concat([frame.assign(task="ACAll"), frame.assign(task=frame.unit.map(grouping))])

    def device_scores(frame, recorded=None):
        by_seed = scores(frame, keys[:-1])
        if recorded is not None:
            stored = pd.read_csv(recorded).rename(columns={f"{m}_cycles": m for m in METRICS})
            a = by_seed.set_index(keys[:-1]).sort_index()
            b = stored.set_index(keys[:-1]).sort_index()
            pd.testing.assert_index_equal(a.index, b.index)
            np.testing.assert_allclose(a[METRICS], b[METRICS], atol=1e-8, rtol=0)
            np.testing.assert_array_equal(a.prefixes, b.num_predictions)
        return by_seed.groupby(["unit", "model"], as_index=False)[METRICS].mean()

    def summary(device):
        distributed = scope_rows(device)
        rows = []
        for (task, model), values in distributed.groupby(["task", "model"]):
            low, high = bootstrap(values.sort_values("unit").RMSE.to_numpy())
            rows.append(dict(task=task, model=model, devices=len(values), ci_low=low, ci_high=high,
                             **values[METRICS].mean().to_dict()))
        return pd.DataFrame(rows)

    comparison = test_rows(frozen("test_predictions.csv"), protocol["models"])
    reference = comparison.query("model == @MODEL")
    matching = reference.rename(columns={"target": "true_rul_cycles"})
    assert len(reference.query("seed == 17")) == 658
    devices = device_scores(comparison, frozen("device_level_metrics.csv"))
    means = summary(devices)
    check_means(means.query("task == 'ACAll'"), pd.read_csv(frozen("summary_metrics.csv")), "model")
    means.to_csv(audit / "acall_main_comparison.csv", index=False)
    device_file = audit / "all_models_device_point_errors.csv"
    public = pd.read_csv(device_file, float_precision="round_trip").query("task not in @SCOPES")
    device_table = scope_rows(devices).rename(columns={"unit": "device"}).assign(unit="cycles")
    pd.concat([device_table[public.columns], public], ignore_index=True).to_csv(device_file, index=False)

    full = devices.query("model == @MODEL")
    ablation_devices = [full]
    for variant in ("no_wiener", "no_stl", "no_autoencoder_fusion", "no_dwc", "no_edc",
                    "no_decomposition", "no_fusion", "no_aep"):
        folder = archive / "ablations/ACAll" / variant
        rows = test_rows(checked(folder / "test_predictions.csv"), [variant], matching)
        ablation_devices.append(device_scores(rows, checked(folder / "device_level_metrics.csv")))
    ablation_devices = pd.concat(ablation_devices, ignore_index=True)
    ablations = summary(ablation_devices)
    archived_ablations = pd.read_csv(checked(archive / "metrics/ablation_summary.csv"))
    check_means(ablations.query("task == 'ACAll' and model != @MODEL"),
                archived_ablations.query("dataset == 'ACAll'").rename(columns={"variant": "model"}), "model")
    ablations.to_csv(audit / "acall_ablations.csv", index=False)
    ablation_tests = []
    scoped_ablations = scope_rows(ablation_devices)
    for task in SCOPES:
        scores_by_unit = scoped_ablations.query("task == @task").pivot(
            index="unit", columns="model", values="RMSE").sort_index()
        assert scores_by_unit.notna().all().all() and len(scores_by_unit.columns) == 9
        records = []
        for variant in scores_by_unit.columns.drop(MODEL):
            delta = (scores_by_unit[variant] - scores_by_unit[MODEL]).to_numpy()
            statistic, p = signed_rank(delta)
            low, high = bootstrap(delta)
            records.append(dict(task=task, variant=variant, devices=len(delta), mean_RMSE_difference=delta.mean(),
                                ci_low=low, ci_high=high, wilcoxon_statistic=statistic, p_value_two_sided=p))
        ablation_tests.append(adjust_holm(records).sort_values("variant"))
    ablation_tests = pd.concat(ablation_tests, ignore_index=True)
    archived_tests = pd.read_csv(checked(archive / "statistics/ablation_full_paired_holm.csv"))
    stored = archived_tests.query("dataset == 'ACAll'").set_index("variant").sort_index()
    pooled_tests = ablation_tests.query("task == 'ACAll'").set_index("variant")
    np.testing.assert_allclose(
        pooled_tests[["mean_RMSE_difference", "ci_low", "ci_high", "wilcoxon_statistic",
                      "p_value_two_sided", "holm_adjusted_p_value"]],
        stored[["mean_RMSE_difference_cycles", "paired_difference_95CI_low", "paired_difference_95CI_high",
                "wilcoxon_statistic", "p_value", "holm_adjusted_p"]], atol=1e-8, rtol=0)
    ablation_tests.to_csv(audit / "acall_ablation_paired_rmse.csv", index=False)

    sensitivity = []
    registered = pd.read_csv(checked(archive / "sensitivity/sensitivity_summary.csv")).query("dataset == 'ACAll'")
    assert len(registered) == 19
    for setting in registered.itertuples(index=False):
        value = str(float(setting.value)).replace(".", "p") if setting.factor == "gamma" else str(int(setting.value))
        source = archive / "sensitivity/ACAll" / f"{setting.factor}_{value}" / "test_predictions.csv"
        rows = test_rows(checked(source), [MODEL], None if setting.factor in {
            "prefix_start", "prefix_stride", "maximum_prefixes"} else matching)
        sensitivity.append(summary(device_scores(rows)).assign(factor=setting.factor, value=setting.value, default=False))
    for factor, value in DEFAULTS.items():
        sensitivity.append(means.query("model == @MODEL").assign(factor=factor, value=value, default=True))
    sensitivity = pd.concat(sensitivity, ignore_index=True)
    np.testing.assert_allclose(
        sensitivity.query("task == 'ACAll' and not default")[METRICS],
        registered[[f"device_mean_{m}_cycles" for m in METRICS]], atol=1e-8, rtol=0)
    sensitivity.to_csv(audit / "acall_one_factor.csv", index=False)

    factorial = archive / "aep_factorial_development_v1_final_v2"
    rows = test_rows(checked(factorial / "selected_test_predictions_combined.csv"), [MODEL], matching)
    factorial_scores = summary(device_scores(rows))
    factorial_scores.to_csv(audit / "acall_factorial_selected.csv", index=False)

    contrasts, principal, pairs, lifetime = [], [], [], []
    for task, values in scope_rows(devices).groupby("task", sort=False):
        pivot = values.pivot(index="unit", columns="model", values="RMSE").sort_index()
        best = pivot.mean().drop(MODEL).idxmin()
        records = []
        for baseline in sorted(set(pivot) - {MODEL}):
            delta = (pivot[baseline] - pivot[MODEL]).to_numpy()
            w, p = signed_rank(delta)
            lo, hi = bootstrap(delta)
            records.append(dict(task=task, baseline=baseline, n_devices=len(delta),
                                d2pred_device_mean_rmse=pivot[MODEL].mean(),
                                baseline_device_mean_rmse=pivot[baseline].mean(),
                                mean_delta_baseline_minus_d2pred=delta.mean(),
                                median_delta_baseline_minus_d2pred=np.median(delta),
                                d2pred_wins=int((delta > 0).sum()), baseline_wins=int((delta < 0).sum()),
                                ties=0, wilcoxon_statistic=w, p_value_two_sided=p,
                                bootstrap_ci_low=lo, bootstrap_ci_high=hi))
        assert len(records) == 10
        family = adjust_holm(records)
        family["holm_significant_0_05"] = family.holm_adjusted_p_value.le(0.05)
        contrasts.append(family.sort_values("baseline"))
        principal.append(family.query("baseline == @best"))
        delta = pivot[best] - pivot[MODEL]
        pairs.append(pd.DataFrame(dict(task=task, baseline=best, d2pred_device_rmse=pivot[MODEL],
                                       baseline_device_rmse=pivot[best], delta_baseline_minus_d2pred=delta)).reset_index())
        delta = pivot["PM2FN"] - pivot[MODEL]
        lifetime.append(dict(task=task, baseline="PM2FN", devices=len(delta), d2pred_wins=(delta > 0).sum(),
                             baseline_wins=(delta < 0).sum(), ties=(delta == 0).sum(),
                             mean_paired_difference_cycles=delta.mean(), median_paired_difference_cycles=delta.median(),
                             mean_d2pred_improvement_on_wins_cycles=delta[delta > 0].mean(),
                             mean_d2pred_penalty_on_losses_cycles=-delta[delta < 0].mean(),
                             net_sum_of_paired_differences_cycles=delta.sum()))
    pd.concat(contrasts).to_csv(audit / "all_baseline_rmse_holm_family.csv", index=False)
    pd.concat(principal).to_csv(audit / "device_paired_rmse_summary.csv", index=False)
    pd.concat(pairs).to_csv(audit / "device_paired_rmse_differences.csv", index=False)
    pd.DataFrame(lifetime).to_csv(audit / "lifetime_strata_rmse_summary.csv", index=False)
    means.query("model in [@MODEL, 'PM2FN']").to_csv(package / "acall_posthoc_summary.csv", index=False)

    band = runpy.run_path(str(calibration / "rebuild_bands.py"))
    val = pd.read_csv(frozen("validation_predictions.csv"))
    test = pd.read_csv(frozen("test_predictions.csv"))
    for split in folds:
        assert set(val.loc[val.outer_fold.eq(split["outer_fold"]), "unit"]) == set(split["validation_units"])
    scales = pd.DataFrame([
        dict(group="ACAll", outer_fold=split["outer_fold"],
             training_reference_scale=cohort.loc[split["train_units"], "lifetime"].median())
        for split in folds
    ])
    radii, intervals = band["rebuild"](val, test, scales, public=False)
    stored = pd.read_csv(frozen("seed_ensemble_predictions_with_intervals.csv")).rename(columns={
        "calibration_radius": "radius", "interval_low": "lower", "interval_high": "upper",
        "true_rul_cycles": "target", "ensemble_prediction": "prediction"})
    band["assert_matches"](intervals, stored, band["PREFIX_KEYS"], ["target", "prediction", "radius", "lower", "upper", "covered"])
    radii.to_csv(calibration / "strict_ac_validation_radii.csv", index=False)
    scoped = scope_rows(intervals).drop(columns="group").rename(columns={"task": "group"})
    for stagewise, name in ((False, "strict_ac_interval_summary.csv"), (True, "strict_ac_stage_intervals.csv")):
        band["reliability"](scoped, stagewise).to_csv(calibration / name, index=False)
    scale_file = calibration / "training_reference_scales.csv"
    pd.read_csv(scale_file).query("group not in ['ACSim', 'ACCom']").to_csv(scale_file, index=False)
    point_recheck = calibration / "point_metrics_recheck.csv"
    public_recheck = pd.read_csv(point_recheck, float_precision="round_trip").query("group not in @SCOPES")
    pd.concat([means.rename(columns={"task": "group"})[public_recheck.columns], public_recheck],
              ignore_index=True).to_csv(point_recheck, index=False)

    stage_device = scores(scope_rows(intervals), ["task", "stage", "model", "unit"])
    stage_means = stage_device.groupby(["task", "stage", "model"], as_index=False).agg(
        devices=("unit", "size"), prefixes=("prefixes", "sum"), equal_device_RMSE=("RMSE", "mean"),
        equal_device_MAE=("MAE", "mean"), equal_device_P90AE=("P90AE", "mean"))
    stage_means["task_devices"] = stage_means.task.map(dict(ACAll=33, ACSim=17, ACCom=16))
    stage_file = audit / "stage_specific_point_errors.csv"
    public_stage = pd.read_csv(stage_file, float_precision="round_trip").query("task not in @SCOPES")
    pd.concat([stage_means[public_stage.columns], public_stage], ignore_index=True).to_csv(stage_file, index=False)
    stage_device.to_csv(audit / "acall_device_stage_errors.csv", index=False)
    grouping.rename("stratum").to_frame().join(cohort.lifetime).assign(
        outer_fold=grouping.index.map(test_folds)).to_csv(audit / "acall_lifetime_membership.csv")

    record = {"training_scope": "ACAll", "strata": {"ACSim": "L < 1000", "ACCom": "L >= 1000"},
              "seeds": sorted(SEEDS), "test_prefixes_per_seed": 658, "input_sha256": inputs,
              "bootstrap_seed": BOOT_SEED, "bootstrap_draws": BOOT_DRAWS,
              "primary_holm_family": "Ten comparisons within ACAll",
              "subgroup_holm_families": "Ten comparisons per stratum, exploratory",
              "ablation_holm_families": "Eight RMSE contrasts against the Full model per scope; subgroup results are exploratory.",
              "ablation_paired_rmse": "device_rmse_audit/acall_ablation_paired_rmse.csv",
              "point_aggregation": "Average per-seed device errors, then equally weight devices.",
              "stage_aggregation": "Average seed predictions at each prefix before within-stage scoring.",
              "intervals": "Recompute ACAll fold/model radii and apply before stratification."}
    (audit / "acall_strata_result_manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(pd.concat(principal).to_string(index=False))
    print(ablations.pivot(index="model", columns="task", values="RMSE").round(2))
    print(factorial_scores.round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("package", type=Path)
    args = parser.parse_args()
    main(args.workspace.resolve(), args.package.resolve())
