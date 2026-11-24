#!/usr/bin/env python3
"""Rebuild manuscript bands from frozen prediction tables and reference scales."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PUBLIC = "public_release_v2_20261112"
AC_TASKS = ("ACAll", "ACSim", "ACCom")
MODEL = "d2pred_expert_exact_v1"
RADIUS_KEYS = ["group", "outer_fold", "model"]
PREFIX_KEYS = RADIUS_KEYS + ["unit", "endpoint"]
METRICS = ["RMSE", "MAE", "P90AE"]
INTERVAL_METRICS = ["PICP", "MPIW", "N_MPIW"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Inputs:
    def __init__(self):
        self.hashes = {}

    def read(self, path, loader):
        self.hashes[path] = sha256(path)
        return loader(path)

    def csv(self, path):
        return self.read(path, pd.read_csv)

    def json(self, path):
        return self.read(path, lambda p: json.loads(p.read_text(encoding="utf-8")))

    def cache(self, path):
        return self.read(path, lambda p: torch.load(p, map_location="cpu", weights_only=False)["rows"])



def read_manifest(inputs, base, name):
    path = base / name
    if name.endswith(".csv"):
        index = inputs.csv(path).set_index("path")["sha256"].to_dict()
    else:
        lines = inputs.read(path, lambda p: p.read_text(encoding="utf-8")).splitlines()
        index = {name: digest for line in lines for digest, name in [line.split(maxsplit=1)]}
    return path, index


def predictions(inputs, base, role):
    frame = inputs.csv(base / f"{role}_predictions.csv")
    assert frame["role"].eq(role).all()
    return frame


def ensemble(frame):
    assert not frame.duplicated(PREFIX_KEYS + ["seed"]).any()
    assert set(frame["seed"]) == {17, 42, 73}
    prefix = frame.groupby(PREFIX_KEYS, sort=True)
    assert prefix.size().eq(3).all()
    assert prefix["true_rul_cycles"].nunique().eq(1).all()
    return prefix.agg(target=("true_rul_cycles", "first"),
                      prediction=("predicted_rul_cycles", "mean")).reset_index()


def assert_matches(actual, stored, keys, columns):
    a = actual.set_index(keys).sort_index()
    s = stored.set_index(keys).sort_index()
    assert not a.index.has_duplicates and not s.index.has_duplicates
    pd.testing.assert_index_equal(a.index, s.index, exact=False)
    np.testing.assert_allclose(a[columns].to_numpy(dtype=float), s[columns].to_numpy(dtype=float), rtol=1e-9, atol=1e-8)


def read_scales(inputs, caches, val, test, public):
    records = []
    for (group, fold), path in sorted(caches.items()):
        rows = pd.DataFrame(inputs.cache(path))
        assert not rows.duplicated(["split", "unit", "endpoint"]).any()
        groups = {split: set(part["unit"]) for split, part in rows.groupby("split")}
        assert not groups["train"] & groups["validation"]
        assert not groups["train"] & groups["test"]
        assert not groups["validation"] & groups["test"]
        train = rows[rows["split"].eq("train")]
        for role, predictions in (("validation", val), ("test", test)):
            predicted = predictions[predictions["group"].eq(group) & predictions["outer_fold"].eq(fold)]
            expected = rows[rows["split"].eq(role)]
            assert_matches(predicted[["unit", "endpoint", "true_rul_cycles"]].drop_duplicates(),
                           expected, ["unit", "endpoint"], ["true_rul_cycles"])
            np.testing.assert_allclose(predicted["target_scale_cycles"], train["true_rul_cycles"].max() + 1)
            if public:
                assert predicted["true_rul_cycles"].between(0, 100).all()
        first = train.sort_values("endpoint").drop_duplicates("unit")
        scale = first["true_rul_cycles"] if public else first["endpoint"] + first["true_rul_cycles"]
        records.append({"group": group, "outer_fold": fold, "training_reference_scale": scale.median(),
                        "inner_training_devices": len(groups["train"]),
                        "inner_validation_devices": len(groups["validation"]),
                        "outer_test_devices": len(groups["test"])})
    return pd.DataFrame(records)


def rebuild(val, test, scales, public):
    validation = ensemble(val)
    validation["absolute_error"] = (validation["target"] - validation["prediction"]).abs()
    radii = validation.groupby(RADIUS_KEYS)["absolute_error"].quantile(0.95, interpolation="linear")
    test_prefixes = ensemble(test)
    result = test_prefixes.merge(radii.rename("radius"), on=RADIUS_KEYS, how="left", validate="many_to_one")
    assert result["radius"].notna().all()
    result["lower"] = (result["prediction"] - result["radius"]).clip(lower=0)
    result["upper"] = result["prediction"] + result["radius"]
    result["covered"] = result["target"].between(result["lower"], result["upper"])
    result["width"] = result["upper"] - result["lower"]
    scale_keys = ["group", "outer_fold"]
    result = result.merge(scales[scale_keys + ["training_reference_scale"]],
                          on=scale_keys, how="left", validate="many_to_one")
    scale = result.pop("training_reference_scale")
    assert scale.gt(0).all()
    result["normalized_width"] = result["width"] / scale
    if public:
        progress = 1 - result["target"] / 100
    else:
        progress = result["endpoint"] / (result["endpoint"] + result["target"])
    result["stage"] = pd.cut(progress, [-1e-9, 1/3, 2/3, 1+1e-9],
                             labels=["early", "middle", "late"], right=False).astype(str)
    return radii.rename("radius").reset_index(), result


def reliability(intervals, by_stage=False):
    keys = ["group", "model"] + (["stage"] if by_stage else [])
    prefix = intervals.groupby(keys).agg(N=("covered", "size"), PICP=("covered", "mean"),
                                        MPIW=("width", "mean"), N_MPIW=("normalized_width", "mean"))
    fields = ["covered", "width", "normalized_width"]
    device = intervals.groupby(keys + ["unit"])[fields].mean().reset_index()
    equal = device.groupby(keys).agg(devices=("unit", "size"), device_PICP=("covered", "mean"),
                                     device_MPIW=("width", "mean"),
                                     device_N_MPIW=("normalized_width", "mean"))
    return prefix.join(equal).reset_index()


def point_scores(test):
    keys = RADIUS_KEYS + ["seed", "unit"]
    error = test["predicted_rul_cycles"] - test["true_rul_cycles"]
    np.testing.assert_allclose(error, test["error_cycles"], rtol=1e-10, atol=1e-9)
    device_seed = test.assign(square=error.pow(2), absolute=error.abs()).groupby(keys)
    scores = device_seed.agg(RMSE=("square", "mean"), MAE=("absolute", "mean"))
    scores["RMSE"] = scores["RMSE"].pow(0.5)
    scores["P90AE"] = device_seed["absolute"].quantile(0.90, interpolation="linear")
    per_device = scores.groupby(level=["group", "model", "unit"]).mean()
    return per_device.groupby(level=["group", "model"]).mean().reset_index()


def audit_historical(inputs, base):
    val = ensemble(predictions(inputs, base, "validation"))
    test = ensemble(predictions(inputs, base, "test"))
    val["error"] = (val["prediction"] - val["target"]).abs()
    pooled_keys = ["outer_fold", "model"]
    pooled = val.groupby(pooled_keys)["error"].quantile(.95, interpolation="linear")
    correct = val.groupby(RADIUS_KEYS)["error"].quantile(.95, interpolation="linear")
    stored = inputs.csv(base / "seed_ensemble_predictions_with_intervals.csv")
    assert_matches(test, stored.rename(columns={"true_rul_cycles": "target",
                                                "ensemble_prediction": "prediction"}),
                   PREFIX_KEYS, ["target", "prediction"])
    actual = stored.groupby(RADIUS_KEYS)["calibration_radius"]
    assert actual.nunique().eq(1).all()
    compare = correct.rename("dataset_specific_radius").reset_index().merge(
        pooled.rename("pooled_radius"), on=pooled_keys, validate="many_to_one"
    ).merge(actual.first().rename("stored_radius"), on=RADIUS_KEYS, validate="one_to_one")
    assert len(compare) == 99
    np.testing.assert_allclose(compare["stored_radius"], compare["pooled_radius"], atol=1e-8)
    assert not np.isclose(compare["stored_radius"], compare["dataset_specific_radius"],
                          atol=1e-8, rtol=1e-9).any()
    np.testing.assert_allclose(stored["interval_low"],
                               (stored["ensemble_prediction"] - stored["calibration_radius"]).clip(lower=0),
                               atol=1e-8)
    np.testing.assert_allclose(stored["interval_high"],
                               stored["ensemble_prediction"] + stored["calibration_radius"], atol=1e-8)
    return compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    root, output = args.workspace.resolve(), args.output.resolve()
    result_root = root / "d2pred_code_store/results"
    public = result_root / "public_benchmark_strict_v1" / PUBLIC
    ac = result_root / "two_stage_strict_v1"
    historical = root / "d2pred_final/results/public_benchmark_final"
    inputs = Inputs()
    historical_manifest, historical_hashes = read_manifest(inputs, historical, "checksum_manifest.csv")
    public_manifest, public_hashes = read_manifest(inputs, public, "sha256_manifest.txt")

    historical_comparison = audit_historical(inputs, historical)
    for source in (root / "d2pred_final/run_ac_nested_gru_rerun.py",
                   public / "source_snapshot/finalize_public_strict_release.py",
                   public / "source_snapshot/run_ac_nested_gru_rerun.py"):
        inputs.read(source, Path.read_bytes)
    source_runs = inputs.json(public / "manifests/source_runs.json")["datasets"]
    val = predictions(inputs, public / "predictions", "validation")
    test = predictions(inputs, public / "predictions", "test")
    caches = {(group, fold): public / "source_runs" / source["source_run"] / "runs" /
              group / f"cache/outer_fold_{fold}_rows.pt"
              for group, source in source_runs.items() for fold in range(3)}
    public_scales = read_scales(inputs, caches, val, test, public=True)
    radii, bands = rebuild(val, test, public_scales, public=True)
    assert len(radii) == 99 and len(bands) == 5313
    assert_matches(radii, inputs.csv(public / "statistics/validation_radii.csv"), RADIUS_KEYS, ["radius"])
    stored = inputs.csv(public / "statistics/prediction_intervals.csv")
    assert_matches(bands, stored, PREFIX_KEYS,
                   ["target", "prediction", "radius", "lower", "upper", "covered", "width", "normalized_width"])
    pd.testing.assert_series_equal(bands.set_index(PREFIX_KEYS)["stage"].sort_index(),
                                   stored.set_index(PREFIX_KEYS)["stage"].sort_index())
    validations = {}
    for by_stage, filename in ((False, "interval_summary.csv"), (True, "stage_intervals.csv")):
        table = reliability(bands, by_stage)
        keys = ["group", "model"] + (["stage"] if by_stage else [])
        assert_matches(table, inputs.csv(public / "statistics" / filename), keys,
                       ["N", "devices"] + INTERVAL_METRICS + ["device_" + k for k in INTERVAL_METRICS])
        validations[filename] = table

    public_scores = point_scores(test)
    public_means = inputs.csv(public / "metrics/summary.csv").pivot(
        index=["dataset", "model"], columns="metric", values="mean").reset_index().rename(columns={"dataset": "group"})
    assert_matches(public_scores, public_means, ["group", "model"], METRICS)

    ac_radii, ac_bands, ac_scales, ac_scores = [], [], [], []
    for group in AC_TASKS:
        task = ac / "main_comparison" / group
        task_manifest, task_hashes = read_manifest(inputs, task, "checksum_manifest.csv")
        val = predictions(inputs, task, "validation")
        test = predictions(inputs, task, "test")
        caches = {(group, fold): task / f"cache/outer_fold_{fold}_rows.pt" for fold in range(3)}
        scales = read_scales(inputs, caches, val, test, public=False)
        rs, intervals = rebuild(val, test, scales, public=False)
        saved = inputs.csv(task / "seed_ensemble_predictions_with_intervals.csv").rename(
            columns={"calibration_radius": "radius", "interval_low": "lower", "interval_high": "upper",
                     "true_rul_cycles": "target", "ensemble_prediction": "prediction"})
        assert_matches(intervals, saved, PREFIX_KEYS, ["target", "prediction", "radius", "lower", "upper", "covered"])
        points = point_scores(test)
        means = inputs.csv(task / "summary_metrics.csv").rename(
            columns={f"device_mean_{metric}_cycles": metric for metric in METRICS})
        assert_matches(points, means, ["group", "model"], METRICS)
        verify_frozen_files(inputs, task, task_manifest, task_hashes)
        ac_radii.append(rs)
        ac_bands.append(intervals)
        ac_scales.append(scales)
        ac_scores.append(points)

    combined = pd.concat(ac_bands, ignore_index=True)
    assert sum(map(len, ac_radii)) == 99
    ac_summary, ac_stages = reliability(combined), reliability(combined, by_stage=True)
    saved_ac = inputs.csv(ac / "statistics/prediction_interval_metrics.csv").rename(
        columns={"n_prefixes": "N", **{f"device_equal_{metric}": f"device_{metric}" for metric in INTERVAL_METRICS}})
    assert_matches(ac_summary, saved_ac, ["group", "model"], ["N"] + INTERVAL_METRICS +
                   [f"device_{metric}" for metric in INTERVAL_METRICS])
    saved_ac_stages = inputs.csv(ac / "statistics/prediction_interval_by_stage.csv").rename(
        columns={"dataset": "group", "n_prefixes": "N", "n_devices": "devices",
                 "prefix_weighted_coverage": "PICP", "device_equal_coverage": "device_PICP",
                 "device_equal_MPIW": "device_MPIW"})
    assert_matches(ac_stages, saved_ac_stages, ["group", "model", "stage"],
                   ["N", "devices", "PICP", "MPIW", "device_PICP", "device_MPIW"])
    verify_frozen_files(inputs, historical, historical_manifest, historical_hashes)
    verify_frozen_files(inputs, public, public_manifest, public_hashes)
    assert all(sha256(path) == hash_value for path, hash_value in inputs.hashes.items())
    output.mkdir(parents=True)
    tables = {
        "validation_radii.csv": radii, "prediction_intervals.csv": bands, **validations,
        "historical_radius_comparison.csv": historical_comparison,
        "strict_ac_validation_radii.csv": pd.concat(ac_radii), "strict_ac_interval_summary.csv": ac_summary,
        "strict_ac_stage_intervals.csv": ac_stages,
        "training_reference_scales.csv": pd.concat([public_scales] + ac_scales, ignore_index=True),
        "point_metrics_recheck.csv": pd.concat([public_scores] + ac_scores, ignore_index=True),
    }
    for name, table in tables.items():
        table.to_csv(output / name, index=False)
    summary = {
        "public_release": PUBLIC,
        "public_units": "normalised-RUL percentage points",
        "ac_units": "operation cycles",
        "radius_key": RADIUS_KEYS,
        "source_manifests": sorted({str(path.relative_to(root)) for path in inputs.hashes
                                    if path.name in {"checksum_manifest.csv", "sha256_manifest.txt"}}),
        "public_radius_keys": len(radii), "public_interval_rows": len(bands),
        "ac_radius_keys": sum(map(len, ac_radii)),
        "historical_pooled_matches": len(historical_comparison),
        "historical_dataset_specific_matches": 0,
        "point_metric_means_verified": len(tables["point_metrics_recheck.csv"]) * len(METRICS),
        "training_or_inference_executed": False, "source_hashes_unchanged": True,
        "source_sha256": {str(p.relative_to(root)): h for p, h in sorted(inputs.hashes.items())},
        "generated_sha256": {name: sha256(output / name) for name in sorted(tables)},
    }
    (output / "result_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(validations["interval_summary.csv"].query("model == @MODEL").to_string(index=False))
    print(f"Verified {summary['point_metric_means_verified']} point metric means, "
          f"{len(radii)} selected public radii and {len(bands)} test bands.")


def verify_frozen_files(inputs, base, manifest, expected_hashes):
    for path, actual in inputs.hashes.items():
        if base in path.parents and path != manifest:
            assert actual == expected_hashes[path.relative_to(base).as_posix()], path


if __name__ == "__main__":
    main()
