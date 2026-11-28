"""Verify frozen Track B fits and generate the manuscript tables from predictions."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run import AC_STRATA, KEYS, METRICS, SCALAR_MODELS, SEEDS, sha, validation_rmse

HERE = Path(__file__).resolve().parent
D2PRED = "d2pred_expert_exact_v1"
LABELS = {
    D2PRED: r"\DtwoPred{} (frozen)",
    "PM2FN": "PM2FN (Track~A)",
    "DAG_network": r"DAG\_network (Track~A)",
    "lstm": "LSTM (raw DI)",
    "gru": "GRU (raw DI)",
    "moving_average": "Moving average",
    "stl": "Rolling-prefix STL",
    "binary_segmentation": "Binary segmentation",
    "one_token": "One residual token",
    "pm2fn_native": "PM2FN (local reconstruction)",
    "weibull_official": "Weibull network (author code)",
}


def verify_fits(folder, models, candidates, script, endpoints_source):
    manifest = json.loads((folder / "run_manifest.json").read_text())
    count = len(models) * len(candidates) * 3 * len(SEEDS)
    assert json.loads((folder / "status.json").read_text())["complete"]
    trials = pd.read_csv(folder / "search_trials.csv")
    assert len(trials) == count
    assert manifest.get("script_sha256", manifest.get("local_script_sha256")) == sha(script)
    frames = {}
    for role in ("test", "validation"):
        predictions = pd.read_csv(folder / f"{role}_predictions.csv", dtype={"unit": str})
        assert set(predictions["role"]) == {role}
        assert np.isfinite(predictions["predicted_rul_cycles"]).all()
        frames[role] = predictions
        for fold in range(3):
            expected = pd.read_csv(endpoints_source / f"fold_{fold}_endpoints.csv", dtype={"unit": str})
            expected = expected.loc[expected["split"] == role, [*KEYS, "true_rul_cycles"]]
            expected = expected.sort_values(KEYS).reset_index(drop=True)
            assert not expected.duplicated(KEYS).any()
            for model in models:
                for seed in SEEDS:
                    group = predictions.loc[(predictions["outer_fold"] == fold)
                                            & (predictions["model"] == model)
                                            & (predictions["seed"] == seed)]
                    actual = group[expected.columns].sort_values(KEYS).reset_index(drop=True)
                    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
                    trial = trials.loc[(trials["outer_fold"] == fold) &
                                       (trials["model"] == model) & (trials["seed"] == seed)]
                    assert trial["candidate"].tolist() == list(candidates)
                    assert trial["selected"].sum() == 1
                    selected = trial.loc[trial["selected"], "validation_device_rmse"].iloc[0]
                    assert selected == trial["validation_device_rmse"].min()
                    if role == "validation":
                        score = validation_rmse(group, group["predicted_rul_cycles"].to_numpy())
                        np.testing.assert_allclose(score, selected, rtol=1e-9)
    return count, frames["test"]


def device_scores(predictions):
    rows = []
    for (model, unit, seed), frame in predictions.groupby(["model", "unit", "seed"]):
        error = (frame["predicted_rul_cycles"] - frame["true_rul_cycles"]).to_numpy()
        rows.append({"model": model, "unit": unit, "seed": seed,
                     "RMSE": np.linalg.norm(error) / np.sqrt(len(error)),
                     "MAE": np.mean(np.abs(error)), "P90AE": np.quantile(np.abs(error), .9)})
    data = pd.DataFrame(rows)
    assert data.groupby(["model", "unit"])["seed"].nunique().eq(len(SEEDS)).all()
    return data.groupby(["model", "unit"], as_index=False)[METRICS].mean()


def rank_cells(table, model):
    values = []
    for metric in METRICS:
        sorted_values = sorted(set(table[metric].round(10)))
        raw = table.at[model, metric]
        rank = sorted_values.index(round(raw, 10))
        cell = f"{raw:.2f}"
        if rank == 0:
            cell = rf"\textbf{{{cell}}}"
        elif rank == 1:
            cell = rf"\underline{{{cell}}}"
        values.append(cell)
    return values


def table_lines(scalar, public):
    scalar = scalar.set_index(["task", "model"])
    tasks = ("ACAll", "ACSim", "ACCom")
    scalar_rows = []
    for name in (D2PRED, "PM2FN", *SCALAR_MODELS):
        cells = [metric for task in tasks for metric in rank_cells(scalar.loc[task], name)]
        scalar_rows.append(" & ".join([LABELS[name], *cells]) + r" \\")

    public = public.set_index("model")
    inputs = {
        D2PRED: "Scalar DI", "PM2FN": "Scalar DI", "DAG_network": "Scalar DI",
        "pm2fn_native": "Two-axis vibration",
        "weibull_official": "Horizontal spectral bins",
    }
    public_rows = []
    for name in (D2PRED, "DAG_network", "PM2FN", "pm2fn_native", "weibull_official"):
        public_rows.append(" & ".join([LABELS[name], inputs[name], *rank_cells(public, name)]) + r" \\")
    return scalar_rows, public_rows


def stratum_results(runner, pooled_test, membership, counts):
    archive_models = (
        D2PRED, "CNN", "DAG_network", "PM2FN", "Transformer", "TCN_BiGRU",
        "KGHM", "ATCN", "MDFA", "SBi_Transformer", "Attn_ResDSCNN",
    )
    all_scores, report = {}, {}
    provenance_columns = ["unit", "endpoint", "prefix_length", "true_rul_cycles"]
    pooled = pooled_test.loc[pooled_test["model"].eq(SCALAR_MODELS[0]) &
                             pooled_test["seed"].eq(SEEDS[0])]
    for task in AC_STRATA:
        folder = HERE / task
        counts[task], predictions = verify_fits(folder, SCALAR_MODELS, (16, 32), runner, folder)
        expected_units = set(membership.loc[membership["stratum"].eq(task), "unit"])
        assert set(predictions["unit"]) == expected_units
        expected = pooled.loc[pooled["unit"].isin(expected_units), provenance_columns]
        expected = expected.sort_values(provenance_columns).reset_index(drop=True)
        assert not expected.duplicated(provenance_columns).any()
        reference = pd.read_csv(folder / "test_with_frozen_references.csv", dtype={"unit": str})
        reference = reference[reference["model"].isin(archive_models)]
        assert set(reference["model"]) == set(archive_models)
        assert set(reference["seed"]) == set(SEEDS)

        holdout_keys = predictions.loc[predictions["model"].eq(SCALAR_MODELS[0]) &
                                       predictions["seed"].eq(SEEDS[0]), [*KEYS, "true_rul_cycles"]]
        for _, group in reference.groupby(["model", "seed"]):
            pd.testing.assert_frame_equal(
                group[holdout_keys.columns].sort_values(KEYS).reset_index(drop=True),
                holdout_keys.sort_values(KEYS).reset_index(drop=True), check_dtype=False)
        actual = holdout_keys[provenance_columns].sort_values(provenance_columns).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
        assert len(predictions) == len(expected) * len(SEEDS) * len(SCALAR_MODELS)
        folds = json.loads((folder / "folds.json").read_text())
        manifest = json.loads((folder / "run_manifest.json").read_text())
        assert manifest["ac_task"] == task
        audit = manifest["stratum_input_verification"]
        canonical = json.dumps(folds, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(canonical).hexdigest() == audit["fold_manifest_sha256"]
        assert sha(folder / "folds.json") == manifest["inputs"][next(
            key for key in manifest["inputs"] if key.endswith("/folds.json")
        )]
        assert audit["devices"] == len(expected_units) and audit["test_prefixes"] == len(expected)
        for fold in folds:
            roles = ("train", "validation", "test")
            sets = [{str(unit) for unit in fold[f"{role}_units"]} for role in roles]
            assert set.union(*sets) == expected_units and sum(map(len, sets)) == len(expected_units)
            endpoints = pd.read_csv(folder / f"fold_{fold['outer_fold']}_endpoints.csv", dtype={"unit": str})
            for role, ids in zip(roles, sets):
                assert set(endpoints.loc[endpoints["split"].eq(role), "unit"]) == ids
        assert holdout_keys.groupby("unit")["outer_fold"].nunique().eq(1).all()

        group = device_scores(pd.concat([reference, predictions])).groupby("model")
        scores = group[METRICS].mean()
        scores["devices"] = group["unit"].nunique()
        archived_path = folder / "archived_reference_summary.csv"
        summary_key = next(key for key in manifest["inputs"] if key.endswith("/summary_metrics.csv"))
        assert sha(archived_path) == manifest["inputs"][summary_key]
        archived = pd.read_csv(archived_path).set_index("model")
        for metric in METRICS:
            np.testing.assert_allclose(scores.loc[archived.index, metric],
                                       archived[f"device_mean_{metric}_cycles"], atol=1e-8, rtol=0.)
        all_scores[task] = scores
        report[task] = {"devices": len(expected_units), "prefixes": len(expected),
                        "frozen_reference_models": len(archive_models),
                        "heldout_endpoints_match_pooled_stratum": True,
                        "di_table_sha256": audit["di_table_sha256"],
                        "fold_manifest_sha256": audit["fold_manifest_sha256"]}
    rows = []
    for model in (*archive_models, *SCALAR_MODELS):
        if model == D2PRED:
            name = r"\DtwoPred"
        elif model in SCALAR_MODELS:
            name = LABELS[model]
        else:
            name = model.replace("_", r"\_")
        cells = [cell for task in AC_STRATA for cell in rank_cells(all_scores[task], model)]
        rows.append(" & ".join([name, *cells]) + r" \\")
    combined_scores = pd.concat(all_scores, names=["task", "model"])
    combined_scores.to_csv(HERE / "separate_stratum_summary.csv")
    (HERE.parent / "sections" / "track_b_separate_strata_rows.tex").write_text(
        "\n".join([*rows, r"\bottomrule"]) + "\n")
    return report


def main():
    scalar, native, official = (HERE / name for name in ("scalar", "pm2fn_native", "weibull_official"))
    runner = HERE / "run.py"
    counts = {}
    counts["scalar"], scalar_test = verify_fits(
        scalar, SCALAR_MODELS, (16, 32), HERE / "history" / "run_initial.py", scalar)
    counts["pm2fn_native"], native_test = verify_fits(
        native, ("pm2fn_native",), (.001, .0003, .00003, .00001), HERE / "history" / "run_r8.py", native)
    counts["weibull_official"], official_test = verify_fits(
        official, ("weibull_official",), (5018061, 1452705), HERE / "run_official_weibull.py", native)
    assert len(scalar_test) == 658 * len(SEEDS) * len(SCALAR_MODELS)
    assert len(native_test) == len(official_test) == 289 * len(SEEDS)
    scalar_reference = pd.read_csv(scalar / "test_with_frozen_references.csv", dtype={"unit": str})
    scalar_reference = scalar_reference[scalar_reference["model"].isin((D2PRED, "PM2FN"))]
    public_reference = pd.read_csv(native / "test_with_frozen_references.csv", dtype={"unit": str})
    public_reference = public_reference[public_reference["model"] != "pm2fn_native"]
    public_devices = device_scores(pd.concat([public_reference, native_test, official_test]))
    scalar_devices = device_scores(pd.concat([scalar_reference, scalar_test]))
    membership = pd.read_csv(HERE.parent / "device_rmse_audit/acall_lifetime_membership.csv",
                             dtype={"unit": str})
    scalar_devices = scalar_devices.merge(membership[["unit", "stratum"]], on="unit", validate="m:1")
    inputs = pd.concat([scalar_devices.assign(task="ACAll"),
                        scalar_devices.assign(task=scalar_devices["stratum"])])
    group = inputs.groupby(["task", "model"])
    scalar_summary = group[METRICS].mean().join(group["unit"].nunique().rename("devices")).reset_index()
    group = public_devices.groupby("model")
    public_summary = group[METRICS].mean().join(group["unit"].nunique().rename("devices")).reset_index()
    frozen = pd.read_csv(HERE.parent / "acall_posthoc_summary.csv")
    expected = frozen.sort_values(["task", "model"]).reset_index(drop=True)
    actual = scalar_summary.loc[scalar_summary["model"].isin((D2PRED, "PM2FN"))].reset_index(drop=True)
    pd.testing.assert_frame_equal(actual[expected.columns.intersection(actual.columns)],
                                  expected[expected.columns.intersection(actual.columns)])
    replay = pd.read_csv(official / "original_checkpoint_replay.csv")
    assert replay["absolute_difference"].max() < 5e-6
    pilot = pd.read_csv(HERE / "history" / "pm2fn_pilot_trials.csv")
    full = pd.read_csv(native / "search_trials.csv")
    repeated = full.loc[full["candidate"].isin((.001, .0003))].reset_index(drop=True)
    pd.testing.assert_frame_equal(pilot.drop(columns="selected"), repeated.drop(columns="selected"))

    scalar_summary.to_csv(HERE / "acall_and_strata_summary.csv", index=False)
    public_summary.to_csv(HERE / "pronostia_cross_input_summary.csv", index=False)
    scalar_rows, public_rows = table_lines(scalar_summary, public_summary)
    (HERE.parent / "sections" / "track_b_scalar_rows.tex").write_text("\n".join([*scalar_rows, r"\bottomrule"]) + "\n")
    (HERE.parent / "sections" / "track_b_pronostia_rows.tex").write_text("\n".join([*public_rows, r"\bottomrule"]) + "\n")
    separate_strata = stratum_results(runner, scalar_test, membership, counts)
    report = {"full_search_fits": counts, "separate_stratum_tasks": separate_strata, "pm2fn_pilot_fits_repeated": len(pilot),
              "acall_heldout_devices": 33, "acall_heldout_prefixes": 658,
              "pronostia_heldout_bearings": 16, "pronostia_heldout_prefixes": 289,
              "original_weibull_checkpoint_metrics": len(replay),
              "original_weibull_replay_max_abs_difference": replay["absolute_difference"].max().item()}
    (HERE / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
