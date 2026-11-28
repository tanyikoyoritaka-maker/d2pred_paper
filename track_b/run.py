"""Fit scalar controls and a paper-derived PM2FN on the frozen device folds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import statsmodels
import torch
from torch import nn
from torch.nn import functional as F

SEEDS = (17, 42, 73)
AC_STRATA = ("ACSim", "ACCom")
SCALAR_MODELS = ("lstm", "gru", "moving_average", "stl", "binary_segmentation", "one_token")
KEYS = ["outer_fold", "unit", "endpoint", "prefix_length"]
METRICS = ["RMSE", "MAE", "P90AE"]
AC = Path("d2pred_code_store/results/two_stage_strict_v1/main_comparison/ACAll")
PUBLIC = Path("d2pred_code_store/results/public_benchmark_strict_v1/public_release_v2_20261112")
PRONO = PUBLIC / "source_runs/public_benchmark_strict_v1_pronostia_condition_run_20261111"
RAW = Path("PythonProject2/PHM_IEEE_2012/phm-ieee-2012-data-challenge-dataset-master")
DI = Path("d2pred_code_store/data/DI/DI_df.csv")
SOURCE = Path("d2pred_code_store/src")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_json(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2) + "\n")
    temporary.replace(path)


def binary_splits(residual):
    """Greedy L2 binary segmentation with a variance-log stopping rule."""
    min_length = 5
    penalty = max(residual.astype(np.float64).var(), 1e-8) * np.log(max(len(residual), 3))
    cumulative = np.r_[0., np.cumsum(residual, dtype=np.float64)]
    intervals = [(0, len(residual))]
    points = []
    for _ in range(15):
        best = None
        for left, right in intervals:
            if right - left < 2 * min_length:
                continue
            candidates = np.arange(left + min_length, right - min_length + 1)
            n_left, n_right = candidates - left, right - candidates
            diff = ((cumulative[candidates] - cumulative[left]) / n_left
                    - (cumulative[right] - cumulative[candidates]) / n_right)
            gains = n_left * n_right / (right - left) * diff ** 2
            index = int(np.argmax(gains))
            split = int(candidates[index])
            candidate = (float(gains[index]), -split, left, right)
            if best is None or candidate > best:
                best = candidate
        if best is None or best[0] <= penalty:
            break
        _, negative_split, left, right = best
        split = -negative_split
        intervals.remove((left, right))
        intervals.extend(((left, split), (split, right)))
        points.append(split)
    return sorted(points)


def scalar_features(raw):
    from analysis.causal_decomposition import CausalDecompositionConfig, rolling_stl_trend
    from analysis.ac_cpm_core import segment_tokens

    trend, meta = rolling_stl_trend(raw, CausalDecompositionConfig())
    residual = raw - trend
    bounds = np.maximum(0, np.arange(len(raw)) - 4)
    cumulative = np.r_[0., np.cumsum(raw, dtype=np.float64)]
    moving = ((cumulative[1:] - cumulative[bounds]) /
              (np.arange(1, len(raw) + 1) - bounds)).astype(np.float32)
    return {
        "lstm": (raw[:, None],),
        "gru": (raw[:, None],),
        "moving_average": (moving[:, None], (raw - moving)[:, None]),
        "stl": (trend[:, None], residual[:, None]),
        "binary_segmentation": (trend[:, None], segment_tokens(residual, binary_splits(residual))),
        "one_token": (trend[:, None], segment_tokens(residual, [])),
    }, meta["fallback"]


def load_folds(root, native, ac_task="ACAll"):
    ac_folder = AC.with_name(ac_task)
    folder = PRONO / "runs/pronostia" if native else ac_folder
    folds_path = root / (PRONO if native else ac_folder) / "folds.json"
    declared = json.loads(folds_path.read_text())
    if native:
        declared = declared["pronostia"]
    caches = [root / folder / "cache" / f"outer_fold_{index}_rows.pt" for index in range(3)]
    folds = []
    for path, fold in zip(caches, declared):
        obj = torch.load(path, weights_only=False, map_location="cpu")
        assert obj["fold"] == fold
        filtered = [{key: row[key] for key in ("unit", "split", "endpoint", "prefix_length",
                                               "true_rul_cycles")} for row in obj["rows"]]
        for role in ("train", "validation", "test"):
            assert {str(row["unit"]) for row in filtered if row["split"] == role} == {
                str(unit) for unit in fold[f"{role}_units"]}
        folds.append(pd.DataFrame(filtered).assign(outer_fold=fold["outer_fold"]).astype({"unit": str}))
    return folds, [folds_path, *caches]


def load_references(root, native, ac_task="ACAll"):
    folder = PRONO / "predictions" if native else AC.with_name(ac_task)
    paths = [root / folder / f"{role}_predictions.csv" for role in ("test", "validation")]
    models = {"d2pred_expert_exact_v1", "PM2FN", "DAG_network"} if native else {"d2pred_expert_exact_v1", "PM2FN"}
    references = pd.concat([pd.read_csv(path, dtype={"unit": str}) for path in paths])
    if ac_task in AC_STRATA:
        models = set(references["model"])
    return references[references["model"].isin(models)].copy(), paths


def prepare_targets(folds, references, native, root):
    if native:
        raw = pd.read_csv(root / PRONO / "raw_features/pronostia.csv",
                          usecols=["unit_id", "cycle", "normalized_RUL"])
        lookup = raw.set_index(["unit_id", "cycle"])["normalized_RUL"]
        for rows in folds:
            keys = list(zip(rows["unit"], rows["endpoint"]))
            rows["true_rul_cycles"] = lookup.loc[keys].to_numpy() * 100.
    for rows in folds:
        for role in ("test", "validation"):
            for _, reference in references[references["role"] == role].groupby(["model", "seed"]):
                subset = rows[rows["split"] == role].sort_values(KEYS).reset_index(drop=True)
                archived = reference[reference["outer_fold"] == rows["outer_fold"][0]].sort_values(
                    KEYS).reset_index(drop=True)
                pd.testing.assert_frame_equal(subset[KEYS], archived[KEYS], check_dtype=False)
                np.testing.assert_allclose(subset["true_rul_cycles"], archived["true_rul_cycles"],
                                           rtol=0., atol=1e-7)


def verify_stratum_inputs(root, task, folds, sources, out):
    """Match authorised native-resolution DI and unit membership to the archived run."""
    folder = root / AC.with_name(task)
    manifest_path = folder / "strict_two_stage_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["status"] == "VERIFIED_COMPLETED"
    manifest_folds = json.loads(sources[0].read_text())
    canonical_folds = json.dumps(manifest_folds, sort_keys=True, separators=(",", ":"))
    assert manifest["folds_sha256"] == hashlib.sha256(canonical_folds.encode()).hexdigest()
    test_units = []
    di = pd.read_csv(root / DI, usecols=["unit", "time_cycles", "HI", "RUL"])
    di = di.astype({"unit": int}).rename(columns={"time_cycles": "cycle", "HI": "DI"})
    units = set(folds[0]["unit"].astype(int))
    retained = di.loc[di["unit"].isin(units)]
    lifetimes = retained.groupby("unit")["cycle"].max()
    assert set(lifetimes.index) == units
    assert (lifetimes.lt(1000) if task == "ACSim" else lifetimes.ge(1000)).all()
    di_hash = hashlib.sha256(pd.util.hash_pandas_object(
        retained[["unit", "cycle", "DI"]], index=False).values.tobytes()).hexdigest()
    for fold, records, path in zip(manifest_folds, folds, sources[1:]):
        sets = [set(fold[f"{role}_units"]) for role in ("train", "validation", "test")]
        assert set.union(*sets) == units and sum(map(len, sets)) == len(units)
        assert not records.duplicated(["unit", "endpoint"]).any()
        cache = torch.load(path, weights_only=False, map_location="cpu")
        canonical_fold = json.dumps(fold, sort_keys=True, separators=(",", ":"))
        assert cache["provenance"]["fold_manifest_sha256"] == hashlib.sha256(canonical_fold.encode()).hexdigest()
        assert cache["provenance"]["di_source_sha256"] == di_hash == manifest["di_source_sha256"]
        assert all(row["group"] == task for row in cache["rows"])
        test_units.extend(fold["test_units"])
    assert len(test_units) == len(units) and set(test_units) == units
    (out / "folds.json").write_bytes(sources[0].read_bytes())
    sources.append(manifest_path)
    return {"di_table_sha256": di_hash, "fold_manifest_sha256": manifest["folds_sha256"],
            "devices": len(units), "test_prefixes": sum(int(rows["split"].eq("test").sum()) for rows in folds)}


def verify_stratum_reference_metrics(root, task, out):
    expected = pd.read_csv(root / AC.with_name(task) / "summary_metrics.csv").set_index("model")
    actual = pd.read_csv(out / "summary.csv").set_index("model")
    for metric in METRICS:
        np.testing.assert_allclose(actual.loc[expected.index, metric],
                                   expected[f"device_mean_{metric}_cycles"], atol=1e-8, rtol=0.)
    np.testing.assert_array_equal(actual.loc[expected.index, "devices"], expected["num_test_devices"])


def prepare_scalar(root, folds, out):
    sys.path.insert(0, str(root / SOURCE))
    frame = pd.read_csv(root / DI, usecols=["unit", "time_cycles", "HI", "RUL"])
    by_unit = {str(int(unit)): part.sort_values("time_cycles") for unit, part in frame.groupby("unit")}
    endpoints = pd.concat(folds).drop_duplicates(["unit", "endpoint", "prefix_length"])
    raw = []
    for row in endpoints.itertuples():
        series = by_unit[row.unit].iloc[:row.prefix_length]
        endpoint = series.iloc[-1]
        assert endpoint.time_cycles == row.endpoint and endpoint.RUL == row.true_rul_cycles
        assert len(series) == row.prefix_length and series["time_cycles"].is_unique
        values = series["HI"].to_numpy(dtype=np.float32)
        assert np.isfinite(values).all()
        raw.append(values)
    with ProcessPoolExecutor(max_workers=12) as pool:
        items = list(pool.map(scalar_features, raw, chunksize=4))
    features = {(row.unit, row.endpoint): item for row, (item, _) in zip(endpoints.itertuples(), items)}
    counts = endpoints[["unit", "endpoint", "prefix_length"]].assign(
        segments=[len(item["binary_segmentation"][1]) for item, _ in items],
        stl_fallback=[fallback for _, fallback in items],
    )
    counts.to_csv(out / "scalar_preprocessing_counts.csv", index=False)
    return features, [root / DI, root / SOURCE / "analysis/causal_decomposition.py",
                      root / SOURCE / "analysis/ac_cpm_core.py"]


def prepare_native(root, folds, out):
    table_path = root / PRONO / "raw_features/pronostia.csv"
    table = pd.read_csv(table_path, usecols=["unit_id", "cycle", "h_mean", "v_mean", "source_file"])
    by_unit = {unit: part.sort_values("cycle") for unit, part in table.groupby("unit_id")}
    features, records = {}, {}
    endpoints = pd.concat(folds).drop_duplicates(["unit", "endpoint", "prefix_length"])
    for row in endpoints.itertuples():
        assert row.endpoint == row.prefix_length
        window = by_unit[row.unit].iloc[row.prefix_length - 5:row.prefix_length]
        assert window["cycle"].tolist() == list(range(row.prefix_length - 4, row.prefix_length + 1))
        streams = []
        for record in window.itertuples():
            source = RAW.joinpath(*Path(record.source_file).parts[-3:])
            assert source.parent.name == row.unit
            if source not in records:
                data = np.loadtxt(root / source, delimiter=",", usecols=(-2, -1), dtype=np.float32)
                assert data.shape == (2560, 2) and np.isfinite(data).all(), source
                np.testing.assert_allclose(data.mean(axis=0, dtype=np.float64),
                                           [record.h_mean, record.v_mean], atol=1e-7, rtol=1e-6)
                records[source] = data[-1280:].copy()
            streams.append(records[source])
        features[(row.unit, row.endpoint)] = {"pm2fn_native": (np.concatenate(streams),)}
    sources = [{"file": path.relative_to(RAW).as_posix(), "sha256": sha(root / path)}
               for path in sorted(records)]
    pd.DataFrame(sources).to_csv(out / "public_vibration_inputs.csv", index=False)
    return features, [table_path]


class RecurrentControl(nn.Module):
    def __init__(self, dimensions, width, kind):
        super().__init__()
        layer = nn.LSTM if kind == "lstm" else nn.GRU
        self.encoders = nn.ModuleList(layer(dimension, width, batch_first=True)
                                      for dimension in dimensions)
        self.head = nn.Linear(width * len(dimensions), 1)

    def forward(self, batch):
        states = []
        for encoder, (values, last_index) in zip(self.encoders, batch):
            sequence, _ = encoder(values)
            states.append(sequence[torch.arange(len(values), device=values.device), last_index])
        return F.softplus(self.head(torch.cat(states, dim=1)).squeeze(1))


def convolution(input_channels, output_channels, kernel, padding=0):
    return nn.Sequential(nn.Conv1d(input_channels, output_channels, kernel, padding=padding), nn.Tanh())


class PM2FN(nn.Module):
    """Implement the published branches with explicit choices for unspecified layers."""

    def __init__(self):
        super().__init__()
        self.global_convs = nn.ModuleList(nn.Conv1d(channels, 10, 5, dilation=2)
                                          for channels in (1, 10, 10))
        self.local = nn.ModuleList([
            nn.Sequential(convolution(1, 4, 1), convolution(4, 4, 3, 1), convolution(4, 4, 3, 1)),
            nn.Sequential(convolution(1, 4, 1), convolution(4, 4, 3, 1)),
            convolution(1, 4, 1),
            nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), convolution(1, 4, 1)),
        ])
        self.attention = nn.Sequential(nn.Linear(16, 4), nn.ReLU(), nn.Linear(4, 16), nn.Sigmoid())
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(26 * 3200 * 2, 100),
                                  nn.ReLU(), nn.Linear(100, 1))

    def forward(self, batch):
        values = batch[0][0]
        streams = values.transpose(1, 2).reshape(-1, 1, 6400)
        global_features = streams
        for layer in self.global_convs:
            global_features = torch.tanh(layer(F.pad(global_features, (8, 0))))
        local = torch.cat([branch(streams) for branch in self.local], dim=1)
        pooled = local.reshape(len(values), 2, 16, 6400).mean(dim=(1, 3))
        local = local * self.attention(pooled).repeat_interleave(2, dim=0).unsqueeze(-1)
        fused = torch.cat([F.avg_pool1d(global_features, 2), F.avg_pool1d(local, 2)], dim=1)
        return self.head(fused.reshape(len(values), -1)).squeeze(1)


def validation_rmse(rows, predicted):
    error_sq = (predicted - rows["true_rul_cycles"].to_numpy()) ** 2
    return float(np.sqrt(pd.Series(error_sq).groupby(rows["unit"].to_numpy()).mean()).mean())


def pad_features(features, train_indexes, device):
    prepared = []
    for stream in zip(*features):
        train_values = np.concatenate([stream[index] for index in train_indexes])
        centre = train_values.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = train_values.std(axis=0, dtype=np.float64).astype(np.float32)
        scale[scale < 1e-8] = 1.0
        lengths = np.asarray([len(values) for values in stream], dtype=np.int64)
        shape = (len(stream), int(lengths.max()), stream[0].shape[-1])
        padded = np.zeros(shape, dtype=np.float32)
        for index, values in enumerate(stream):
            padded[index, :len(values)] = (values - centre) / scale
        prepared.append((torch.from_numpy(padded).to(device), lengths, centre, scale))
    return prepared


def get_batch(prepared, indexes, device):
    selected = torch.as_tensor(indexes, device=device)
    return [(values[selected, :lengths[indexes].max()].contiguous(),
             torch.as_tensor(lengths[indexes] - 1, device=device))
            for values, lengths, _, _ in prepared]


@torch.no_grad()
def predict(model, indexes, prepared, device, batch_size, target_scale, native):
    model.eval()
    results = np.empty(len(prepared[0][1]), dtype=np.float64)
    lengths = prepared[0][1][indexes]
    order = indexes[np.argsort(lengths, kind="stable")]
    for start in range(0, len(order), batch_size):
        batch = order[start:start + batch_size]
        values = model(get_batch(prepared, batch, device)).cpu().numpy().astype(np.float64)
        results[batch] = np.maximum(values, 0) * target_scale if native else values * target_scale
    return results[indexes]


def fit(rows, model, prepared, roles, learning_rate, seed, device, native, smoke):
    rng = np.random.default_rng(seed)
    target_scale = 100. if native else float(rows.iloc[roles["train"]]["true_rul_cycles"].max())
    target = torch.as_tensor(rows["true_rul_cycles"].to_numpy() / target_scale,
                             dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    batch_size, epochs, patience = (128, 75, 12) if native else (32, 100, 14)
    best, best_epoch, state = float("inf"), 0, None
    for epoch in range(1, (2 if smoke else epochs) + 1):
        model.train()
        train = roles["train"]
        if native:
            train = rng.permutation(train)
        else:
            order = train[np.argsort(prepared[0][1][train], kind="stable")]
            train = np.concatenate([rng.permutation(chunk) for chunk in np.array_split(order, 4)])
        batches = [train[start:start + batch_size] for start in range(0, len(train), batch_size)]
        for batch_index in rng.permutation(len(batches)):
            batch = batches[batch_index]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(get_batch(prepared, batch, device))
            loss = F.mse_loss(prediction, target[batch])
            loss.backward()
            optimizer.step()
        val = roles["validation"]
        estimated = predict(model, val, prepared, device, batch_size, target_scale, native)
        score = validation_rmse(rows.iloc[val], estimated)
        if score < best:
            best, best_epoch = score, epoch
            state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch - best_epoch >= patience:
            break
    assert state is not None and np.isfinite(best)
    return {"validation_device_rmse": best, "best_epoch": best_epoch, "epochs_run": epoch,
            "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
            "target_scale": target_scale, "batch_size": batch_size}, state


def make_model(name, candidate, dimensions, device):
    return (PM2FN() if name == "pm2fn_native" else RecurrentControl(dimensions, candidate, name)).to(device)


def metrics(reported, out):
    reported = reported.assign(error=reported["predicted_rul_cycles"] - reported["true_rul_cycles"])
    device_rows = []
    for (model, seed, fold, unit), part in reported.groupby(["model", "seed", "outer_fold", "unit"]):
        errors = part["error"].to_numpy()
        device_rows.append({"model": model, "seed": seed, "outer_fold": fold, "unit": unit,
                            "prefixes": len(errors), "RMSE": np.sqrt(np.mean(errors ** 2)),
                            "MAE": np.abs(errors).mean(), "P90AE": np.quantile(np.abs(errors), .9)})
    per_seed = pd.DataFrame(device_rows)
    per_seed.to_csv(out / "device_seed_metrics.csv", index=False)
    per_device = per_seed.groupby(["model", "outer_fold", "unit"], as_index=False)[METRICS].mean()
    per_device.to_csv(out / "device_metrics.csv", index=False)
    table = per_device.groupby("model")[METRICS].mean()
    table["devices"] = per_device.groupby("model")["unit"].nunique()
    table.sort_values("RMSE").to_csv(out / "summary.csv")


def run(args):
    root, out = args.workspace.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    assert not any(out.iterdir()), "Use an empty output directory"
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    native = args.track == "native"
    folds, sources = load_folds(root, native, args.ac_task)
    references, reference_sources = load_references(root, native, args.ac_task)
    prepare_targets(folds, references, native, root)
    if args.ac_task in AC_STRATA:
        di_provenance = verify_stratum_inputs(root, args.ac_task, folds, sources, out)
        sources.append(root / AC.with_name(args.ac_task) / "summary_metrics.csv")
    else:
        di_provenance = None
    inputs, feature_sources = (prepare_native if native else prepare_scalar)(root, folds, out)
    comparisons = {"pm2fn_native": (0.001, 0.0003, 0.00003, 0.00001)} if native else dict.fromkeys(SCALAR_MODELS, (16, 32))
    save_json(out / "run_manifest.json", {
        "task": args.track, "ac_task": None if native else args.ac_task,
        "stratum_input_verification": di_provenance, "smoke": args.smoke, "seeds": list(SEEDS),
        "candidates": comparisons, "candidate_axis": "Adam learning rate" if native else "hidden width",
        "selection_metric": "mean of inner-validation device-level RMSE",
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "statsmodels": statsmodels.__version__,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "script_sha256": sha(Path(__file__)),
        "inputs": {path.relative_to(root).as_posix(): sha(path)
                   for path in sources + reference_sources + feature_sources},
    })
    selected_predictions, selected_validation = [], []
    trial_file = out / "search_trials.csv"
    for rows in (folds[:1] if args.smoke else folds):
        fold = int(rows["outer_fold"][0])
        roles = {role: np.flatnonzero(rows["split"] == role) for role in ("train", "validation", "test")}
        rows.to_csv(out / f"fold_{fold}_endpoints.csv", index=False)
        for name, candidates in comparisons.items():
            features = [inputs[(row.unit, row.endpoint)][name] for row in rows.itertuples()]
            prepared = pad_features(features, roles["train"], device)
            dimensions = [stream[0].shape[-1] for stream in prepared]
            save_json(out / f"fold_{fold}_{name}_normalisation.json",
                      [{"centre": stream[2].tolist(), "scale": stream[3].tolist()} for stream in prepared])
            for seed in (SEEDS[:1] if args.smoke else SEEDS):
                trials = []
                best_score, best_state, best_candidate = float("inf"), None, None
                for candidate in (candidates[:1] if args.smoke else candidates):
                    torch.manual_seed(seed)
                    model = make_model(name, candidate, dimensions, device)
                    info, state = fit(rows, model, prepared, roles, candidate if native else .003,
                                      seed, device, native, args.smoke)
                    trials.append({"model": name, "outer_fold": fold, "seed": seed,
                                   "candidate": candidate, **info})
                    if info["validation_device_rmse"] < best_score:
                        best_score, best_state, best_candidate = info["validation_device_rmse"], state, candidate
                for trial in trials:
                    trial["selected"] = trial["candidate"] == best_candidate
                pd.DataFrame(trials).to_csv(trial_file, mode="a", header=not trial_file.exists(), index=False)
                best_trial = next(trial for trial in trials if trial["selected"])
                model = make_model(name, best_candidate, dimensions, device)
                model.load_state_dict(best_state)
                for role, destination in (("test", selected_predictions), ("validation", selected_validation)):
                    indexes = roles[role]
                    predicted = predict(model, indexes, prepared, device, best_trial["batch_size"],
                                        best_trial["target_scale"], native)
                    destination.append(rows.iloc[indexes][[*KEYS, "true_rul_cycles"]].assign(
                        model=name, seed=seed, role=role, predicted_rul_cycles=predicted))
                print(f"{args.track} fold={fold} {name} seed={seed} candidate={best_candidate} "
                      f"val_rmse={best_score:.3f}", flush=True)
            pd.concat(selected_predictions).to_csv(out / "test_predictions.csv", index=False)
            pd.concat(selected_validation).to_csv(out / "validation_predictions.csv", index=False)

    reported = pd.concat(selected_predictions)
    if not args.smoke:
        reported = pd.concat([reported, references[references["role"] == "test"][reported.columns]])
    reported.to_csv(out / "test_with_frozen_references.csv", index=False)
    metrics(reported, out)
    if di_provenance is not None and not args.smoke:
        verify_stratum_reference_metrics(root, args.ac_task, out)
    save_json(out / "status.json", {"complete": True, "smoke": args.smoke})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--track", choices=("scalar", "native"), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ac-task", choices=("ACAll", *AC_STRATA), default="ACAll")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.track == "native" and args.ac_task != "ACAll":
        parser.error("--ac-task applies to --track scalar")
    run(args)
