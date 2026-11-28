"""Replay published Weibull checkpoints and fit the author model on matched folds."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn

from run import (KEYS, PRONO, RAW, SEEDS, load_folds, load_references, metrics,
                 prepare_targets, save_json, sha, validation_rmse)

COMMIT = "c430d4b710450a1661e528675a6c1ccc64bc98e2"
PROFILES = (
    {"source_seed": 5018061, "layers": 2, "width": 32, "dropout": .25,
     "learning_rate": .01, "batch_size": 32, "lambda": 2.277288339434059},
    {"source_seed": 1452705, "layers": 7, "width": 128, "dropout": 0.,
     "learning_rate": .001, "batch_size": 512, "lambda": 1.8163139076905388},
)
MODEL = "weibull_official"
BETA = 2.
SECONDS_PER_DAY = 86400.


def verify_source(upstream):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=upstream, text=True).strip()
    assert commit == COMMIT, commit
    assert not subprocess.check_output(["git", "status", "--porcelain"], cwd=upstream, text=True).strip()
    sys.path.insert(0, str(upstream))


def replay_checkpoints(upstream, out):
    from src.models.loss import RMSELoss, RMSLELoss
    from src.models.model import Net
    from sklearn.metrics import r2_score

    folder = upstream / "data/processed/FEMTO"
    with h5py.File(folder / "x_test.hdf5", "r") as handle:
        inputs = torch.tensor(handle["x_test"][:], dtype=torch.float32)
    with h5py.File(folder / "y_test.hdf5", "r") as handle:
        targets = torch.tensor(handle["y_test"][:, 1:2], dtype=torch.float32)
    index = np.argsort(targets.numpy().ravel())
    table = pd.read_csv(upstream / "models/final/femto_results_filtered.csv")
    records = []
    for profile in PROFILES:
        row = table.loc[table["rnd_seed_input"].eq(profile["source_seed"]) &
                        table["loss_func"].eq("weibull_only_rmsle")].iloc[0]
        path = upstream / "models/final/top_models_femto" / row["model_checkpoint_name"]
        safe = [(Net, "model.Net"), nn.Linear, nn.ModuleList, nn.Dropout]
        with torch.serialization.safe_globals(safe):
            model = torch.load(path, map_location="cpu", weights_only=True).eval()
        with torch.no_grad():
            estimated = torch.cat([model(batch) for batch in inputs.split(100)])
        smoothed = np.convolve(estimated.numpy().ravel()[index], np.ones(12) / 12, "valid")
        values = {"r2_test": r2_score(targets, estimated),
                  "r2_test_avg": r2_score(targets[index][11:], smoothed),
                  "loss_mae_test": nn.L1Loss()(estimated, targets).item(),
                  "loss_rmse_test": RMSELoss()(estimated, targets).item(),
                  "loss_rmsle_test": RMSLELoss()(estimated, targets).item()}
        for name, value in values.items():
            records.append({"checkpoint_seed": profile["source_seed"], "metric": name,
                            "archived": float(row[name]), "replayed": value,
                            "absolute_difference": abs(value - row[name]), "test_records": len(inputs),
                            "checkpoint_sha256": sha(path)})
    pd.DataFrame(records).to_csv(out / "original_checkpoint_replay.csv", index=False)


def spectral_inputs(root, folds, out):
    from src.features.build_features import create_fft

    table_path = root / PRONO / "raw_features/pronostia.csv"
    table = pd.read_csv(table_path, usecols=["unit_id", "cycle", "source_file", "h_mean"])
    table = table.set_index(["unit_id", "cycle"])
    endpoints = pd.concat(folds).drop_duplicates(["unit", "endpoint"])
    spectra, sources = {}, []
    for row in endpoints.itertuples():
        record = table.loc[(row.unit, row.endpoint)]
        path = RAW.joinpath(*Path(record.source_file).parts[-3:])
        assert path.parent.name == row.unit
        values = np.loadtxt(root / path, delimiter=",", usecols=(-2,), dtype=np.float64)
        assert len(values) == 2560 and np.isfinite(values).all()
        np.testing.assert_allclose(values.mean(), record.h_mean, rtol=1e-6, atol=1e-7)
        _, _, _, fft = create_fft(pd.DataFrame({"acc_horz": values}), y_name="acc_horz",
                                 sample_freq=25600., window="kaiser", beta=3)
        spectra[(row.unit, row.endpoint)] = fft.reshape(-1, 64).max(axis=1)
        sources.append({"file": path.relative_to(RAW).as_posix(), "sha256": sha(root / path)})
    pd.DataFrame(sources).to_csv(out / "public_spectrum_inputs.csv", index=False)
    durations = (table.reset_index().groupby("unit_id")["cycle"].max() - 1) * 10 / SECONDS_PER_DAY
    return spectra, durations


@torch.no_grad()
def predict(net, features, indexes):
    net.eval()
    return 100. * (1. - net(features[indexes]).cpu().numpy().ravel().astype(np.float64))


def fit(rows, features, roles, profile, seed, eta, device):
    from src.models.loss import WeibullLossRMSLE
    from src.models.model import Net

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net(20, profile["layers"], profile["width"], profile["dropout"]).to(device)
    criterion = WeibullLossRMSLE()
    target = torch.tensor(1. - rows["true_rul_cycles"].to_numpy() / 100., dtype=torch.float32,
                          device=device).view(-1, 1)
    ages = torch.tensor((rows["endpoint"].to_numpy() - 1) * 10. / SECONDS_PER_DAY,
                        dtype=torch.float32, device=device).view(-1, 1)
    optimizer = torch.optim.Adam(net.parameters(), lr=profile["learning_rate"])
    best, best_epoch, state = float("inf"), 0, None
    validation = roles["validation"]
    train = roles["train"]
    size = profile["batch_size"]
    for epoch in range(1, 301):
        net.train()
        order = rng.permutation(train)
        for start in range(0, len(order), size):
            batch = order[start:start + size]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(net(features[batch]), target[batch], ages[batch],
                             lambda_mod=profile["lambda"], eta=eta, beta=BETA)
            loss.backward()
            optimizer.step()
        score = validation_rmse(rows.iloc[validation], predict(net, features, validation))
        if score < best:
            best, best_epoch = score, epoch
            state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
        if epoch - best_epoch >= 30:
            break
    assert state is not None and np.isfinite(best)
    net.load_state_dict(state)
    info = {"validation_device_rmse": best, "best_epoch": best_epoch, "epochs_run": epoch,
            "trainable_parameters": sum(parameter.numel() for parameter in net.parameters())}
    return info, net


def run(args):
    from importlib.metadata import version

    root, upstream, out = args.workspace.resolve(), args.upstream.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    assert not any(out.iterdir()), "Use an empty output directory"
    verify_source(upstream)
    from src.data.data_utils import get_min_max, scaler

    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    replay_checkpoints(upstream, out)
    folds, fold_sources = load_folds(root, True)
    references, reference_sources = load_references(root, True)
    prepare_targets(folds, references, True, root)
    spectra, durations = spectral_inputs(root, folds, out)
    source_paths = fold_sources + reference_sources + [root / PRONO / "raw_features/pronostia.csv"]
    save_json(out / "run_manifest.json", {
        "model": MODEL, "official_repository": "https://github.com/tvhahn/weibull-knowledge-informed-ml",
        "official_commit": COMMIT, "profiles": list(PROFILES), "seeds": list(SEEDS),
        "selection_metric": "mean of inner-validation device-level RMSE",
        "local_script_sha256": sha(Path(__file__)), "shared_runner_sha256": sha(Path(__file__).with_name("run.py")),
        "dependencies": {pkg: version(pkg) for pkg in
                         ("torch", "numpy", "pandas", "scipy", "matplotlib", "h5py", "seaborn", "scikit-learn")},
        "frozen_inputs": {path.relative_to(root).as_posix(): sha(path) for path in source_paths},
        "upstream_inputs": {path.relative_to(upstream).as_posix(): sha(path)
                            for path in [upstream / "src/models/model.py", upstream / "src/models/loss.py",
                                         upstream / "src/features/build_features.py",
                                         upstream / "src/data/data_utils.py",
                                         *sorted((upstream / "models/final/top_models_femto").glob("*.pt")),
                                         upstream / "models/final/femto_results_filtered.csv",
                                         upstream / "data/processed/FEMTO/x_test.hdf5",
                                         upstream / "data/processed/FEMTO/y_test.hdf5"]},
    })
    prediction_lists = {"test": [], "validation": []}
    trials = []
    for rows in folds:
        fold = int(rows["outer_fold"][0])
        roles = {role: np.flatnonzero(rows["split"] == role) for role in ("train", "validation", "test")}
        train = roles["train"]
        inputs = np.stack([spectra[(row.unit, row.endpoint)] for row in rows.itertuples()])
        lo, hi = get_min_max(inputs[train])
        features = torch.tensor(scaler(inputs, lo, hi), dtype=torch.float32, device=device)
        train_devices = rows.iloc[train]["unit"].unique()
        eta = float(np.sqrt(np.mean(durations.loc[train_devices].to_numpy() ** BETA)))
        save_json(out / f"fold_{fold}_fit.json", {"minimum": lo, "maximum": hi, "eta_days": eta,
                                                  "beta": BETA, "train_devices": list(train_devices)})
        for seed in SEEDS:
            candidates, nets = [], []
            for profile in PROFILES:
                info, net = fit(rows, features, roles, profile, seed, eta, device)
                candidates.append({"model": MODEL, "outer_fold": fold, "seed": seed,
                                   "candidate": profile["source_seed"], **info})
                nets.append(net)
            best = int(np.argmin([entry["validation_device_rmse"] for entry in candidates]))
            for index, trial in enumerate(candidates):
                trial["selected"] = index == best
            trials.extend(candidates)
            for role, predictions in prediction_lists.items():
                indexes = roles[role]
                predictions.append(rows.iloc[indexes][[*KEYS, "true_rul_cycles"]].assign(
                    model=MODEL, seed=seed, role=role, predicted_rul_cycles=predict(nets[best], features, indexes)
                ))
            print(f"fold={fold} seed={seed} profile={candidates[best]['candidate']} "
                  f"val_rmse={candidates[best]['validation_device_rmse']:.3f}", flush=True)
        pd.DataFrame(trials).to_csv(out / "search_trials.csv", index=False)
        for role, predictions in prediction_lists.items():
            pd.concat(predictions).to_csv(out / f"{role}_predictions.csv", index=False)
    metrics(pd.concat(prediction_lists["test"]), out)
    save_json(out / "status.json", {"complete": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    run(parser.parse_args())
