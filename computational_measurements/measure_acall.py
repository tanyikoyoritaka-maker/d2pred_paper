"""Time the frozen ACAll DI-to-RUL path on its held-out endpoints."""
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import statsmodels
import torch

root = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2]).resolve()
code = root / "d2pred_code_store"
sys.path.insert(0, str(code / "src"))
import run_ac_nested_gru_rerun as runner
from analysis.causal_decomposition import CausalDecompositionConfig, StableStageConfig

result = code / "results/two_stage_strict_v1/main_comparison/ACAll"
model_name = "d2pred_expert_exact_v1"
seeds = (17, 42, 73)
device = torch.device("cuda:0")
assert torch.cuda.is_available()
checks = pd.read_csv(result / "checksum_manifest.csv").set_index("path")
inputs = {}

def verified(path):
    path = result / path
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == checks.loc[str(path.relative_to(result)), "sha256"], path
    inputs[str(path.relative_to(root))] = digest
    return path

def load(path, device):
    return torch.load(verified(path), map_location=device, weights_only=False)

di_path = code / "data/DI/DI_df.csv"
di = pd.read_csv(di_path, usecols=["unit", "time_cycles", "HI"]).sort_values(["unit", "time_cycles"])
series = {int(u): (d.time_cycles.to_numpy(), d.HI.to_numpy(dtype=np.float32)) for u, d in di.groupby("unit")}
test = pd.read_csv(verified("test_predictions.csv")).query("model == @model_name").set_index(
    ["outer_fold", "unit", "endpoint", "seed"])
rows_out = []
max_error = 0
with torch.inference_mode():
    for fold in range(3):
        cache = load(f"cache/outer_fold_{fold}_rows.pt", "cpu")
        trend_weights = load(f"fusion/outer_fold_{fold}/ACAll/fusion_checkpoint.pt", device)
        trend = runner.StageAwareTrendAutoencoder().to(device).eval()
        trend.load_state_dict(trend_weights["model_state_dict"])
        stable = StableStageConfig(**trend_weights["stable_stage"])
        settings = CausalDecompositionConfig(**trend_weights["decomposition"])
        models = []
        for seed in seeds:
            prefix = f"runs/outer_fold_{fold}/seed_{seed}/{model_name}"
            predictor = runner.make_model(model_name).to(device).eval()
            predictor.load_state_dict(load(f"{prefix}/best_checkpoint.pt", device)["model_state_dict"])
            report = json.loads(verified(f"{prefix}/metadata.json").read_text())
            models.append((predictor, report))
        norm = models[0][1]["normalization"]
        scale = models[0][1]["target_scale_cycles"]
        assert all(m["normalization"] == norm and m["target_scale_cycles"] == scale for _, m in models)

        def run_prefix(row, observed):
            start = time.perf_counter()
            dwc, edc, metadata = runner.stage_aware_causal_decompose(
                observed, trend, stable, settings, device, return_candidates=True)
            after_decomp = time.perf_counter()
            tokens, mask, points = runner.event_tokens(edc)
            after_aep = time.perf_counter()
            live = {
                **row, "di": runner.resize(observed), "dwc": runner.resize(dwc),
                "edc": runner.resize(edc), "tokens": tokens, "token_mask": mask,
                "trend_candidates": np.stack([runner.resize(metadata[key]) for key in ("wiener_candidate", "stl_candidate")]),
                "stable_fraction": np.float32(metadata["stable_fraction"]),
                "wiener_reliability": np.float32(metadata["wiener_reliability"]),
            }
            inputs_cpu, _, _ = runner.PrefixDataset([live], norm, scale, model_name)[0]
            gpu_inputs = {key: value.unsqueeze(0).to(device) for key, value in inputs_cpu.items()}
            torch.cuda.synchronize()
            ready = time.perf_counter()
            values = torch.stack([runner.forward_model(model, model_name, gpu_inputs) for model, _ in models]).cpu().numpy() * scale
            mean = float(values.mean())
            end = time.perf_counter()
            times = np.diff([start, after_decomp, after_aep, ready, end]) * 1000
            return live, points, values.reshape(-1), mean, times

        test_rows = [row for row in cache["rows"] if row["split"] == "test"]
        schedule = np.random.default_rng(20261120 + fold).permutation(len(test_rows))
        for i in schedule[:5]:
            row = test_rows[i]
            run_prefix(row, series[row["unit"]][1][:row["prefix_length"]])
        for i in schedule:
            row = test_rows[i]
            unit, length, endpoint = row["unit"], row["prefix_length"], row["endpoint"]
            cycles, values = series[unit]
            assert cycles[length - 1] == endpoint
            live, points, predictions, mean, timings = run_prefix(row, values[:length])
            for key in ("di", "dwc", "edc", "trend_candidates", "tokens"):
                np.testing.assert_allclose(live[key], row[key], rtol=1e-5, atol=2e-5)
            np.testing.assert_array_equal(live["token_mask"], row["token_mask"])
            assert points == row["change_points"]
            recorded = np.array([test.loc[(fold, unit, endpoint, seed), "predicted_rul_cycles"] for seed in seeds])
            np.testing.assert_allclose(predictions, recorded, rtol=1e-5, atol=0.002)
            max_error = max(max_error, np.abs(predictions - recorded).max())
            rows_out.append([fold, unit, length, *timings, timings.sum()])
        print(f"Timed fold {fold} ({len(test_rows)} endpoints)", flush=True)

measurements = pd.DataFrame(rows_out, columns=[
    "outer_fold", "unit", "prefix_length", "decomposition_ms", "aep_ms",
    "prepare_and_transfer_ms", "predictor_and_readout_ms", "di_to_rul_ms",
])
assert len(measurements) == len(test) // len(seeds) == 658
assert measurements.unit.nunique() == 33
measurements.to_csv(output / "acall_prefix_latency.csv", index=False)
source = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
          for path in [di_path, Path(runner.__file__), code / "src/analysis/causal_decomposition.py",
                       code / "src/analysis/ac_cpm_core.py", code / "src/analysis/theory_aligned_decomposition.py"]}
protocol = {
    "scope": "658 frozen ACAll outer-test DI prefixes, three sequential seed checkpoints evaluated at batch size one on each prefix",
    "boundary": "Synchronous wall time from in-memory authorised scalar DI to a host-side ensemble RUL value. Includes frozen trend fusion, EDC, AEP, resizing, normalisation, transfers and readout. Excludes acquisition, upstream raw-to-DI, checkpoint loading, data I/O and queueing.",
    "warmup": "Five prefixes per fold, then one timed pass per eligible prefix in seeded shuffled order.",
    "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
    "statsmodels": statsmodels.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
    "cpu": subprocess.check_output(["lscpu"], text=True).split("Model name:", 1)[1].splitlines()[0].strip(),
    "gpu": torch.cuda.get_device_name(), "max_batch1_prediction_difference_cycles": float(max_error),
    "frozen_files": inputs | source,
}
(output / "timing_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
print(measurements.describe(percentiles=[.5,.95]).round(3).to_string())
