from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from torch_geometric.loader import DataLoader

from python.training.model_trains.benchmark_models import predict_loader, set_seed
from python.training.model_trains.evaluate_test_split import (
    build_model_from_checkpoint,
    denormalize,
    load_checkpoint,
    load_label_stats,
    load_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute full-dataset metrics for all saved benchmark models."
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="datasets/processed/dataset_pdbbind_refined/processed_data/final_pose/pdbbind_refined_dataset.pt",
        help="Processed dataset .pt path.",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default="artifacts/models/saved_models",
        help="Directory containing saved model checkpoints.",
    )
    parser.add_argument(
        "--label-stats-path",
        type=str,
        default="datasets/processed/dataset_pdbbind_refined/processed_data/label_stats.json",
        help="Path to label_stats.json.",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="artifacts/analysis/output/all_models_full_dataset_metrics.csv",
        help="Output CSV path for the combined metrics table.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights-only", action="store_true")
    return parser.parse_args()


def safe_pearson(y_true, y_pred) -> float:
    x = np.asarray(y_true, dtype=float)
    y = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 2 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def safe_spearman(y_true, y_pred) -> float:
    x = pd.Series(np.asarray(y_true, dtype=float))
    y = pd.Series(np.asarray(y_pred, dtype=float))
    mask = x.notna() & y.notna()
    x = x[mask]
    y = y[mask]
    if len(x) < 2:
        return 0.0
    corr = x.rank(method="average").corr(y.rank(method="average"))
    return 0.0 if pd.isna(corr) else float(corr)


def compute_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    return {
        "n": int(len(y_true)),
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "pearson_r": safe_pearson(y_true, y_pred),
        "spearman_r": safe_spearman(y_true, y_pred),
    }


def discover_models(models_dir: Path) -> list[Path]:
    preferred = [
        "gin_benchmark_best.pt",
        "sage_benchmark_best.pt",
        "gcn_benchmark_best.pt",
        "egnn_run1_best.pt",
        "gat_benchmark_best.pt",
    ]
    discovered = []
    for name in preferred:
        path = models_dir / name
        if path.exists():
            discovered.append(path)
    if not discovered:
        raise FileNotFoundError(f"No known benchmark checkpoints found in: {models_dir}")
    return discovered


def infer_model_name(model_path: Path) -> str:
    return model_path.stem.split("_")[0].upper()


def evaluate_full_dataset(records, model_path: Path, label_mean: float, label_std: float, batch_size: int) -> dict:
    graphs = [record["graph"] for record in records]
    sample_graph = graphs[0]
    checkpoint = load_checkpoint(str(model_path))
    model = build_model_from_checkpoint(checkpoint, sample_graph)

    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    pred_norm, true_norm = predict_loader(model, loader)
    pred_real = denormalize(pred_norm, label_mean, label_std)

    true_real = []
    fallback_true = denormalize(true_norm, label_mean, label_std)
    for record, fallback in zip(records, fallback_true):
        stored_real = record["label_real"]
        true_real.append(stored_real if stored_real is not None else float(fallback))

    metrics = compute_metrics(np.asarray(true_real, dtype=float), pred_real)
    metrics["model_name"] = infer_model_name(model_path)
    metrics["model_file"] = model_path.name
    return metrics


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    dataset_path = Path(args.dataset_path)
    models_dir = Path(args.models_dir)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    label_mean, label_std = load_label_stats(args.label_stats_path)
    model_paths = discover_models(models_dir)

    rows = []
    for model_path in model_paths:
        checkpoint = load_checkpoint(str(model_path))
        records = load_records(
            str(dataset_path),
            model_name=checkpoint.get('model_name', 'gcn'),
            checkpoint=checkpoint,
            weights_only=args.weights_only,
        )
        row = evaluate_full_dataset(records, model_path, label_mean, label_std, args.batch_size)
        rows.append(row)
        print(
            f"{row['model_name']}: n={row['n']} mse={row['mse']:.4f} rmse={row['rmse']:.4f} "
            f"mae={row['mae']:.4f} pearson_r={row['pearson_r']:.4f} spearman_r={row['spearman_r']:.4f}"
        )

    result = pd.DataFrame(rows)
    result = result[["model_name", "model_file", "n", "mse", "rmse", "mae", "pearson_r", "spearman_r"]]
    result = result.sort_values(["pearson_r", "rmse"], ascending=[False, True]).reset_index(drop=True)
    result.to_csv(output_csv, index=False)
    print(f"Saved combined metrics: {output_csv}")


if __name__ == "__main__":
    main()
