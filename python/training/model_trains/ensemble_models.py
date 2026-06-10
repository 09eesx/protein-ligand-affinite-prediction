import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from python.training.model_trains.benchmark_models import (
    DEVICE,
    ProcessedGraphDataset,
    build_model,
    compute_metrics,
    predict_loader,
    set_seed,
)


def generate_weight_vectors(n_models, step):
    """Generate non-negative weight vectors summing to 1 with discrete step."""
    total = int(round(1.0 / step))
    for parts in itertools.product(range(total + 1), repeat=n_models):
        if sum(parts) == total:
            weights = np.array(parts, dtype=float) / float(total)
            yield weights


def split_threeway(n_items, train_ratio, ensemble_ratio, seed):
    if n_items < 3:
        raise ValueError('Three-way split icin en az 3 ornek gerekiyor.')

    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_items, generator=generator).tolist()
    train_size = max(int(train_ratio * n_items), 1)
    ensemble_size = max(int(ensemble_ratio * n_items), 1)
    ensemble_size = min(ensemble_size, n_items - train_size - 1)
    train_size = min(train_size, n_items - ensemble_size - 1)
    return perm[:train_size], perm[train_size:train_size + ensemble_size], perm[train_size + ensemble_size:]


def train_model_get_preds(
    model_name,
    dataset,
    train_idx,
    val_idx,
    epochs,
    batch_size,
    lr,
    patience,
    min_delta,
    weight_decay,
    eval_loader=None,
):
    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    sample = dataset[train_idx[0]]
    model = build_model(model_name, sample).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6
    )
    loss_fn = torch.nn.MSELoss()

    best_state = None
    best_mse = float("inf")
    best_epoch = 0
    no_improve = 0
    stopped_epoch = epochs
    last_train_loss = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for data in train_loader:
            data = data.to(DEVICE)
            pred = model(data).squeeze()
            loss = loss_fn(pred, data.y.squeeze())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        last_train_loss = total_loss / max(len(train_loader), 1)

        model.eval()
        val_preds = []
        val_targets = []
        with torch.no_grad():
            for data in val_loader:
                pred = model(data).squeeze()
                val_preds.extend(pred.cpu().numpy().reshape(-1))
                val_targets.extend(data.y.cpu().numpy().reshape(-1))

        mse, rmse, mae, pearson_r = compute_metrics(val_preds, val_targets)
        scheduler.step(mse)

        if (best_mse - mse) > min_delta:
            best_mse = mse
            best_epoch = epoch
            no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1

        if no_improve >= patience:
            stopped_epoch = epoch
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Recompute predictions with best checkpoint.
    model.eval()
    val_preds = []
    val_targets = []
    with torch.no_grad():
        for data in val_loader:
            pred = model(data).squeeze()
            val_preds.extend(pred.cpu().numpy().reshape(-1))
            val_targets.extend(data.y.cpu().numpy().reshape(-1))

    mse, rmse, mae, pearson_r = compute_metrics(val_preds, val_targets)
    metrics = {
        "train_loss": float(last_train_loss),
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "pearson_r": pearson_r,
        "best_epoch": int(best_epoch if best_epoch > 0 else stopped_epoch),
        "stopped_epoch": int(stopped_epoch),
    }
    eval_preds = None
    eval_targets = None
    if eval_loader is not None:
        eval_preds, eval_targets = predict_loader(model, eval_loader)
    return np.array(val_preds), np.array(val_targets), metrics, eval_preds, eval_targets


def search_best_ensemble(model_preds, val_targets, step):
    """
    model_preds: dict[name] -> np.array(preds)
    returns: best ensemble dict with weights and metrics
    """
    model_names = list(model_preds.keys())
    best = None

    for weights in generate_weight_vectors(len(model_names), step):
        if np.count_nonzero(weights) == 0:
            continue
        ensemble_pred = np.zeros_like(val_targets, dtype=float)
        for i, name in enumerate(model_names):
            ensemble_pred += weights[i] * model_preds[name]

        mse, rmse, mae, pearson_r = compute_metrics(ensemble_pred, val_targets)
        candidate = {
            "models": model_names,
            "weights": [float(w) for w in weights],
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "pearson_r": pearson_r,
        }

        if best is None or candidate["mse"] < best["mse"]:
            best = candidate

    return best


def summarize(values):
    arr = np.array(values, dtype=float)
    return float(np.mean(arr)), float(np.std(arr))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pt-path", type=str, required=True, help="Path to final/ folder or pdbbind_refined_dataset.pt")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gat", "gcn", "sage", "gin", "sage_plus", "gin_plus", "egnn"],
    )
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--ensemble-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-runs", type=int, default=3)
    parser.add_argument("--seed-step", type=int, default=17)
    parser.add_argument("--top-k", type=int, default=3, help="Top-k single models to build ensemble from")
    parser.add_argument("--weight-step", type=float, default=0.1, help="Discrete step for ensemble weights")
    parser.add_argument("--tuning-json", type=str, default="", help="Optional tuning_results.json to reuse best per-model configs")
    parser.add_argument("--weights-only", action="store_true", help="Use torch.load(..., weights_only=True)")
    parser.add_argument("--save-json", type=str, default="")
    args = parser.parse_args()

    dataset = ProcessedGraphDataset(args.pt_path, weights_only=args.weights_only)
    if len(dataset) < 2:
        raise ValueError("Karsilastirma icin en az 2 ornek gerekiyor.")

    tuning_config = {}
    if args.tuning_json:
        tuning_raw = json.loads(Path(args.tuning_json).read_text(encoding="utf-8"))
        for model_name, model_result in tuning_raw.items():
            best_trial = model_result.get("best_trial") or {}
            tuning_config[model_name] = best_trial.get("config") or {}

    allowed_models = {"gat", "gcn", "sage", "gin", "sage_plus", "gin_plus", "egnn"}
    for model_name in args.models:
        if model_name not in allowed_models:
            raise ValueError(f"Bilinmeyen model: {model_name}")

    run_summaries = []
    print(f"Toplam ornek: {len(dataset)} | NumRuns: {args.num_runs}")

    for run_idx in range(args.num_runs):
        run_seed = args.seed + run_idx * args.seed_step
        set_seed(run_seed)

        train_idx, val_idx, test_idx = split_threeway(
            len(dataset),
            args.train_ratio,
            args.ensemble_ratio,
            run_seed,
        )
        test_loader = DataLoader(Subset(dataset, test_idx), batch_size=args.batch_size, shuffle=False)
        print(f"\n=== Run {run_idx+1}/{args.num_runs} | seed={run_seed} ===")
        print(f"Train: {len(train_idx)} | EnsVal: {len(val_idx)}")

        per_model = {}
        val_targets_ref = None
        test_targets_ref = None

        for model_name in args.models:
            model_cfg = tuning_config.get(model_name, {})
            lr = model_cfg.get("lr", args.lr)
            batch_size = model_cfg.get("batch_size", args.batch_size)
            patience = model_cfg.get("patience", args.patience)
            min_delta = model_cfg.get("min_delta", args.min_delta)
            weight_decay = model_cfg.get("weight_decay", args.weight_decay)

            preds, targets, metrics, test_preds, test_targets = train_model_get_preds(
                model_name=model_name,
                dataset=dataset,
                train_idx=train_idx,
                val_idx=val_idx,
                epochs=args.epochs,
                batch_size=batch_size,
                lr=lr,
                patience=patience,
                min_delta=min_delta,
                weight_decay=weight_decay,
                eval_loader=test_loader,
            )
            per_model[model_name] = {
                "preds": preds,
                "test_preds": test_preds,
                "metrics": metrics,
            }
            val_targets_ref = targets
            test_targets_ref = test_targets
            test_mse, test_rmse, test_mae, test_pearson_r = compute_metrics(test_preds, test_targets)
            print(
                f"{model_name.upper()} | "
                f"EnsValMSE={metrics['mse']:.4f}, TestMSE={test_mse:.4f}, "
                f"TestR={test_pearson_r:.4f}, BestEpoch={metrics['best_epoch']}"
            )

        ranked_models = sorted(per_model.items(), key=lambda x: x[1]["metrics"]["mse"])
        top_models = [name for name, _ in ranked_models[: max(1, args.top_k)]]
        top_preds = {name: per_model[name]["preds"] for name in top_models}
        top_test_preds = {name: per_model[name]["test_preds"] for name in top_models}
        best_single_name = ranked_models[0][0]
        best_single_test_preds = per_model[best_single_name]["test_preds"]
        best_single_mse, best_single_rmse, best_single_mae, best_single_pearson_r = compute_metrics(
            best_single_test_preds,
            test_targets_ref,
        )
        best_single_metrics = {
            "mse": best_single_mse,
            "rmse": best_single_rmse,
            "mae": best_single_mae,
            "pearson_r": best_single_pearson_r,
        }

        best_ensemble = search_best_ensemble(top_preds, val_targets_ref, step=args.weight_step)
        ensemble_test_pred = np.zeros_like(test_targets_ref, dtype=float)
        for model_name, weight in zip(best_ensemble["models"], best_ensemble["weights"]):
            ensemble_test_pred += weight * top_test_preds[model_name]
        test_mse, test_rmse, test_mae, test_pearson_r = compute_metrics(ensemble_test_pred, test_targets_ref)
        best_ensemble["test_mse"] = test_mse
        best_ensemble["test_rmse"] = test_rmse
        best_ensemble["test_mae"] = test_mae
        best_ensemble["test_pearson_r"] = test_pearson_r
        gain = best_single_metrics["mse"] - best_ensemble["test_mse"]

        print(
            f"Best single: {best_single_name.upper()} | TestMSE={best_single_metrics['mse']:.4f} | "
            f"Best ensemble(top-{len(top_models)}): TestMSE={best_ensemble['test_mse']:.4f} | Gain={gain:.4f}"
        )

        run_summaries.append(
            {
                "seed": run_seed,
                "best_single": {
                    "model": best_single_name,
                    **best_single_metrics,
                },
                "ensemble": best_ensemble,
                "gain_mse": float(gain),
                "top_models": top_models,
            }
        )

    single_mse = [r["best_single"]["mse"] for r in run_summaries]
    ensemble_mse = [r["ensemble"]["mse"] for r in run_summaries]
    ensemble_test_mse = [r["ensemble"]["test_mse"] for r in run_summaries]
    gains = [r["gain_mse"] for r in run_summaries]

    single_mean, single_std = summarize(single_mse)
    ens_mean, ens_std = summarize(ensemble_mse)
    ens_test_mean, ens_test_std = summarize(ensemble_test_mse)
    gain_mean, gain_std = summarize(gains)

    print("\n=== Ensemble Summary ===")
    print(f"Best Single MSE: {single_mean:.4f}±{single_std:.4f}")
    print(f"Best Ensemble EnsVal MSE: {ens_mean:.4f}±{ens_std:.4f}")
    print(f"Best Ensemble Test MSE: {ens_test_mean:.4f}±{ens_test_std:.4f}")
    print(f"MSE Gain (single-ensemble): {gain_mean:.4f}±{gain_std:.4f}")

    result = {
        "config": {
            "models": args.models,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "patience": args.patience,
            "min_delta": args.min_delta,
            "num_runs": args.num_runs,
            "top_k": args.top_k,
            "weight_step": args.weight_step,
        },
        "summary": {
            "best_single_mse_mean": single_mean,
            "best_single_mse_std": single_std,
            "best_ensemble_ensval_mse_mean": ens_mean,
            "best_ensemble_ensval_mse_std": ens_std,
            "best_ensemble_test_mse_mean": ens_test_mean,
            "best_ensemble_test_mse_std": ens_test_std,
            "gain_mse_mean": gain_mean,
            "gain_mse_std": gain_std,
        },
        "runs": run_summaries,
    }

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nKaydedildi: {out_path}")


if __name__ == "__main__":
    main()

