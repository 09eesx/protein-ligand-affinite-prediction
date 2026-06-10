import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from benchmark_models import (
    ProcessedGraphDataset,
    set_seed,
    split_indices,
    train_and_eval,
)


def sample_log_uniform(low, high):
    return float(10 ** random.uniform(np.log10(low), np.log10(high)))


def generate_trial_params():
    # Lightweight random search space; no dataset changes.
    return {
        'lr': sample_log_uniform(5e-6, 3e-3),
        'batch_size': random.choice([32, 64, 96, 128]),
        'patience': random.choice([10, 15, 20, 25, 30]),
        'min_delta': random.choice([1e-5, 5e-5, 1e-4, 5e-4]),
        'weight_decay': random.choice([0.0, 1e-5, 1e-4, 1e-3]),
    }


def evaluate_config(model_name, dataset, cfg, args):
    run_metrics = []
    for run_idx in range(args.num_runs):
        run_seed = args.seed + run_idx * args.seed_step
        set_seed(run_seed)

        train_idx, val_idx = split_indices(len(dataset), args.train_ratio, run_seed)
        metrics = train_and_eval(
            model_name=model_name,
            dataset=dataset,
            train_idx=train_idx,
            val_idx=val_idx,
            epochs=args.epochs,
            batch_size=cfg['batch_size'],
            lr=cfg['lr'],
            patience=cfg['patience'],
            min_delta=cfg['min_delta'],
            weight_decay=cfg['weight_decay'],
            max_grad_norm=args.max_grad_norm,
        )
        run_metrics.append(metrics)

    mse_values = [m['mse'] for m in run_metrics]
    rmse_values = [m['rmse'] for m in run_metrics]
    mae_values = [m['mae'] for m in run_metrics]
    r_values = [m['pearson_r'] for m in run_metrics]
    best_epoch_values = [m['best_epoch'] for m in run_metrics]
    stop_epoch_values = [m['stopped_epoch'] for m in run_metrics]

    return {
        'objective_mse_mean': float(np.mean(mse_values)),
        'mse_mean': float(np.mean(mse_values)),
        'mse_std': float(np.std(mse_values)),
        'rmse_mean': float(np.mean(rmse_values)),
        'rmse_std': float(np.std(rmse_values)),
        'mae_mean': float(np.mean(mae_values)),
        'mae_std': float(np.std(mae_values)),
        'pearson_r_mean': float(np.mean(r_values)),
        'pearson_r_std': float(np.std(r_values)),
        'best_epoch_mean': float(np.mean(best_epoch_values)),
        'stopped_epoch_mean': float(np.mean(stop_epoch_values)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pt-path', type=str, required=True, help='Path to final/ folder or pdbbind_refined_dataset.pt')
    parser.add_argument(
        '--models',
        nargs='+',
        default=['gat', 'gcn', 'sage', 'gin', 'sage_plus', 'gin_plus', 'egnn'],
    )
    parser.add_argument('--trials', type=int, default=20)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--num-runs', type=int, default=2)
    parser.add_argument('--train-ratio', type=float, default=0.8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--seed-step', type=int, default=17)
    parser.add_argument('--weights-only', action='store_true', help='Use torch.load(..., weights_only=True)')
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--save-json', type=str, default='')
    args = parser.parse_args()

    dataset = ProcessedGraphDataset(args.pt_path, weights_only=args.weights_only)
    if len(dataset) < 2:
        raise ValueError('Karsilastirma icin en az 2 ornek gerekiyor.')

    allowed_models = {'gat', 'gcn', 'sage', 'gin', 'sage_plus', 'gin_plus', 'egnn'}
    for model_name in args.models:
        if model_name not in allowed_models:
            raise ValueError(f'Bilinmeyen model: {model_name}')

    print(f'Toplam ornek: {len(dataset)} | Trials: {args.trials} | Runs/Trial: {args.num_runs}')

    all_results = {}
    for model_name in args.models:
        print(f'\n=== Hyperparam tuning: {model_name.upper()} ===')
        trials = []
        best_trial = None

        for trial_idx in range(1, args.trials + 1):
            cfg = generate_trial_params()
            metrics = evaluate_config(model_name, dataset, cfg, args)

            trial = {
                'trial': trial_idx,
                'config': cfg,
                'metrics': metrics,
            }
            trials.append(trial)

            if best_trial is None or metrics['objective_mse_mean'] < best_trial['metrics']['objective_mse_mean']:
                best_trial = trial

            print(
                f"Trial {trial_idx}/{args.trials} | "
                f"lr={cfg['lr']:.2e}, bs={cfg['batch_size']}, pat={cfg['patience']}, md={cfg['min_delta']:.1e} | "
                f"MSE={metrics['mse_mean']:.4f}±{metrics['mse_std']:.4f}, "
                f"R={metrics['pearson_r_mean']:.4f}"
            )

        all_results[model_name] = {
            'best_trial': best_trial,
            'trials': trials,
        }

        best_cfg = best_trial['config']
        best_metrics = best_trial['metrics']
        print(
            f"Best {model_name.upper()} | "
            f"lr={best_cfg['lr']:.2e}, bs={best_cfg['batch_size']}, "
            f"pat={best_cfg['patience']}, md={best_cfg['min_delta']:.1e}, wd={best_cfg['weight_decay']:.1e} | "
            f"MSE={best_metrics['mse_mean']:.4f}±{best_metrics['mse_std']:.4f}, "
            f"R={best_metrics['pearson_r_mean']:.4f}"
        )

    print('\n=== Global Leaderboard (best trial per model, MSE mean artan) ===')
    leaderboard = []
    for model_name, model_result in all_results.items():
        best = model_result['best_trial']
        leaderboard.append((model_name, best))

    leaderboard.sort(key=lambda x: x[1]['metrics']['objective_mse_mean'])
    for rank, (model_name, best) in enumerate(leaderboard, start=1):
        cfg = best['config']
        met = best['metrics']
        print(
            f"{rank}. {model_name.upper()} | "
            f"MSE={met['mse_mean']:.4f}±{met['mse_std']:.4f}, "
            f"R={met['pearson_r_mean']:.4f} | "
            f"lr={cfg['lr']:.2e}, bs={cfg['batch_size']}, pat={cfg['patience']}, "
            f"md={cfg['min_delta']:.1e}, wd={cfg['weight_decay']:.1e}"
        )

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(all_results, indent=2), encoding='utf-8')
        print(f'\nKaydedildi: {out_path}')


if __name__ == '__main__':
    main()
