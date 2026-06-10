import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')


import matplotlib.pyplot as plt
import numpy as np
import torch
from torch_geometric.loader import DataLoader

from python.training.model_trains.benchmark_models import (
    DEVICE,
    _attach_pocket_feat,
    _is_hetero_graph,
    build_model,
    compute_metrics,
    predict_loader,
    preferred_graph_key,
    set_seed,
    split_indices,
)


def resolve_graph_key(model_name, checkpoint=None):
    if checkpoint is not None:
        graph_key = checkpoint.get('graph_key') or checkpoint.get('metadata', {}).get('graph_key')
        if graph_key:
            return str(graph_key)
    return preferred_graph_key(model_name)


def load_records(pt_path, model_name='gcn', checkpoint=None, weights_only=False):
    path = Path(pt_path)
    pt_files = sorted(path.glob('*.pt')) if path.is_dir() else [path]
    graph_key = resolve_graph_key(model_name, checkpoint)

    records = []
    for pt_file in pt_files:
        raw = torch.load(pt_file, map_location='cpu', weights_only=weights_only)
        items = raw if isinstance(raw, list) else raw.values()

        for item in items:
            if not isinstance(item, dict):
                continue

            graph = item.get(graph_key)
            if graph is None and graph_key != 'gnn_graph':
                graph = item.get('gnn_graph')
            label_norm = item.get('label_norm')
            label_real = item.get('label')
            if graph is None or label_norm is None:
                continue

            if not _is_hetero_graph(graph):
                graph = _attach_pocket_feat(graph)
            graph.y = torch.tensor([float(label_norm)], dtype=torch.float)
            records.append(
                {
                    'pdb': item.get('pdb', f'item_{len(records)}'),
                    'graph': graph,
                    'label_norm': float(label_norm),
                    'label_real': float(label_real) if label_real is not None else None,
                }
            )

    if not records:
        raise ValueError(f'No valid labeled records found under: {path}')

    return records


def load_model_checkpoint(model_path, sample_graph):
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    return build_model_from_checkpoint(checkpoint, sample_graph), checkpoint


def build_model_from_checkpoint(checkpoint, sample_graph):
    model_name = checkpoint.get('model_name')
    state_dict = checkpoint.get('state_dict') or checkpoint.get('model_state_dict')
    if model_name is None or state_dict is None:
        raise ValueError('Unsupported checkpoint format.')

    model = build_model(model_name, sample_graph)
    if model_name == 'egnn':
        state_dict = remap_legacy_egnn_state_dict(state_dict)
    model.load_state_dict(state_dict)
    model = model.to(DEVICE)
    model.eval()
    return model


def load_checkpoint(model_path):
    return torch.load(model_path, map_location='cpu', weights_only=False)


def remap_legacy_egnn_state_dict(state_dict):
    remapped = {}
    replacements = [
        ('np.', 'node_proj.'),
        ('pp.', 'pos_proj.'),
        ('layers.0.pe.', 'layer1.phi_e.'),
        ('layers.0.ph.', 'layer1.phi_h.'),
        ('layers.0.px.', 'layer1.phi_x.'),
        ('layers.1.pe.', 'layer2.phi_e.'),
        ('layers.1.ph.', 'layer2.phi_h.'),
        ('layers.1.px.', 'layer2.phi_x.'),
        ('l1.', 'lin1.'),
        ('l2.', 'lin2.'),
        ('l3.', 'lin3.'),
    ]

    for key, value in state_dict.items():
        new_key = key
        for old_prefix, new_prefix in replacements:
            if key.startswith(old_prefix):
                new_key = new_prefix + key[len(old_prefix):]
                break
        remapped[new_key] = value

    return remapped


def resolve_split_indices(records, checkpoint, train_ratio, seed):
    metadata = checkpoint.get('metadata', {}) or {}
    split = metadata.get('split', {}) or {}
    train_indices = split.get('train_indices')
    test_indices = split.get('test_indices') or split.get('val_indices')

    if train_indices is not None and test_indices is not None:
        train_idx = [int(idx) for idx in train_indices if 0 <= int(idx) < len(records)]
        test_idx = [int(idx) for idx in test_indices if 0 <= int(idx) < len(records)]
        if train_idx and test_idx:
            return train_idx, test_idx, 'checkpoint_metadata'

    train_idx, test_idx = split_indices(len(records), train_ratio, seed)
    return train_idx, test_idx, 'reconstructed_seed_split'


def load_label_stats(label_stats_path):
    payload = json.loads(Path(label_stats_path).read_text(encoding='utf-8'))
    mean = float(payload.get('mean'))
    std = float(payload.get('std'))
    return mean, std


def denormalize(values, label_mean, label_std):
    values = np.asarray(values, dtype=float)
    return values * label_std + label_mean


def save_predictions_csv(rows, output_path):
    with open(output_path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=['pdb', 'y_true_norm', 'y_pred_norm', 'y_true_real', 'y_pred_real', 'abs_error_real'],
        )
        writer.writeheader()
        writer.writerows(rows)


def save_scatter_plot(y_true, y_pred, pearson_r, rmse, output_path, model_name):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    min_val = float(min(y_true.min(), y_pred.min()))
    max_val = float(max(y_true.max(), y_pred.max()))

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(y_true, y_pred, alpha=0.75, s=28, color='#1f77b4', edgecolors='none')
    ax.plot([min_val, max_val], [min_val, max_val], linestyle='--', linewidth=1.5, color='#d62728')
    ax.set_xlabel('True Affinity')
    ax.set_ylabel('Predicted Affinity')
    ax.set_title(f'{model_name.upper()} Test Split Scatter')
    ax.text(
        0.04,
        0.96,
        f'Pearson r = {pearson_r:.3f}\nRMSE = {rmse:.3f}',
        transform=ax.transAxes,
        va='top',
        ha='left',
        bbox={'boxstyle': 'round', 'facecolor': 'white', 'alpha': 0.9, 'edgecolor': '#cccccc'},
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_residual_plot(y_true, y_pred, output_path, model_name):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residuals = y_pred - y_true

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    ax.scatter(y_pred, residuals, alpha=0.75, s=28, color='#2a9d8f', edgecolors='none')
    ax.axhline(0.0, linestyle='--', linewidth=1.5, color='#d62728')
    ax.set_xlabel('Predicted Affinity')
    ax.set_ylabel('Residual (Pred - True)')
    ax.set_title(f'{model_name.upper()} Residual Plot')
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_error_histogram(y_true, y_pred, output_path, model_name):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    abs_error = np.abs(y_pred - y_true)

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    ax.hist(abs_error, bins=24, color='#264653', alpha=0.9)
    ax.set_xlabel('Absolute Error')
    ax.set_ylabel('Count')
    ax.set_title(f'{model_name.upper()} Absolute Error Histogram')
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def evaluate_model_on_split(
    pt_path,
    model_path,
    label_stats_path,
    train_ratio=0.8,
    seed=42,
    weights_only=False,
    output_dir='test_split_report',
):
    set_seed(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = load_checkpoint(model_path)
    model_name = checkpoint.get('model_name', 'model')
    records = load_records(pt_path, model_name=model_name, checkpoint=checkpoint, weights_only=weights_only)
    train_idx, test_idx, split_source = resolve_split_indices(records, checkpoint, train_ratio, seed)
    if not test_idx:
        raise ValueError('Held-out split bos. train_ratio degerini dusurun.')

    graphs = [records[idx]['graph'] for idx in test_idx]
    sample_graph = graphs[0]
    model = build_model_from_checkpoint(checkpoint, sample_graph)

    loader = DataLoader(graphs, batch_size=64, shuffle=False)
    pred_norm, true_norm = predict_loader(model, loader)

    label_mean, label_std = load_label_stats(label_stats_path)
    pred_real = denormalize(pred_norm, label_mean, label_std)
    true_real = []
    for idx, fallback_real in zip(test_idx, denormalize(true_norm, label_mean, label_std)):
        stored_real = records[idx]['label_real']
        true_real.append(stored_real if stored_real is not None else float(fallback_real))
    true_real = np.asarray(true_real, dtype=float)

    mse_norm, rmse_norm, mae_norm, pearson_norm = compute_metrics(pred_norm, true_norm)
    mse_real, rmse_real, mae_real, pearson_real = compute_metrics(pred_real, true_real)

    prediction_rows = []
    for idx, y_true_norm, y_pred_norm, y_true_real, y_pred_real in zip(test_idx, true_norm, pred_norm, true_real, pred_real):
        prediction_rows.append(
            {
                'pdb': records[idx]['pdb'],
                'y_true_norm': float(y_true_norm),
                'y_pred_norm': float(y_pred_norm),
                'y_true_real': float(y_true_real),
                'y_pred_real': float(y_pred_real),
                'abs_error_real': float(abs(y_true_real - y_pred_real)),
            }
        )

    csv_path = output_dir / 'test_predictions.csv'
    plot_path = output_dir / 'test_scatter.png'
    residual_path = output_dir / 'test_residuals.png'
    error_hist_path = output_dir / 'test_error_hist.png'
    json_path = output_dir / 'metrics.json'

    save_predictions_csv(prediction_rows, csv_path)
    save_scatter_plot(true_real, pred_real, pearson_real, rmse_real, plot_path, model_name)
    save_residual_plot(true_real, pred_real, residual_path, model_name)
    save_error_histogram(true_real, pred_real, error_hist_path, model_name)

    metrics = {
        'model_name': model_name,
        'model_path': str(Path(model_path).resolve()),
        'dataset_path': str(Path(pt_path).resolve()),
        'seed': seed,
        'train_ratio': train_ratio,
        'train_size': len(train_idx),
        'test_size': len(test_idx),
        'split_source': split_source,
        'normalized': {
            'mse': float(mse_norm),
            'rmse': float(rmse_norm),
            'mae': float(mae_norm),
            'pearson_r': float(pearson_norm),
        },
        'real_scale': {
            'mse': float(mse_real),
            'rmse': float(rmse_real),
            'mae': float(mae_real),
            'pearson_r': float(pearson_real),
        },
        'checkpoint_metadata': checkpoint.get('metadata', {}),
        'outputs': {
            'metrics_json': str(json_path.resolve()),
            'predictions_csv': str(csv_path.resolve()),
            'scatter_plot': str(plot_path.resolve()),
            'residual_plot': str(residual_path.resolve()),
            'error_histogram': str(error_hist_path.resolve()),
        },
        'note': 'If checkpoint metadata includes split indices they are used directly; otherwise the split is reconstructed from seed/train_ratio.',
    }
    json_path.write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Evaluate a saved model on a reproducible held-out split.')
    parser.add_argument(
        '--pt-path',
        type=str,
        default='datasets/processed/dataset_pdbbind_refined/processed_data/final/pdbbind_refined_dataset.pt',
    )
    parser.add_argument(
        '--model-path',
        type=str,
        default='artifacts/models/saved_models/gat_benchmark_best.pt',
    )
    parser.add_argument(
        '--label-stats-path',
        type=str,
        default='datasets/processed/dataset_pdbbind_refined/processed_data/label_stats.json',
    )
    parser.add_argument('--train-ratio', type=float, default=0.8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--weights-only', action='store_true')
    parser.add_argument('--output-dir', type=str, default='test_split_report')
    args = parser.parse_args()

    metrics = evaluate_model_on_split(
        pt_path=args.pt_path,
        model_path=args.model_path,
        label_stats_path=args.label_stats_path,
        train_ratio=args.train_ratio,
        seed=args.seed,
        weights_only=args.weights_only,
        output_dir=args.output_dir,
    )

    print(f"Model        : {metrics['model_name']}")
    print(f"Test size    : {metrics['test_size']}")
    print(f"Pearson r    : {metrics['real_scale']['pearson_r']:.4f}")
    print(f"RMSE         : {metrics['real_scale']['rmse']:.4f}")
    print(f"MAE          : {metrics['real_scale']['mae']:.4f}")
    print(f"CSV          : {metrics['outputs']['predictions_csv']}")
    print(f"Scatter plot : {metrics['outputs']['scatter_plot']}")
    print(f"Residual plot: {metrics['outputs']['residual_plot']}")
    print(f"Error hist   : {metrics['outputs']['error_histogram']}")
    print(f"Metrics JSON : {metrics['outputs']['metrics_json']}")


if __name__ == '__main__':
    main()
