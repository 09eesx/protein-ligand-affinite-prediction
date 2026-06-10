import argparse
import csv
import json
from pathlib import Path

from python.training.model_trains.evaluate_test_split import evaluate_model_on_split


def iter_model_paths(models_dir, model_paths=None):
    if model_paths:
        return [Path(path) for path in model_paths]
    return sorted(Path(models_dir).glob('*.pt'))


def main():
    parser = argparse.ArgumentParser(description='Evaluate multiple saved checkpoints on the held-out split and rank them.')
    parser.add_argument(
        '--pt-path',
        type=str,
        default='datasets/processed/dataset_pdbbind_refined/processed_data/final/pdbbind_refined_dataset.pt',
    )
    parser.add_argument(
        '--models-dir',
        type=str,
        default='artifacts/models/saved_models',
    )
    parser.add_argument('--model-paths', nargs='*', default=None)
    parser.add_argument(
        '--label-stats-path',
        type=str,
        default='datasets/processed/dataset_pdbbind_refined/processed_data/label_stats.json',
    )
    parser.add_argument('--train-ratio', type=float, default=0.8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--weights-only', action='store_true')
    parser.add_argument('--output-dir', type=str, default='benchmark_report')
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    failures = []
    for model_path in iter_model_paths(args.models_dir, args.model_paths):
        model_output_dir = output_dir / model_path.stem
        try:
            metrics = evaluate_model_on_split(
                pt_path=args.pt_path,
                model_path=str(model_path),
                label_stats_path=args.label_stats_path,
                train_ratio=args.train_ratio,
                seed=args.seed,
                weights_only=args.weights_only,
                output_dir=str(model_output_dir),
            )
            rows.append(
                {
                    'model_file': model_path.name,
                    'model_name': metrics['model_name'],
                    'split_source': metrics['split_source'],
                    'test_size': metrics['test_size'],
                    'pearson_r': metrics['real_scale']['pearson_r'],
                    'rmse': metrics['real_scale']['rmse'],
                    'mae': metrics['real_scale']['mae'],
                    'metrics_json': metrics['outputs']['metrics_json'],
                    'scatter_plot': metrics['outputs']['scatter_plot'],
                    'residual_plot': metrics['outputs']['residual_plot'],
                    'error_histogram': metrics['outputs']['error_histogram'],
                }
            )
        except Exception as exc:
            failures.append({'model_file': model_path.name, 'error': str(exc)})
            print(f"SKIP {model_path.name}: {exc}")

    rows.sort(key=lambda row: (-row['pearson_r'], row['rmse']))

    csv_path = output_dir / 'benchmark_summary.csv'
    json_path = output_dir / 'benchmark_summary.json'
    failures_path = output_dir / 'benchmark_failures.json'

    if rows:
        with open(csv_path, 'w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    json_path.write_text(json.dumps(rows, indent=2), encoding='utf-8')
    failures_path.write_text(json.dumps(failures, indent=2), encoding='utf-8')

    for rank, row in enumerate(rows, start=1):
        print(
            f"{rank}. {row['model_name'].upper()} | Pearson r={row['pearson_r']:.4f} | "
            f"RMSE={row['rmse']:.4f} | split={row['split_source']}"
        )

    print(f'CSV  : {csv_path}')
    print(f'JSON : {json_path}')
    print(f'FAIL : {failures_path}')


if __name__ == '__main__':
    main()
