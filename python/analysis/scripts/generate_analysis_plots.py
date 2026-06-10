import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


plt.style.use('seaborn-v0_8-whitegrid')


def parse_args():
    parser = argparse.ArgumentParser(
        description='PDBbind refined processed outputs from requested analysis plots.'
    )
    parser.add_argument(
        '--processed-dir',
        type=Path,
        required=True,
        help='Directory that contains labels_raw.json plus ecfp/gnn/gat subfolders.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=None,
        help='Directory to write PNG plots. Defaults to <processed-dir>/analysis.',
    )
    return parser.parse_args()


def safe_pearson(x_values, y_values):
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    finite_mask = np.isfinite(x) & np.isfinite(y)

    if finite_mask.sum() < 2:
        return np.nan

    x = x[finite_mask]
    y = y[finite_mask]

    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return np.nan

    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denominator = np.sqrt(np.sum(x_centered ** 2) * np.sum(y_centered ** 2))

    if denominator == 0:
        return np.nan

    return float(np.sum(x_centered * y_centered) / denominator)


def tensor_to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def load_artifacts(processed_dir):
    labels_path = processed_dir / 'labels_raw.json'
    ecfp_path = processed_dir / 'ecfp' / 'ecfp_features.pt'
    gnn_path = processed_dir / 'gnn' / 'gnn_ligand_graphs.pt'
    gat_path = processed_dir / 'gat' / 'gat_interaction_graphs.pt'

    missing_paths = [
        path for path in [labels_path, ecfp_path, gnn_path, gat_path] if not path.exists()
    ]
    if missing_paths:
        missing_str = '\n'.join(str(path) for path in missing_paths)
        raise FileNotFoundError(f'Required processed files are missing:\n{missing_str}')

    with labels_path.open() as handle:
        labels_raw = json.load(handle)

    ecfp_dict = torch.load(ecfp_path, weights_only=False)
    gnn_dict = torch.load(gnn_path, weights_only=False)
    gat_dict = torch.load(gat_path, weights_only=False)
    return labels_raw, ecfp_dict, gnn_dict, gat_dict


def load_final_dataset(processed_dir):
    final_dataset_path = processed_dir / 'final' / 'pdbbind_refined_dataset.pt'
    if not final_dataset_path.exists():
        return None

    return torch.load(final_dataset_path, weights_only=False)


def build_feature_rows(labels_raw, ecfp_dict, gnn_dict, gat_dict):
    common_ids = sorted(
        set(labels_raw.keys())
        & set(ecfp_dict.keys())
        & set(gnn_dict.keys())
        & set(gat_dict.keys())
    )

    rows = []
    for pdb_code in common_ids:
        ecfp_tensor = ecfp_dict[pdb_code]
        gnn_graph = gnn_dict[pdb_code]
        gat_graph = gat_dict[pdb_code]

        active_bits = int(ecfp_tensor.sum().item())
        total_bits = int(ecfp_tensor.numel())
        ligand_atom_count = int(gnn_graph.x.shape[0])
        ligand_bond_count = int(gnn_graph.edge_index.shape[1] // 2)
        protein_residue_count = int(gat_graph['protein'].x.shape[0])
        cross_edge_count = int(
            gat_graph['ligand', 'interact', 'protein'].edge_index.shape[1]
        )

        rows.append(
            {
                'pdb': pdb_code,
                'label': float(labels_raw[pdb_code]),
                'ecfp_active_bits': active_bits,
                'ecfp_bit_density': active_bits / total_bits if total_bits else np.nan,
                'ligand_atom_count': ligand_atom_count,
                'ligand_bond_count': ligand_bond_count,
                'protein_residue_count': protein_residue_count,
                'cross_edge_count': cross_edge_count,
            }
        )

    return rows


def add_bar_labels(axis, bars):
    for bar in bars:
        height = bar.get_height()
        axis.annotate(
            f'{int(height)}',
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 5),
            textcoords='offset points',
            ha='center',
            va='bottom',
            fontsize=10,
        )


def summarize_gnn_graph(gnn_graph):
    node_features = tensor_to_numpy(gnn_graph.x).astype(float)
    edge_attr = tensor_to_numpy(gnn_graph.edge_attr).astype(float)
    directed_edges = int(gnn_graph.edge_index.shape[1])
    node_count = int(node_features.shape[0])
    bond_count = directed_edges / 2.0
    edge_density = (
        directed_edges / (node_count * (node_count - 1))
        if node_count > 1
        else np.nan
    )

    feature_names = [
        'gnn_node_count',
        'gnn_bond_count',
        'gnn_edge_density',
    ]
    feature_values = [node_count, bond_count, edge_density]

    for index, value in enumerate(node_features.mean(axis=0)):
        feature_names.append(f'gnn_node_mean_{index:02d}')
        feature_values.append(float(value))

    for index, value in enumerate(edge_attr.mean(axis=0)):
        feature_names.append(f'gnn_edge_mean_{index:02d}')
        feature_values.append(float(value))

    return feature_names, np.asarray(feature_values, dtype=float)


def summarize_gat_graph(gat_graph):
    ligand_x = tensor_to_numpy(gat_graph['ligand'].x).astype(float)
    protein_x = tensor_to_numpy(gat_graph['protein'].x).astype(float)
    interact_attr = tensor_to_numpy(
        gat_graph['ligand', 'interact', 'protein'].edge_attr
    ).astype(float)

    ligand_count = int(ligand_x.shape[0])
    protein_count = int(protein_x.shape[0])
    ligand_bond_edges = int(gat_graph['ligand', 'bond', 'ligand'].edge_index.shape[1])
    protein_contact_edges = int(
        gat_graph['protein', 'contact', 'protein'].edge_index.shape[1]
    )
    cross_edge_count = int(
        gat_graph['ligand', 'interact', 'protein'].edge_index.shape[1]
    )

    ligand_edge_density = (
        ligand_bond_edges / (ligand_count * (ligand_count - 1))
        if ligand_count > 1
        else np.nan
    )
    protein_edge_density = (
        protein_contact_edges / (protein_count * (protein_count - 1))
        if protein_count > 1
        else np.nan
    )
    cross_edge_ratio = (
        cross_edge_count / (ligand_count * protein_count)
        if ligand_count > 0 and protein_count > 0
        else np.nan
    )

    feature_names = [
        'gat_ligand_node_count',
        'gat_protein_node_count',
        'gat_ligand_bond_edges',
        'gat_protein_contact_edges',
        'gat_cross_edge_count',
        'gat_ligand_edge_density',
        'gat_protein_edge_density',
        'gat_cross_edge_ratio',
    ]
    feature_values = [
        ligand_count,
        protein_count,
        ligand_bond_edges,
        protein_contact_edges,
        cross_edge_count,
        ligand_edge_density,
        protein_edge_density,
        cross_edge_ratio,
    ]

    for index, value in enumerate(ligand_x.mean(axis=0)):
        feature_names.append(f'gat_ligand_node_mean_{index:02d}')
        feature_values.append(float(value))

    for index, value in enumerate(protein_x.mean(axis=0)):
        feature_names.append(f'gat_protein_node_mean_{index:02d}')
        feature_values.append(float(value))

    for index, value in enumerate(interact_attr.mean(axis=0)):
        feature_names.append(f'gat_interact_edge_mean_{index:02d}')
        feature_values.append(float(value))

    return feature_names, np.asarray(feature_values, dtype=float)


def build_general_feature_blocks(final_dataset):
    labels = np.asarray([float(sample['label']) for sample in final_dataset], dtype=float)
    ecfp_matrix = np.stack(
        [tensor_to_numpy(sample['ecfp']).astype(float).reshape(-1) for sample in final_dataset],
        axis=0,
    )
    ecfp_names = [f'ecfp_bit_{index:04d}' for index in range(ecfp_matrix.shape[1])]

    gnn_names, _ = summarize_gnn_graph(final_dataset[0]['gnn_graph'])
    gnn_rows = [summarize_gnn_graph(sample['gnn_graph'])[1] for sample in final_dataset]
    gnn_matrix = np.vstack(gnn_rows)

    gat_names, _ = summarize_gat_graph(final_dataset[0]['gat_graph'])
    gat_rows = [summarize_gat_graph(sample['gat_graph'])[1] for sample in final_dataset]
    gat_matrix = np.vstack(gat_rows)

    return labels, [
        ('ECFP', ecfp_names, ecfp_matrix),
        ('GNN', gnn_names, gnn_matrix),
        ('GAT', gat_names, gat_matrix),
    ]


def prettify_feature_name(feature_name):
    pretty_names = {
        'gnn_node_count': 'GNN atom sayisi',
        'gnn_bond_count': 'GNN bag sayisi',
        'gnn_edge_density': 'GNN edge yogunlugu',
        'gat_ligand_node_count': 'GAT ligand atom sayisi',
        'gat_protein_node_count': 'GAT protein residue sayisi',
        'gat_ligand_bond_edges': 'GAT ligand bond edge',
        'gat_protein_contact_edges': 'GAT protein contact edge',
        'gat_cross_edge_count': 'GAT cross edge sayisi',
        'gat_ligand_edge_density': 'GAT ligand edge yogunlugu',
        'gat_protein_edge_density': 'GAT protein edge yogunlugu',
        'gat_cross_edge_ratio': 'GAT cross edge orani',
    }
    if feature_name in pretty_names:
        return pretty_names[feature_name]

    if feature_name.startswith('ecfp_bit_'):
        return f'ECFP bit {int(feature_name.split("_")[-1])}'

    if feature_name.startswith('gnn_node_mean_'):
        return f'GNN node kanal ort. {int(feature_name.split("_")[-1]) + 1}'

    if feature_name.startswith('gnn_edge_mean_'):
        return f'GNN edge kanal ort. {int(feature_name.split("_")[-1]) + 1}'

    if feature_name.startswith('gat_ligand_node_mean_'):
        return f'GAT ligand kanal ort. {int(feature_name.split("_")[-1]) + 1}'

    if feature_name.startswith('gat_protein_node_mean_'):
        return f'GAT protein kanal ort. {int(feature_name.split("_")[-1]) + 1}'

    if feature_name.startswith('gat_interact_edge_mean_'):
        return f'GAT interaction edge kanal ort. {int(feature_name.split("_")[-1]) + 1}'

    return feature_name


def compute_general_correlations(labels, feature_blocks):
    correlations = []
    feature_value_map = {}

    for group_name, feature_names, matrix in feature_blocks:
        for column_index, feature_name in enumerate(feature_names):
            values = matrix[:, column_index]
            corr_value = safe_pearson(values, labels)
            correlations.append(
                {
                    'group': group_name,
                    'feature_key': feature_name,
                    'feature_name': prettify_feature_name(feature_name),
                    'pearson_r': corr_value,
                    'abs_r': abs(corr_value) if np.isfinite(corr_value) else np.nan,
                }
            )
            feature_value_map[feature_name] = values

    correlations.sort(
        key=lambda row: row['abs_r'] if np.isfinite(row['abs_r']) else -np.inf,
        reverse=True,
    )
    return correlations, feature_value_map


def save_general_correlation_csv(output_dir, correlations):
    csv_path = output_dir / 'genel_korelasyon_analizi.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=['group', 'feature_key', 'feature_name', 'pearson_r', 'abs_r'],
        )
        writer.writeheader()
        writer.writerows(correlations)

    return csv_path


def plot_general_correlation_overview(output_dir, correlations, labels, feature_value_map):
    top_features = correlations[:15]
    bar_labels = [row['feature_name'] for row in reversed(top_features)]
    bar_values = [row['pearson_r'] for row in reversed(top_features)]
    bar_colors = []
    group_colors = {'ECFP': '#457b9d', 'GNN': '#2a9d8f', 'GAT': '#e76f51'}
    for row in reversed(top_features):
        bar_colors.append(group_colors.get(row['group'], '#6c757d'))

    best_feature = top_features[0]
    best_values = feature_value_map[best_feature['feature_key']]

    figure, axes = plt.subplots(1, 2, figsize=(18, 7))

    bars = axes[0].barh(bar_labels, bar_values, color=bar_colors)
    axes[0].axvline(0.0, color='black', linewidth=1)
    axes[0].set_xlabel('Pearson korelasyon katsayisi (r)')
    axes[0].set_title('En guclu 15 ozellik')
    for bar, value in zip(bars, bar_values):
        offset = 0.01 if value >= 0 else -0.01
        ha = 'left' if value >= 0 else 'right'
        axes[0].text(
            value + offset,
            bar.get_y() + bar.get_height() / 2,
            f'{value:+.3f}',
            va='center',
            ha=ha,
            fontsize=10,
        )

    axes[1].scatter(best_values, labels, s=16, alpha=0.28, color='#4f86c6')
    if len(best_values) >= 2 and np.nanmin(best_values) != np.nanmax(best_values):
        coeffs = np.polyfit(best_values, labels, deg=1)
        xs = np.linspace(np.nanmin(best_values), np.nanmax(best_values), 100)
        axes[1].plot(xs, np.polyval(coeffs, xs), color='red', linewidth=2.4)
    axes[1].set_title(
        f'En yuksek korelasyon: {best_feature["feature_name"]} '
        f'(r={best_feature["pearson_r"]:+.3f})'
    )
    axes[1].set_xlabel(best_feature['feature_name'])
    axes[1].set_ylabel('Affinity (-logKd/Ki)')

    figure.suptitle('Genel ozellikler ile affinity korelasyonu', fontsize=18, fontweight='bold')
    figure.tight_layout()
    figure.savefig(output_dir / 'genel_korelasyon_analizi.png', dpi=300, bbox_inches='tight')
    plt.close(figure)


def plot_group_top_correlations(output_dir, correlations, group_name, top_n, filename):
    group_rows = [row for row in correlations if row['group'] == group_name][:top_n]
    if not group_rows:
        return

    labels = [row['feature_name'] for row in reversed(group_rows)]
    values = [row['pearson_r'] for row in reversed(group_rows)]
    colors = ['#2a9d8f' if value >= 0 else '#e76f51' for value in values]

    figure, axis = plt.subplots(figsize=(10, max(5, top_n * 0.4)))
    bars = axis.barh(labels, values, color=colors)
    axis.axvline(0.0, color='black', linewidth=1)
    axis.set_xlabel('Pearson korelasyon katsayisi (r)')
    axis.set_title(f'{group_name} icin en guclu {top_n} ozellik')

    for bar, value in zip(bars, values):
        offset = 0.01 if value >= 0 else -0.01
        ha = 'left' if value >= 0 else 'right'
        axis.text(
            value + offset,
            bar.get_y() + bar.get_height() / 2,
            f'{value:+.3f}',
            va='center',
            ha=ha,
            fontsize=9,
        )

    figure.tight_layout()
    figure.savefig(output_dir / filename, dpi=300, bbox_inches='tight')
    plt.close(figure)


def plot_dataset_integrity(output_dir, labels_raw, ecfp_dict, gnn_dict, gat_dict, rows):
    total_labels = len(labels_raw)
    branch_counts = {
        'Label': total_labels,
        'ECFP': len(ecfp_dict),
        'GNN': len(gnn_dict),
        'GAT': len(gat_dict),
    }
    missing_counts = {
        branch: total_labels - count for branch, count in branch_counts.items()
    }
    missing_counts['Final'] = total_labels - len(rows)

    figure, axes = plt.subplots(1, 2, figsize=(14, 6))

    count_labels = list(branch_counts.keys())
    count_values = [branch_counts[label] for label in count_labels]
    bars = axes[0].bar(count_labels, count_values, color=['#355070', '#6d597a', '#b56576', '#e56b6f'])
    add_bar_labels(axes[0], bars)
    axes[0].set_title('Egitim dallarina gore kompleks sayisi')
    axes[0].set_ylabel('Kompleks sayisi')
    axes[0].set_ylim(0, max(count_values) * 1.15 if count_values else 1)

    missing_labels = list(missing_counts.keys())
    missing_values = [missing_counts[label] for label in missing_labels]
    missing_bars = axes[1].bar(
        missing_labels,
        missing_values,
        color=['#a8dadc', '#f4a261', '#e76f51', '#d62828', '#6a994e'],
    )
    add_bar_labels(axes[1], missing_bars)
    axes[1].set_title('On isleme sirasinda eksik veri miktari')
    axes[1].set_ylabel('Eksik kompleks sayisi')
    axes[1].set_ylim(0, max(missing_values) * 1.15 + 1 if missing_values else 1)

    figure.suptitle(
        f'PDBbind refined veri tamligi | Tum branchlerde tam kompleks: {len(rows)}',
        fontsize=15,
    )
    figure.tight_layout()
    figure.savefig(output_dir / 'veri_tamligi.png', dpi=300, bbox_inches='tight')
    plt.close(figure)


def plot_ecfp_analysis(output_dir, rows):
    active_bits = np.array([row['ecfp_active_bits'] for row in rows], dtype=float)
    densities = np.array([row['ecfp_bit_density'] for row in rows], dtype=float)
    labels = np.array([row['label'] for row in rows], dtype=float)
    corr_value = safe_pearson(active_bits, labels)

    figure, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    axes[0].hist(active_bits, bins=30, color='#457b9d', edgecolor='black', alpha=0.85)
    axes[0].set_title('Aktif bit sayisinin dagilimi')
    axes[0].set_xlabel('Aktif bit sayisi')
    axes[0].set_ylabel('Kompleks sayisi')

    axes[1].hist(densities, bins=30, color='#2a9d8f', edgecolor='black', alpha=0.85)
    axes[1].set_title('ECFP bit yogunlugu')
    axes[1].set_xlabel('Aktif bit / Toplam bit')
    axes[1].set_ylabel('Kompleks sayisi')

    axes[2].scatter(active_bits, labels, s=18, alpha=0.65, color='#e76f51')
    if len(active_bits) >= 2:
        coeffs = np.polyfit(active_bits, labels, deg=1)
        xs = np.linspace(active_bits.min(), active_bits.max(), 100)
        axes[2].plot(xs, np.polyval(coeffs, xs), color='#1d3557', linewidth=2)
    axes[2].set_title('Aktif bit sayisi ve baglanma afinitesi')
    axes[2].set_xlabel('Aktif bit sayisi')
    axes[2].set_ylabel('Binding affinity')
    axes[2].text(
        0.04,
        0.95,
        f'Pearson r = {corr_value:+.3f}',
        transform=axes[2].transAxes,
        ha='left',
        va='top',
        fontsize=11,
        bbox={'facecolor': 'white', 'edgecolor': '#cccccc', 'boxstyle': 'round,pad=0.3'},
    )

    figure.suptitle('ECFP / Morgan fingerprint analizi', fontsize=15)
    figure.tight_layout()
    figure.savefig(output_dir / 'ecfp_analiz.png', dpi=300, bbox_inches='tight')
    plt.close(figure)


def plot_gat_analysis(output_dir, rows):
    cross_edges = np.array([row['cross_edge_count'] for row in rows], dtype=float)
    pocket_residues = np.array([row['protein_residue_count'] for row in rows], dtype=float)
    labels = np.array([row['label'] for row in rows], dtype=float)
    corr_value = safe_pearson(cross_edges, labels)

    figure, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    axes[0].hist(cross_edges, bins=30, color='#264653', edgecolor='black', alpha=0.85)
    axes[0].set_title('5 A altindaki cross edge dagilimi')
    axes[0].set_xlabel('Cross edge sayisi')
    axes[0].set_ylabel('Kompleks sayisi')

    axes[1].hist(pocket_residues, bins=30, color='#8ab17d', edgecolor='black', alpha=0.85)
    axes[1].set_title('Pocket residue sayisi')
    axes[1].set_xlabel('Residue sayisi')
    axes[1].set_ylabel('Kompleks sayisi')

    axes[2].scatter(cross_edges, labels, s=18, alpha=0.65, color='#f4a261')
    if len(cross_edges) >= 2:
        coeffs = np.polyfit(cross_edges, labels, deg=1)
        xs = np.linspace(cross_edges.min(), cross_edges.max(), 100)
        axes[2].plot(xs, np.polyval(coeffs, xs), color='#2a9d8f', linewidth=2)
    axes[2].set_title('Cross edge sayisi ve baglanma afinitesi')
    axes[2].set_xlabel('Cross edge sayisi')
    axes[2].set_ylabel('Binding affinity')
    axes[2].text(
        0.04,
        0.95,
        f'Pearson r = {corr_value:+.3f}',
        transform=axes[2].transAxes,
        ha='left',
        va='top',
        fontsize=11,
        bbox={'facecolor': 'white', 'edgecolor': '#cccccc', 'boxstyle': 'round,pad=0.3'},
    )

    figure.suptitle('GAT heterojen graph analizi', fontsize=15)
    figure.tight_layout()
    figure.savefig(output_dir / 'gat_analiz.png', dpi=300, bbox_inches='tight')
    plt.close(figure)


def plot_correlation_summary(output_dir, rows):
    feature_names = {
        'ecfp_active_bits': 'ECFP aktif bitleri',
        'ligand_atom_count': 'Ligand atom sayisi',
        'ligand_bond_count': 'Ligand bag sayisi',
        'protein_residue_count': 'Protein residue sayisi',
        'cross_edge_count': 'Cross edge sayisi',
    }

    labels = np.array([row['label'] for row in rows], dtype=float)
    correlations = []
    for key, display_name in feature_names.items():
        values = np.array([row[key] for row in rows], dtype=float)
        correlations.append((display_name, safe_pearson(values, labels)))

    correlations.sort(key=lambda item: abs(np.nan_to_num(item[1], nan=-np.inf)), reverse=True)
    names = [item[0] for item in correlations]
    values = [item[1] for item in correlations]
    colors = ['#2a9d8f' if value >= 0 else '#e76f51' for value in values]

    figure, axis = plt.subplots(figsize=(10, 6))
    bars = axis.barh(names, values, color=colors)
    axis.axvline(0.0, color='black', linewidth=1)
    axis.set_xlim(-1.0, 1.0)
    axis.set_xlabel('Pearson korelasyon katsayisi')
    axis.set_title('Ozniteliklerin binding affinity ile korelasyonu')

    for bar, value in zip(bars, values):
        offset = 0.02 if value >= 0 else -0.02
        ha = 'left' if value >= 0 else 'right'
        axis.text(value + offset, bar.get_y() + bar.get_height() / 2, f'{value:+.3f}', va='center', ha=ha)

    figure.tight_layout()
    figure.savefig(output_dir / 'korelasyon.png', dpi=300, bbox_inches='tight')
    plt.close(figure)


def print_summary(rows, labels_raw, ecfp_dict, gnn_dict, gat_dict, output_dir):
    labels = np.array([row['label'] for row in rows], dtype=float)
    ecfp_active_bits = np.array([row['ecfp_active_bits'] for row in rows], dtype=float)
    cross_edges = np.array([row['cross_edge_count'] for row in rows], dtype=float)

    print('Analiz tamamlandi.')
    print(f'Toplam label          : {len(labels_raw)}')
    print(f'ECFP basarili         : {len(ecfp_dict)}')
    print(f'GNN basarili          : {len(gnn_dict)}')
    print(f'GAT basarili          : {len(gat_dict)}')
    print(f'Ortak kullanilan veri : {len(rows)}')
    print(f'ECFP aktif bit r      : {safe_pearson(ecfp_active_bits, labels):+.3f}')
    print(f'Cross edge r          : {safe_pearson(cross_edges, labels):+.3f}')
    print(f'Gorseller             : {output_dir}')


def print_general_summary(correlations, csv_path):
    print('Genel korelasyon analizi tamamlandi.')
    for row in correlations[:10]:
        print(
            f'  {row["group"]:<4} | {row["feature_name"]:<32} '
            f'| r = {row["pearson_r"]:+.3f}'
        )
    print(f'Tam korelasyon tablosu: {csv_path}')


def main():
    args = parse_args()
    processed_dir = args.processed_dir.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else processed_dir / 'analysis'
    output_dir.mkdir(parents=True, exist_ok=True)

    labels_raw, ecfp_dict, gnn_dict, gat_dict = load_artifacts(processed_dir)
    final_dataset = load_final_dataset(processed_dir)
    rows = build_feature_rows(labels_raw, ecfp_dict, gnn_dict, gat_dict)
    if not rows:
        raise RuntimeError('No common complexes found across label, ECFP, GNN, and GAT outputs.')

    plot_dataset_integrity(output_dir, labels_raw, ecfp_dict, gnn_dict, gat_dict, rows)
    plot_ecfp_analysis(output_dir, rows)
    plot_gat_analysis(output_dir, rows)
    plot_correlation_summary(output_dir, rows)
    print_summary(rows, labels_raw, ecfp_dict, gnn_dict, gat_dict, output_dir)

    if final_dataset is not None:
        labels, feature_blocks = build_general_feature_blocks(final_dataset)
        correlations, feature_value_map = compute_general_correlations(labels, feature_blocks)
        csv_path = save_general_correlation_csv(output_dir, correlations)
        plot_general_correlation_overview(output_dir, correlations, labels, feature_value_map)
        plot_group_top_correlations(
            output_dir,
            correlations,
            group_name='ECFP',
            top_n=20,
            filename='ecfp_genel_korelasyon_top20.png',
        )
        plot_group_top_correlations(
            output_dir,
            correlations,
            group_name='GNN',
            top_n=15,
            filename='gnn_genel_korelasyon_top15.png',
        )
        plot_group_top_correlations(
            output_dir,
            correlations,
            group_name='GAT',
            top_n=15,
            filename='gat_genel_korelasyon_top15.png',
        )
        print_general_summary(correlations, csv_path)


if __name__ == '__main__':
    main()