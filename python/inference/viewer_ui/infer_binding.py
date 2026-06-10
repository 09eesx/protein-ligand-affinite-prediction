import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from python.training.model_trains.benchmark_models import (
    _attach_pocket_feat,
    _is_hetero_graph,
    build_model,
    preferred_graph_key,
)


LABEL_MEAN = 6.392466139954853
LABEL_STD = 1.9525459142355954
DEFAULT_DATASET_PATH = Path(
    'datasets/processed/dataset_pdbbind_refined/processed_data/final/pdbbind_refined_dataset.pt'
)
DEFAULT_MODEL_PATH = Path(
    'artifacts/models/saved_models/sage_benchmark_best.pt'
)

ATOM_TYPE_LABELS = ['C', 'N', 'O', 'F', 'P', 'S', 'Cl', 'Br', 'I', 'Other']
BOND_TYPE_LABELS = ['single', 'double', 'aromatic', 'ring']


def _iter_graphs(obj, graph_key='gnn_graph'):
    if isinstance(obj, Data):
        yield obj
        return

    if isinstance(obj, dict):
        graph = obj.get(graph_key)
        if graph is None and graph_key != 'gnn_graph':
            graph = obj.get('gnn_graph')
        if graph is not None:
            yield graph
            return

        for value in obj.values():
            yield from _iter_graphs(value, graph_key=graph_key)
        return

    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_graphs(item, graph_key=graph_key)


def load_graphs(pt_path, weights_only=False, graph_key='gnn_graph'):
    path = Path(pt_path)
    pt_files = sorted(path.glob('*.pt')) if path.is_dir() else [path]

    graphs = []
    for pt_file in pt_files:
        raw = torch.load(pt_file, map_location='cpu', weights_only=weights_only)
        for graph in _iter_graphs(raw, graph_key=graph_key):
            if not _is_hetero_graph(graph):
                graph = _attach_pocket_feat(graph)
            graphs.append(graph)

    if not graphs:
        raise ValueError(f'No valid PyG Data objects found under: {path}')

    return graphs


def load_records(pt_path, weights_only=False, graph_key='gnn_graph'):
    path = Path(pt_path)
    pt_files = sorted(path.glob('*.pt')) if path.is_dir() else [path]

    records = []
    for pt_file in pt_files:
        raw = torch.load(pt_file, map_location='cpu', weights_only=weights_only)
        if isinstance(raw, list):
            records.extend(raw)
        elif isinstance(raw, dict):
            if graph_key in raw or 'gnn_graph' in raw:
                records.append(raw)
            else:
                records.extend(raw.values())
        else:
            records.append(raw)

    return records


def denormalize(values, label_mean=LABEL_MEAN, label_std=LABEL_STD):
    return values * label_std + label_mean


def prepare_graph(graph):
    if hasattr(graph, 'clone'):
        graph = graph.clone()

    if _is_hetero_graph(graph):
        for node_type in graph.node_types:
            graph[node_type].batch = torch.zeros(graph[node_type].x.size(0), dtype=torch.long)
        return graph

    graph = _attach_pocket_feat(graph)
    graph.batch = torch.zeros(graph.x.size(0), dtype=torch.long)
    return graph


def _mean_attention_weights(attn_weights):
    if attn_weights.dim() == 2:
        return attn_weights.mean(dim=1)
    return attn_weights


def _decode_atom_label(graph, node_index):
    if hasattr(graph, 'atom_symbols') and len(graph.atom_symbols) > node_index:
        return str(graph.atom_symbols[node_index])

    node_features = graph.x[node_index].detach().cpu().numpy()
    one_hot = node_features[: len(ATOM_TYPE_LABELS)]
    if one_hot.size == len(ATOM_TYPE_LABELS) and np.any(one_hot > 0.5):
        return ATOM_TYPE_LABELS[int(np.argmax(one_hot))]

    return 'X'


def _decode_bond_label(graph, src, dst):
    edge_index = graph.edge_index.detach().cpu().numpy()
    edge_attr = graph.edge_attr.detach().cpu().numpy() if graph.edge_attr is not None else None

    if edge_attr is None:
        return 'unknown'

    for edge_idx in range(edge_index.shape[1]):
        if int(edge_index[0, edge_idx]) == int(src) and int(edge_index[1, edge_idx]) == int(dst):
            attr = edge_attr[edge_idx]
            labels = []
            for label_index, label in enumerate(BOND_TYPE_LABELS):
                if label_index < len(attr) and attr[label_index] > 0.5:
                    labels.append(label)
            return '+'.join(labels) if labels else 'unknown'

    return 'unknown'


def _build_attention_matrix(node_count, edge_index, attn_weights):
    matrix = np.zeros((node_count, node_count), dtype=float)
    counts = np.zeros((node_count, node_count), dtype=float)

    edge_array = edge_index.detach().cpu().numpy()
    weight_array = attn_weights.detach().cpu().numpy()

    for idx in range(edge_array.shape[1]):
        src = int(edge_array[0, idx])
        dst = int(edge_array[1, idx])
        matrix[src, dst] += float(weight_array[idx])
        counts[src, dst] += 1.0

    mask = counts > 0
    matrix[mask] /= counts[mask]
    return matrix


def _build_atom_metadata(graph):
    node_count = int(graph.x.shape[0])
    degree_counts = np.zeros(node_count, dtype=int)
    edge_index = graph.edge_index.detach().cpu().numpy()
    for src in edge_index[0]:
        degree_counts[int(src)] += 1

    metadata = []
    for node_index in range(node_count):
        metadata.append(
            {
                'node_index': node_index,
                'atom_label': _decode_atom_label(graph, node_index),
                'degree': int(degree_counts[node_index]),
            }
        )
    return metadata


def _split_attention_edges(graph, edge_index, attn_weights, top_k):
    edge_array = edge_index.detach().cpu().numpy().T
    weight_array = attn_weights.detach().cpu().numpy()

    self_loops = []
    atom_edges = []
    for idx, (src, dst) in enumerate(edge_array):
        edge_info = {
            'source': int(src),
            'target': int(dst),
            'source_atom': _decode_atom_label(graph, int(src)),
            'target_atom': _decode_atom_label(graph, int(dst)),
            'bond_type': _decode_bond_label(graph, int(src), int(dst)),
            'attention': float(weight_array[idx]),
        }
        if int(src) == int(dst):
            self_loops.append(edge_info)
        else:
            atom_edges.append(edge_info)

    self_loops.sort(key=lambda row: row['attention'], reverse=True)
    atom_edges.sort(key=lambda row: row['attention'], reverse=True)

    ranked_self_loops = []
    for rank, row in enumerate(self_loops[:top_k], start=1):
        ranked_self_loops.append({'rank': rank, **row})

    ranked_atom_edges = []
    for rank, row in enumerate(atom_edges[:top_k], start=1):
        ranked_atom_edges.append({'rank': rank, **row})

    return ranked_self_loops, ranked_atom_edges


def _draw_top_attended_substructure(graph, layer_index, top_atom_edges, output_dir, sample_index):
    if not top_atom_edges:
        return None

    highlighted_nodes = sorted(
        {edge['source'] for edge in top_atom_edges} | {edge['target'] for edge in top_atom_edges}
    )
    node_count = len(highlighted_nodes)
    node_to_pos = {}
    radius = 1.0
    for order, node_index in enumerate(highlighted_nodes):
        angle = 2.0 * np.pi * order / max(node_count, 1)
        node_to_pos[node_index] = (radius * np.cos(angle), radius * np.sin(angle))

    figure, axis = plt.subplots(figsize=(8, 8))
    axis.set_title(f'Top Attended Substructure | Layer {layer_index}')

    max_attention = max(edge['attention'] for edge in top_atom_edges)
    min_attention = min(edge['attention'] for edge in top_atom_edges)
    denom = max(max_attention - min_attention, 1e-8)

    for edge in top_atom_edges:
        src_x, src_y = node_to_pos[edge['source']]
        dst_x, dst_y = node_to_pos[edge['target']]
        normalized = (edge['attention'] - min_attention) / denom
        color = plt.cm.magma(0.25 + 0.7 * normalized)
        linewidth = 1.5 + 4.0 * normalized
        axis.plot([src_x, dst_x], [src_y, dst_y], color=color, linewidth=linewidth, alpha=0.95)
        mid_x = (src_x + dst_x) / 2.0
        mid_y = (src_y + dst_y) / 2.0
        axis.text(mid_x, mid_y, edge['bond_type'], fontsize=8, ha='center', va='center', color='#444444')

    for node_index in highlighted_nodes:
        x_pos, y_pos = node_to_pos[node_index]
        atom_label = _decode_atom_label(graph, node_index)
        axis.scatter([x_pos], [y_pos], s=850, color='#f1faee', edgecolors='#1d3557', linewidths=1.5, zorder=3)
        axis.text(
            x_pos,
            y_pos,
            f'{atom_label}\n{node_index}',
            ha='center',
            va='center',
            fontsize=10,
            fontweight='bold',
            zorder=4,
        )

    legend_lines = [
        Line2D([0], [0], color=plt.cm.magma(0.35), lw=2, label='Dusuk attention'),
        Line2D([0], [0], color=plt.cm.magma(0.95), lw=4, label='Yuksek attention'),
    ]
    axis.legend(handles=legend_lines, loc='upper right')
    axis.set_axis_off()
    axis.set_aspect('equal')
    figure.tight_layout()

    substructure_path = output_dir / f'sample_{sample_index:04d}_gat_top_substructure_layer{layer_index}.png'
    figure.savefig(substructure_path, dpi=250, bbox_inches='tight')
    plt.close(figure)
    return str(substructure_path)


def _resolve_ligand_sdf(sample_pdb, structure_root):
    if not sample_pdb or structure_root is None:
        return None

    sdf_path = Path(structure_root) / sample_pdb / f'{sample_pdb}_ligand.sdf'
    if sdf_path.exists():
        return sdf_path
    return None


def _draw_rdkit_attention_molecule(
    sample_pdb,
    structure_root,
    layer_index,
    top_self_loops,
    top_atom_edges,
    output_dir,
    sample_index,
):
    sdf_path = _resolve_ligand_sdf(sample_pdb, structure_root)
    if sdf_path is None:
        return None

    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=True)
    mol = supplier[0] if supplier and len(supplier) > 0 else None
    if mol is None:
        return None

    try:
        AllChem.Compute2DCoords(mol)
    except Exception:
        pass

    atom_attention = {}
    for edge in top_self_loops:
        atom_attention[edge['source']] = max(atom_attention.get(edge['source'], 0.0), edge['attention'])
    for edge in top_atom_edges:
        atom_attention[edge['source']] = max(atom_attention.get(edge['source'], 0.0), edge['attention'])
        atom_attention[edge['target']] = max(atom_attention.get(edge['target'], 0.0), edge['attention'])

    bond_attention = {}
    for edge in top_atom_edges:
        bond = mol.GetBondBetweenAtoms(int(edge['source']), int(edge['target']))
        if bond is None:
            bond = mol.GetBondBetweenAtoms(int(edge['target']), int(edge['source']))
        if bond is not None:
            bond_attention[bond.GetIdx()] = max(bond_attention.get(bond.GetIdx(), 0.0), edge['attention'])

    if not atom_attention and not bond_attention:
        return None

    atom_values = list(atom_attention.values()) or [0.0]
    atom_min = min(atom_values)
    atom_max = max(atom_values)
    atom_denom = max(atom_max - atom_min, 1e-8)
    highlight_atoms = sorted(atom_attention.keys())
    atom_colors = {}
    atom_radii = {}
    for atom_idx, value in atom_attention.items():
        norm = (value - atom_min) / atom_denom
        atom_colors[int(atom_idx)] = (1.0, 0.85 - 0.45 * norm, 0.25 + 0.55 * norm)
        atom_radii[int(atom_idx)] = 0.35 + 0.18 * norm

    bond_values = list(bond_attention.values()) or [0.0]
    bond_min = min(bond_values)
    bond_max = max(bond_values)
    bond_denom = max(bond_max - bond_min, 1e-8)
    highlight_bonds = sorted(bond_attention.keys())
    bond_colors = {}
    for bond_idx, value in bond_attention.items():
        norm = (value - bond_min) / bond_denom
        bond_colors[int(bond_idx)] = (0.75 + 0.25 * norm, 0.15, 0.15 + 0.35 * (1.0 - norm))

    drawer = rdMolDraw2D.MolDraw2DCairo(1100, 800)
    options = drawer.drawOptions()
    options.addAtomIndices = True
    options.bondLineWidth = 2
    options.legendFontSize = 22
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=highlight_atoms,
        highlightAtomColors=atom_colors,
        highlightAtomRadii=atom_radii,
        highlightBonds=highlight_bonds,
        highlightBondColors=bond_colors,
        legend=f'{sample_pdb} | Layer {layer_index} attention',
    )
    drawer.FinishDrawing()

    rdkit_path = output_dir / f'sample_{sample_index:04d}_{sample_pdb}_rdkit_attention_layer{layer_index}.png'
    rdkit_path.write_bytes(drawer.GetDrawingText())
    return str(rdkit_path)


def save_attention_artifacts(
    graph,
    attention_layers,
    output_dir,
    sample_index,
    top_k,
    sample_pdb=None,
    structure_root=None,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    node_count = int(graph.x.shape[0])
    saved_files = []
    json_layers = []
    atom_metadata = _build_atom_metadata(graph)

    for layer_index, (edge_index, attn_weights) in enumerate(attention_layers, start=1):
        attn_weights = _mean_attention_weights(attn_weights)
        matrix = _build_attention_matrix(node_count, edge_index, attn_weights)

        heatmap_path = output_dir / f'sample_{sample_index:04d}_gat_attention_layer{layer_index}.png'
        figure, axis = plt.subplots(figsize=(7, 6))
        image = axis.imshow(matrix, cmap='magma', aspect='auto')
        axis.set_title(f'GAT Attention Heatmap | Layer {layer_index}')
        axis.set_xlabel('Hedef dugum')
        axis.set_ylabel('Kaynak dugum')
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label='Ortalama attention')
        figure.tight_layout()
        figure.savefig(heatmap_path, dpi=250, bbox_inches='tight')
        plt.close(figure)
        saved_files.append(str(heatmap_path))

        top_self_loops, top_atom_edges = _split_attention_edges(graph, edge_index, attn_weights, top_k)
        substructure_path = _draw_top_attended_substructure(
            graph,
            layer_index,
            top_atom_edges,
            output_dir,
            sample_index,
        )
        if substructure_path is not None:
            saved_files.append(substructure_path)

        rdkit_path = _draw_rdkit_attention_molecule(
            sample_pdb,
            structure_root,
            layer_index,
            top_self_loops,
            top_atom_edges,
            output_dir,
            sample_index,
        )
        if rdkit_path is not None:
            saved_files.append(rdkit_path)

        json_layers.append(
            {
                'layer': layer_index,
                'num_edges': int(edge_index.shape[1]),
                'top_self_loops': top_self_loops,
                'top_atom_edges': top_atom_edges,
                'heatmap_file': str(heatmap_path),
                'substructure_file': substructure_path,
                'rdkit_file': rdkit_path,
            }
        )

    json_path = output_dir / f'sample_{sample_index:04d}_gat_attention.json'
    with json_path.open('w', encoding='utf-8') as handle:
        json.dump(
            {
                'sample_index': sample_index,
                'sample_pdb': sample_pdb,
                'node_count': node_count,
                'atom_metadata': atom_metadata,
                'layers': json_layers,
            },
            handle,
            indent=2,
        )
    saved_files.append(str(json_path))

    return saved_files, json_layers


def _remap_legacy_egnn_state_dict(state_dict):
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


def load_checkpoint(model_path):
    return torch.load(model_path, map_location='cpu', weights_only=False)


def resolve_graph_key(checkpoint):
    graph_key = checkpoint.get('graph_key') or checkpoint.get('metadata', {}).get('graph_key')
    if graph_key:
        return str(graph_key)
    return preferred_graph_key(checkpoint.get('model_name', 'gcn'))


def load_model(model_path, sample_graph, checkpoint=None):
    checkpoint = checkpoint or load_checkpoint(model_path)
    model_name = checkpoint.get('model_name')
    state_dict = checkpoint.get('state_dict')

    if model_name is None or state_dict is None:
        raise ValueError(f'Unsupported checkpoint format: {model_path}')

    model = build_model(model_name, sample_graph)
    if model_name == 'egnn':
        state_dict = _remap_legacy_egnn_state_dict(state_dict)
    model.load_state_dict(state_dict)
    model.eval()
    return model, checkpoint


def predict_single(
    model,
    graph,
    label_mean=LABEL_MEAN,
    label_std=LABEL_STD,
    return_attention=False,
):
    graph = prepare_graph(graph)
    with torch.no_grad():
        if return_attention:
            pred_out, attention_layers = model(graph, return_attention=True)
            pred_norm = float(pred_out.squeeze().item())
        else:
            pred_norm = float(model(graph).squeeze().item())
            attention_layers = None
    pred_real = float(denormalize(pred_norm, label_mean=label_mean, label_std=label_std))
    return pred_norm, pred_real, attention_layers


def predict_batch(model, graphs, label_mean=LABEL_MEAN, label_std=LABEL_STD):
    prepared_graphs = [prepare_graph(graph) for graph in graphs]
    loader = DataLoader(prepared_graphs, batch_size=32, shuffle=False)

    preds = []
    with torch.no_grad():
        for batch in loader:
            out = model(batch).squeeze().cpu().numpy().reshape(-1)
            preds.extend(out.tolist())

    pred_norm = np.array(preds, dtype=float)
    pred_real = denormalize(pred_norm, label_mean=label_mean, label_std=label_std)
    return pred_norm, pred_real


def binding_band(pred_real):
    if pred_real >= 8:
        return 'Strong binding'
    if pred_real >= 6:
        return 'Medium binding'
    return 'Weak binding'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pt-path', type=str, default=str(DEFAULT_DATASET_PATH))
    parser.add_argument('--model-path', type=str, default=str(DEFAULT_MODEL_PATH))
    parser.add_argument('--sample-index', type=int, default=0)
    parser.add_argument('--weights-only', action='store_true', help='Use torch.load(..., weights_only=True)')
    parser.add_argument('--predict-batch', action='store_true', help='Run inference on every extracted graph')
    parser.add_argument('--label-mean', type=float, default=LABEL_MEAN)
    parser.add_argument('--label-std', type=float, default=LABEL_STD)
    parser.add_argument('--output-format', type=str, default='text', choices=['text', 'json'])
    parser.add_argument('--return-attention', action='store_true', help='Export GAT attention artifacts for a single sample')
    parser.add_argument('--attention-dir', type=str, default='attention_maps', help='Directory for attention JSON/PNG outputs')
    parser.add_argument('--attention-top-k', type=int, default=15, help='How many strongest attended edges to keep per layer')
    parser.add_argument('--structure-root', type=str, default='PDBbind_v2020_refined/refined-set', help='Root directory that contains <pdb>/<pdb>_ligand.sdf files')
    args = parser.parse_args()

    checkpoint = load_checkpoint(args.model_path)
    graph_key = resolve_graph_key(checkpoint)
    records = load_records(args.pt_path, weights_only=args.weights_only, graph_key=graph_key)
    graphs = load_graphs(args.pt_path, weights_only=args.weights_only, graph_key=graph_key)

    if args.sample_index < 0 or args.sample_index >= len(graphs):
        raise IndexError(f'sample-index must be in [0, {len(graphs) - 1}]')

    sample = graphs[args.sample_index]
    sample_record = records[args.sample_index] if args.sample_index < len(records) else None
    sample_pdb = sample_record.get('pdb') if isinstance(sample_record, dict) else None
    model, checkpoint = load_model(args.model_path, sample, checkpoint=checkpoint)
    metric_text = checkpoint.get('metadata', {}).get('val_mse', '?')

    if args.return_attention:
        if checkpoint.get('model_name') != 'gat':
            raise ValueError('Attention export is only supported for the GAT checkpoint.')
        if graph_key != 'gnn_graph':
            raise ValueError('Attention export is only supported for the legacy ligand-only GAT checkpoint.')

    base_result = {
        'model_file': Path(args.model_path).name,
        'model_name': checkpoint.get('model_name', '?'),
        'val_mse': metric_text,
        'graph_count': len(graphs),
        'sample_index': args.sample_index,
        'sample_pdb': sample_pdb,
    }

    if args.output_format == 'text':
        print(f'Loaded model: {Path(args.model_path).name} | model={checkpoint.get("model_name", "?")} | val_mse={metric_text}')
        print(f'Extracted graphs: {len(graphs)} | selected sample: {args.sample_index}')

    if args.predict_batch:
        pred_norm, pred_real = predict_batch(
            model,
            graphs,
            label_mean=args.label_mean,
            label_std=args.label_std,
        )
        result = {
            **base_result,
            'mode': 'batch',
            'normalized_mean': float(pred_norm.mean()),
            'real_mean': float(pred_real.mean()),
            'real_min': float(pred_real.min()),
            'real_max': float(pred_real.max()),
            'selected_sample_real_value': float(pred_real[args.sample_index]),
            'selected_sample_binding_class': binding_band(float(pred_real[args.sample_index])),
        }
        if args.output_format == 'json':
            print(json.dumps(result, ensure_ascii=True))
            return

        print('\nBatch prediction summary')
        print(f'Normalized mean: {pred_norm.mean():.4f}')
        print(f'Real mean: {pred_real.mean():.4f}')
        print(f'Real min/max: {pred_real.min():.4f} / {pred_real.max():.4f}')
        print(f'Selected sample real value: {pred_real[args.sample_index]:.4f}')
        print(f'Binding class: {binding_band(float(pred_real[args.sample_index]))}')
        return

    pred_norm, pred_real, attention_layers = predict_single(
        model,
        sample,
        label_mean=args.label_mean,
        label_std=args.label_std,
        return_attention=args.return_attention,
    )

    result = {
        **base_result,
        'mode': 'single',
        'normalized': pred_norm,
        'real_value': pred_real,
        'binding_class': binding_band(pred_real),
    }

    if args.return_attention:
        attention_dir = Path(args.attention_dir)
        saved_files, layer_summaries = save_attention_artifacts(
            sample,
            attention_layers,
            attention_dir,
            args.sample_index,
            args.attention_top_k,
            sample_pdb=sample_pdb,
            structure_root=args.structure_root,
        )
        result['attention_note'] = 'Current GAT checkpoint attends over the ligand graph edges, not the hetero protein-ligand graph.'
        result['attention_files'] = saved_files
        result['attention_layers'] = layer_summaries

    if args.output_format == 'json':
        print(json.dumps(result, ensure_ascii=True))
        return

    print('\nPrediction result')
    print(f'Normalized: {pred_norm:.4f}')
    print(f'Real value: {pred_real:.4f}')
    print(f'Binding class: {binding_band(pred_real)}')
    if args.return_attention:
        print('Attention export: ligand-graph attention was saved for each GAT layer.')
        for file_path in result['attention_files']:
            print(f'  {file_path}')


if __name__ == '__main__':
    main()
