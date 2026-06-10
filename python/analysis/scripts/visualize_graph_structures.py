from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PT = PROJECT_ROOT / "dataset_pdbbind_refined" / "processed_data" / "final" / "pdbbind_refined_dataset.pt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "analysis" / "output" / "graph_structure_viz"

ATOM_COLORS = {
    "C": "#b8c0cc",
    "N": "#4f9ded",
    "O": "#ef6a8a",
    "S": "#f5c542",
    "P": "#ff934f",
    "F": "#3ccf91",
    "Cl": "#27ae60",
    "Br": "#d35400",
    "I": "#8e7dff",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render GNN and GAT graph structures for a sample in the final dataset."
    )
    parser.add_argument("--dataset-pt", type=str, default=str(DEFAULT_DATASET_PT))
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--max-protein-nodes",
        type=int,
        default=28,
        help="Maximum number of protein residue nodes to show in the GAT visualization.",
    )
    parser.add_argument(
        "--max-cross-edges",
        type=int,
        default=80,
        help="Maximum number of ligand-protein interaction edges to draw.",
    )
    return parser.parse_args()


def load_dataset(dataset_pt: Path):
    payload = torch.load(dataset_pt, map_location="cpu", weights_only=False)
    if not isinstance(payload, list):
        raise ValueError(f"Expected a final dataset list in {dataset_pt}")
    if not payload:
        raise ValueError(f"Dataset is empty: {dataset_pt}")
    return payload


def atom_symbol(graph, index: int) -> str:
    symbols = getattr(graph, "atom_symbols", None)
    if symbols and len(symbols) > index:
        return str(symbols[index])
    return "X"


def residue_label(graph, index: int) -> str:
    protein_store = graph["protein"]
    names = getattr(protein_store, "residue_names", [])
    ids = getattr(protein_store, "residue_ids", None)
    chains = getattr(protein_store, "chain_ids", [])
    resname = str(names[index]) if len(names) > index else "RES"
    chain_id = str(chains[index]) if len(chains) > index else "?"
    resid = int(ids[index]) if ids is not None and len(ids) > index else index
    return f"{resname} {chain_id}{resid}"


def ensure_2d_positions(pos_tensor):
    pos = np.asarray(pos_tensor, dtype=float)
    if pos.shape[1] >= 2:
        return pos[:, :2]
    if pos.shape[1] == 1:
        return np.column_stack([pos[:, 0], np.zeros(pos.shape[0], dtype=float)])
    raise ValueError("Node positions must have at least one coordinate")


def unique_undirected_edges(edge_index):
    edges = edge_index.detach().cpu().numpy().T
    seen = set()
    unique = []
    for src, dst in edges:
        key = tuple(sorted((int(src), int(dst))))
        if src == dst or key in seen:
            continue
        seen.add(key)
        unique.append(key)
    return unique


def topology_layout(node_count: int, edges, iterations: int = 250):
    if node_count == 1:
        return np.asarray([[0.0, 0.0]], dtype=float)

    angles = np.linspace(0.0, 2.0 * np.pi, num=node_count, endpoint=False)
    positions = np.column_stack([np.cos(angles), np.sin(angles)]).astype(float)
    edge_pairs = np.asarray(edges, dtype=int) if edges else np.zeros((0, 2), dtype=int)
    ideal_length = 1.6 / np.sqrt(max(node_count, 2))

    for _ in range(iterations):
        delta = positions[:, None, :] - positions[None, :, :]
        distances = np.linalg.norm(delta, axis=2) + 1e-6
        repulsive = (ideal_length ** 2 / distances ** 2)[:, :, None] * delta
        displacement = repulsive.sum(axis=1)

        for src, dst in edge_pairs:
            diff = positions[src] - positions[dst]
            distance = np.linalg.norm(diff) + 1e-6
            attractive = (distance ** 2 / ideal_length) * (diff / distance)
            displacement[src] -= attractive
            displacement[dst] += attractive

        positions += 0.015 * displacement
        positions -= positions.mean(axis=0, keepdims=True)
        norm = np.abs(positions).max()
        if norm > 0:
            positions /= norm

    return positions


def graph_positions(graph, edges):
    pos = getattr(graph, "pos", None)
    if pos is not None:
        return ensure_2d_positions(pos.detach().cpu().numpy())
    return topology_layout(int(graph.x.shape[0]), edges)


def draw_gnn_graph(gnn_graph, output_path: Path):
    edges = unique_undirected_edges(gnn_graph.edge_index)
    positions = graph_positions(gnn_graph, edges)

    figure, axis = plt.subplots(figsize=(9, 7))
    axis.set_title("GNN Ligand Graph Topology")

    for src, dst in edges:
        src_pos = positions[src]
        dst_pos = positions[dst]
        axis.plot(
            [src_pos[0], dst_pos[0]],
            [src_pos[1], dst_pos[1]],
            color="#6b7280",
            linewidth=1.2,
            alpha=0.85,
            zorder=1,
        )

    for node_index, node_pos in enumerate(positions):
        symbol = atom_symbol(gnn_graph, node_index)
        axis.scatter(
            node_pos[0],
            node_pos[1],
            s=320,
            color=ATOM_COLORS.get(symbol, "#94a3b8"),
            edgecolors="#111827",
            linewidths=1.0,
            zorder=2,
        )
        axis.text(
            node_pos[0],
            node_pos[1],
            symbol,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="#111827",
            zorder=3,
        )

    axis.set_aspect("equal")
    axis.axis("off")
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def select_protein_subset(gat_graph, max_protein_nodes: int, max_cross_edges: int):
    cross_edge_index = gat_graph["ligand", "interact", "protein"].edge_index.detach().cpu().numpy().T
    cross_edge_attr = gat_graph["ligand", "interact", "protein"].edge_attr.detach().cpu().numpy().reshape(-1)
    order = np.argsort(cross_edge_attr)
    ranked = []
    protein_nodes = []
    seen_protein = set()

    for edge_idx in order:
        ligand_idx = int(cross_edge_index[edge_idx, 0])
        protein_idx = int(cross_edge_index[edge_idx, 1])
        ranked.append((ligand_idx, protein_idx, float(cross_edge_attr[edge_idx])))
        if protein_idx not in seen_protein:
            seen_protein.add(protein_idx)
            protein_nodes.append(protein_idx)
        if len(ranked) >= max_cross_edges and len(protein_nodes) >= max_protein_nodes:
            break

    return protein_nodes[:max_protein_nodes], ranked[:max_cross_edges]


def circular_layout(count: int, center_x: float, center_y: float, radius: float):
    coords = []
    for index in range(max(count, 1)):
        angle = (2.0 * np.pi * index / max(count, 1)) - np.pi / 2.0
        coords.append((center_x + radius * np.cos(angle), center_y + radius * np.sin(angle)))
    return coords


def draw_protein_structure(gat_graph, output_path: Path):
    protein_store = gat_graph["protein"]
    positions_3d = getattr(protein_store, "pos", None)
    if positions_3d is None:
        raise ValueError("Protein positions are required for protein structure rendering")

    positions = np.asarray(positions_3d.detach().cpu().numpy(), dtype=float)
    projected = positions[:, [0, 2]]
    projected -= projected.mean(axis=0, keepdims=True)

    contact_edges = unique_undirected_edges(gat_graph["protein", "contact", "protein"].edge_index)
    residue_count = projected.shape[0]
    label_step = max(1, residue_count // 22)

    figure, axis = plt.subplots(figsize=(10, 8))
    axis.set_title("Protein Pocket Structure")

    for src, dst in contact_edges:
        src_pos = projected[src]
        dst_pos = projected[dst]
        axis.plot(
            [src_pos[0], dst_pos[0]],
            [src_pos[1], dst_pos[1]],
            color="#cbd5e1",
            linewidth=0.7,
            alpha=0.35,
            zorder=1,
        )

    axis.scatter(
        projected[:, 0],
        projected[:, 1],
        s=90,
        color="#93c5fd",
        edgecolors="#1d4ed8",
        linewidths=0.8,
        alpha=0.92,
        zorder=2,
    )

    for residue_idx, residue_pos in enumerate(projected):
        if residue_idx % label_step != 0:
            continue
        axis.text(
            residue_pos[0],
            residue_pos[1],
            residue_label(gat_graph, residue_idx),
            fontsize=7,
            color="#0f172a",
            ha="left",
            va="bottom",
            zorder=3,
        )

    axis.set_aspect("equal")
    axis.axis("off")
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def draw_gat_graph(gat_graph, output_path: Path, max_protein_nodes: int, max_cross_edges: int):
    ligand_count = int(gat_graph["ligand"].x.shape[0])
    protein_subset, cross_edges = select_protein_subset(gat_graph, max_protein_nodes, max_cross_edges)
    protein_subset_set = set(protein_subset)
    protein_contact_edges = unique_undirected_edges(gat_graph["protein", "contact", "protein"].edge_index)
    ligand_bond_edges = unique_undirected_edges(gat_graph["ligand", "bond", "ligand"].edge_index)

    ligand_positions = circular_layout(ligand_count, center_x=0.0, center_y=0.0, radius=2.8)
    protein_positions = circular_layout(len(protein_subset), center_x=8.2, center_y=0.0, radius=3.0)
    protein_position_map = {protein_idx: protein_positions[idx] for idx, protein_idx in enumerate(protein_subset)}

    figure, axis = plt.subplots(figsize=(14, 9))
    axis.set_title("GAT Hetero Graph Structure")

    for src, dst in ligand_bond_edges:
        src_pos = ligand_positions[src]
        dst_pos = ligand_positions[dst]
        axis.plot(
            [src_pos[0], dst_pos[0]],
            [src_pos[1], dst_pos[1]],
            color="#94a3b8",
            linewidth=0.9,
            alpha=0.75,
            zorder=1,
        )

    for src, dst in protein_contact_edges:
        if src not in protein_subset_set or dst not in protein_subset_set:
            continue
        src_pos = protein_position_map[src]
        dst_pos = protein_position_map[dst]
        axis.plot(
            [src_pos[0], dst_pos[0]],
            [src_pos[1], dst_pos[1]],
            color="#d1d5db",
            linewidth=0.8,
            alpha=0.45,
            zorder=1,
        )

    if cross_edges:
        weights = np.asarray([edge[2] for edge in cross_edges], dtype=float)
        max_weight = float(weights.max())
        min_weight = float(weights.min())
        denom = max(max_weight - min_weight, 1e-8)
        for ligand_idx, protein_idx, distance_value in cross_edges:
            if protein_idx not in protein_subset_set:
                continue
            src_pos = ligand_positions[ligand_idx]
            dst_pos = protein_position_map[protein_idx]
            normalized = 1.0 - ((distance_value - min_weight) / denom)
            axis.plot(
                [src_pos[0], dst_pos[0]],
                [src_pos[1], dst_pos[1]],
                color=plt.cm.magma(0.25 + 0.65 * normalized),
                linewidth=0.8 + 2.2 * normalized,
                alpha=0.55 + 0.25 * normalized,
                zorder=2,
            )

    for node_index, node_pos in enumerate(ligand_positions):
        symbol = atom_symbol(gat_graph["ligand"], node_index)
        axis.scatter(
            node_pos[0],
            node_pos[1],
            s=220,
            color=ATOM_COLORS.get(symbol, "#94a3b8"),
            edgecolors="#111827",
            linewidths=1.0,
            zorder=3,
        )
        axis.text(
            node_pos[0],
            node_pos[1],
            f"{symbol}{node_index}",
            ha="center",
            va="center",
            fontsize=7,
            fontweight="bold",
            color="#111827",
            zorder=4,
        )

    for protein_idx in protein_subset:
        node_pos = protein_position_map[protein_idx]
        axis.scatter(
            node_pos[0],
            node_pos[1],
            s=360,
            color="#dbeafe",
            edgecolors="#1d4ed8",
            linewidths=1.1,
            zorder=3,
        )
        axis.text(
            node_pos[0],
            node_pos[1],
            residue_label(gat_graph, protein_idx),
            ha="center",
            va="center",
            fontsize=6.8,
            color="#1e3a8a",
            zorder=4,
        )

    axis.text(-3.9, 4.3, "Ligand atoms", fontsize=12, fontweight="bold", color="#e5e7eb")
    axis.text(5.1, 4.3, "Protein residues", fontsize=12, fontweight="bold", color="#e5e7eb")
    axis.text(
        -3.9,
        -4.5,
        "Ligand-ligand bonds shown in gray\nProtein contacts shown in light gray\nLigand-protein interactions colored by shorter distance = stronger visual emphasis",
        fontsize=9,
        color="#cbd5e1",
    )

    axis.set_facecolor("#0f172a")
    figure.patch.set_facecolor("#0f172a")
    axis.set_aspect("equal")
    axis.axis("off")
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)


def build_summary(sample, protein_subset_count: int, drawn_cross_edges: int):
    gnn_graph = sample["gnn_graph"]
    gat_graph = sample["gat_graph"]
    return {
        "pdb": sample.get("pdb", ""),
        "sample_index": sample.get("sample_index"),
        "label": float(sample.get("label", 0.0)),
        "label_norm": float(sample.get("label_norm", 0.0)),
        "gnn": {
            "node_count": int(gnn_graph.x.shape[0]),
            "directed_edge_count": int(gnn_graph.edge_index.shape[1]),
            "bond_count": int(gnn_graph.edge_index.shape[1] // 2),
            "node_feature_dim": int(gnn_graph.x.shape[1]),
            "edge_feature_dim": int(gnn_graph.edge_attr.shape[1]),
        },
        "gat": {
            "ligand_node_count": int(gat_graph["ligand"].x.shape[0]),
            "protein_node_count": int(gat_graph["protein"].x.shape[0]),
            "ligand_bond_edges": int(gat_graph["ligand", "bond", "ligand"].edge_index.shape[1]),
            "protein_contact_edges": int(gat_graph["protein", "contact", "protein"].edge_index.shape[1]),
            "cross_edges": int(gat_graph["ligand", "interact", "protein"].edge_index.shape[1]),
            "ligand_feature_dim": int(gat_graph["ligand"].x.shape[1]),
            "protein_feature_dim": int(gat_graph["protein"].x.shape[1]),
            "drawn_protein_nodes": protein_subset_count,
            "drawn_cross_edges": drawn_cross_edges,
            "relations": [
                "ligand-bond-ligand",
                "protein-contact-protein",
                "ligand-interact-protein",
                "protein-interact-ligand",
            ],
        },
    }


def main():
    args = parse_args()
    dataset_pt = Path(args.dataset_pt)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(dataset_pt)
    if args.sample_index < 0 or args.sample_index >= len(dataset):
        raise IndexError(f"sample-index must be in [0, {len(dataset) - 1}]")

    sample = dataset[args.sample_index]
    sample_output_dir = output_dir / f"sample_{args.sample_index:04d}_{sample.get('pdb', 'unknown').lower()}"
    sample_output_dir.mkdir(parents=True, exist_ok=True)

    gnn_output = sample_output_dir / "gnn_graph_structure.png"
    gat_output = sample_output_dir / "gat_graph_structure.png"
    protein_output = sample_output_dir / "protein_structure.png"
    summary_output = sample_output_dir / "graph_structure_summary.json"

    draw_gnn_graph(sample["gnn_graph"], gnn_output)
    draw_protein_structure(sample["gat_graph"], protein_output)
    protein_subset, cross_edges = select_protein_subset(
        sample["gat_graph"],
        args.max_protein_nodes,
        args.max_cross_edges,
    )
    draw_gat_graph(
        sample["gat_graph"],
        gat_output,
        max_protein_nodes=args.max_protein_nodes,
        max_cross_edges=args.max_cross_edges,
    )

    summary = build_summary(sample, len(protein_subset), len(cross_edges))
    summary_output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Sample       : {args.sample_index} | PDB={sample.get('pdb', '?')}")
    print(f"GNN figure   : {gnn_output}")
    print(f"GAT figure   : {gat_output}")
    print(f"Protein view : {protein_output}")
    print(f"Summary JSON : {summary_output}")


if __name__ == "__main__":
    main()