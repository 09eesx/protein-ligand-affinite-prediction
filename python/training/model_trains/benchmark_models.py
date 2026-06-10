import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, HeteroConv, global_mean_pool

from python.training.model_trains.train_models import (
    GATModel,
    GCNModel,
    GINModel,
    GINPlusModel,
    GraphSAGEModel,
    GraphSAGEPlusModel,
)


if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
else:
    DEVICE = torch.device('cpu')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _attach_pocket_feat(graph):
    if hasattr(graph, 'pocket_feat') and graph.pocket_feat is not None:
        return graph

    if hasattr(graph, 'x') and graph.x is not None:
        pocket_dim = min(3, graph.x.shape[1])
        pocket_feat = graph.x[:, :pocket_dim].mean(dim=0)
        if pocket_dim < 3:
            padding = torch.zeros(3 - pocket_dim, dtype=pocket_feat.dtype)
            pocket_feat = torch.cat([pocket_feat, padding], dim=0)
        graph.pocket_feat = pocket_feat.to(dtype=torch.float)
    else:
        graph.pocket_feat = torch.zeros(3, dtype=torch.float)

    return graph


def preferred_graph_key(model_name):
    if model_name == 'gat':
        return 'gat_graph'
    return 'gnn_graph'


def _select_graph(item, graph_key):
    if not isinstance(item, dict):
        return item

    graph = item.get(graph_key)
    if graph is not None:
        return graph

    if graph_key != 'gnn_graph':
        return item.get('gnn_graph')
    return None


def _is_hetero_graph(graph):
    return hasattr(graph, 'node_types') and hasattr(graph, 'edge_types')


class ProcessedGraphDataset:
    """Dataset adapter for processed graph records stored as `.pt` files."""

    def __init__(self, pt_path, graph_key='gnn_graph', weights_only=False):
        self.samples = []
        pt_root = Path(pt_path)
        pt_files = sorted(pt_root.glob('*.pt')) if pt_root.is_dir() else [pt_root]

        for pt_file in pt_files:
            raw = torch.load(pt_file, map_location='cpu', weights_only=weights_only)
            items = raw if isinstance(raw, list) else raw.values()

            for item in items:
                graph = _select_graph(item, graph_key)
                label = item.get('label_norm') if isinstance(item, dict) else getattr(item, 'y', None)
                if graph is None or label is None:
                    continue

                graph.y = torch.tensor([float(label)], dtype=torch.float)
                if not _is_hetero_graph(graph):
                    graph = _attach_pocket_feat(graph)
                self.samples.append(graph)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class TeeStream:
    """Writes stdout messages to terminal and optional log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


class PseudoEGNNLayer(nn.Module):
    """EGNN-like message passing with pseudo coordinates derived from features."""

    def __init__(self, hidden_dim, edge_dim):
        super().__init__()
        self.phi_e = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1 + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.phi_h = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.phi_x = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Tanh(),
        )

    def forward(self, h, pos, edge_index, edge_attr):
        row, col = edge_index
        diff = pos[row] - pos[col]
        dist2 = (diff * diff).sum(dim=-1, keepdim=True)
        m_ij = self.phi_e(torch.cat([h[row], h[col], dist2, edge_attr], dim=-1))

        agg_h = torch.zeros(h.size(0), m_ij.size(1), device=h.device, dtype=h.dtype)
        agg_h.index_add_(0, row, m_ij)
        h = h + self.phi_h(torch.cat([h, agg_h], dim=-1))

        coord_scale = self.phi_x(m_ij)
        delta = diff * coord_scale
        agg_pos = torch.zeros_like(pos)
        agg_pos.index_add_(0, row, delta)
        pos = pos + agg_pos
        return h, pos


class PseudoEGNNModel(nn.Module):
    """EGNN variant that prefers real 3D coordinates and falls back when absent."""

    def __init__(self, in_channels, pocket_dim, edge_dim):
        super().__init__()
        hidden_dim = 64
        self.node_proj = nn.Linear(in_channels, hidden_dim)
        self.pos_proj = nn.Linear(in_channels, 3)
        self.layer1 = PseudoEGNNLayer(hidden_dim, edge_dim)
        self.layer2 = PseudoEGNNLayer(hidden_dim, edge_dim)
        self.dropout = nn.Dropout(0.1)
        self.lin1 = nn.Linear(hidden_dim + pocket_dim, 64)
        self.lin2 = nn.Linear(64, 32)
        self.lin3 = nn.Linear(32, 1)

    def forward(self, data):
        h = self.dropout(torch.relu(self.node_proj(data.x)))
        if hasattr(data, 'pos') and data.pos is not None:
            pos = data.pos.to(device=h.device, dtype=h.dtype)
        else:
            pos = self.pos_proj(data.x)
        edge_attr = data.edge_attr
        if edge_attr is None:
            edge_attr = torch.zeros(data.edge_index.size(1), 1, device=h.device, dtype=h.dtype)

        h, pos = self.layer1(h, pos, data.edge_index, edge_attr)
        h = self.dropout(torch.relu(h))
        h, pos = self.layer2(h, pos, data.edge_index, edge_attr)
        h = self.dropout(torch.relu(h))

        graph_emb = global_mean_pool(h, data.batch)
        pocket_feat = data.pocket_feat
        if pocket_feat.dim() == 1:
            pocket_feat = pocket_feat.view(1, -1)
        if pocket_feat.size(0) != graph_emb.size(0):
            pocket_feat = pocket_feat.view(graph_emb.size(0), -1)

        x = torch.cat([graph_emb, pocket_feat], dim=1)
        x = self.dropout(torch.relu(self.lin1(x)))
        x = torch.relu(self.lin2(x))
        return self.lin3(x)


class HeteroGATModel(nn.Module):
    """Protein-ligand hetero GAT that uses the saved `gat_graph` relation types."""

    def __init__(self, ligand_in_channels, protein_in_channels, hidden_dim=64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dropout = nn.Dropout(0.1)
        self.ligand_encoder = nn.Linear(ligand_in_channels, hidden_dim)
        self.protein_encoder = nn.Linear(protein_in_channels, hidden_dim)
        self.conv1 = HeteroConv(
            {
                ('ligand', 'bond', 'ligand'): GATConv(
                    (hidden_dim, hidden_dim),
                    hidden_dim,
                    heads=2,
                    concat=False,
                    dropout=0.1,
                    add_self_loops=False,
                ),
                ('protein', 'contact', 'protein'): GATConv(
                    (hidden_dim, hidden_dim),
                    hidden_dim,
                    heads=2,
                    concat=False,
                    dropout=0.1,
                    add_self_loops=False,
                ),
                ('ligand', 'interact', 'protein'): GATConv(
                    (hidden_dim, hidden_dim),
                    hidden_dim,
                    heads=2,
                    concat=False,
                    dropout=0.1,
                    edge_dim=1,
                    add_self_loops=False,
                ),
                ('protein', 'interact', 'ligand'): GATConv(
                    (hidden_dim, hidden_dim),
                    hidden_dim,
                    heads=2,
                    concat=False,
                    dropout=0.1,
                    edge_dim=1,
                    add_self_loops=False,
                ),
            },
            aggr='sum',
        )
        self.conv2 = HeteroConv(
            {
                ('ligand', 'bond', 'ligand'): GATConv(
                    (hidden_dim, hidden_dim),
                    hidden_dim,
                    heads=1,
                    concat=False,
                    dropout=0.1,
                    add_self_loops=False,
                ),
                ('protein', 'contact', 'protein'): GATConv(
                    (hidden_dim, hidden_dim),
                    hidden_dim,
                    heads=1,
                    concat=False,
                    dropout=0.1,
                    add_self_loops=False,
                ),
                ('ligand', 'interact', 'protein'): GATConv(
                    (hidden_dim, hidden_dim),
                    hidden_dim,
                    heads=1,
                    concat=False,
                    dropout=0.1,
                    edge_dim=1,
                    add_self_loops=False,
                ),
                ('protein', 'interact', 'ligand'): GATConv(
                    (hidden_dim, hidden_dim),
                    hidden_dim,
                    heads=1,
                    concat=False,
                    dropout=0.1,
                    edge_dim=1,
                    add_self_loops=False,
                ),
            },
            aggr='sum',
        )
        self.lin1 = nn.Linear(hidden_dim * 2, 64)
        self.lin2 = nn.Linear(64, 32)
        self.lin3 = nn.Linear(32, 1)

    def _edge_attr_dict(self, data):
        edge_attr_dict = {}
        for edge_type in data.edge_types:
            edge_store = data[edge_type]
            if hasattr(edge_store, 'edge_attr') and edge_store.edge_attr is not None:
                edge_attr_dict[edge_type] = edge_store.edge_attr
        return edge_attr_dict

    def forward(self, data):
        x_dict = {
            'ligand': self.dropout(torch.relu(self.ligand_encoder(data['ligand'].x))),
            'protein': self.dropout(torch.relu(self.protein_encoder(data['protein'].x))),
        }
        edge_attr_dict = self._edge_attr_dict(data)

        x_dict = self.conv1(x_dict, data.edge_index_dict, edge_attr_dict=edge_attr_dict)
        x_dict = {key: self.dropout(torch.relu(value)) for key, value in x_dict.items()}

        x_dict = self.conv2(x_dict, data.edge_index_dict, edge_attr_dict=edge_attr_dict)
        x_dict = {key: self.dropout(torch.relu(value)) for key, value in x_dict.items()}

        ligand_emb = global_mean_pool(x_dict['ligand'], data['ligand'].batch)
        protein_emb = global_mean_pool(x_dict['protein'], data['protein'].batch)
        pooled = torch.cat([ligand_emb, protein_emb], dim=1)

        pooled = self.dropout(torch.relu(self.lin1(pooled)))
        pooled = torch.relu(self.lin2(pooled))
        return self.lin3(pooled)


def split_indices(n_items, train_ratio, seed):
    if n_items <= 1:
        return list(range(n_items)), []

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_items, generator=g).tolist()
    train_size = int(train_ratio * n_items)
    train_size = min(max(train_size, 1), n_items - 1)
    return perm[:train_size], perm[train_size:]


def build_model(model_name, sample):
    model_map = {
        'gcn': GCNModel,
        'sage': GraphSAGEModel,
        'gin': GINModel,
        'sage_plus': GraphSAGEPlusModel,
        'gin_plus': GINPlusModel,
        'egnn': PseudoEGNNModel,
    }

    if model_name == 'gat':
        if _is_hetero_graph(sample):
            return HeteroGATModel(
                ligand_in_channels=sample['ligand'].x.shape[1],
                protein_in_channels=sample['protein'].x.shape[1],
            )
        edge_dim = sample.edge_attr.shape[1] if hasattr(sample, 'edge_attr') and sample.edge_attr is not None else 1
        return GATModel(sample.x.shape[1], sample.pocket_feat.shape[0], edge_dim=edge_dim)

    if model_name in {'gat', 'egnn'}:
        edge_dim = sample.edge_attr.shape[1] if hasattr(sample, 'edge_attr') else 1
        return model_map[model_name](sample.x.shape[1], sample.pocket_feat.shape[0], edge_dim=edge_dim)
    return model_map[model_name](sample.x.shape[1], sample.pocket_feat.shape[0])


def compute_metrics(preds, targets):
    preds = np.array(preds)
    targets = np.array(targets)
    mse = float(np.mean((preds - targets) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(preds - targets)))
    pearson_r = 0.0
    if len(preds) > 1 and not np.allclose(preds, preds[0]) and not np.allclose(targets, targets[0]):
        pearson_r = float(np.corrcoef(preds, targets)[0, 1])
    return mse, rmse, mae, pearson_r


@torch.no_grad()
def predict_loader(model, loader):
    model.eval()
    preds = []
    targets = []

    for data in loader:
        data = data.to(DEVICE)
        preds.extend(model(data).squeeze().cpu().numpy().reshape(-1))
        targets.extend(data.y.cpu().numpy().reshape(-1))

    return np.array(preds), np.array(targets)


def train_and_eval(
    model_name,
    dataset,
    train_idx,
    val_idx,
    epochs,
    batch_size,
    lr,
    patience,
    min_delta,
    weight_decay=1e-4,
    max_grad_norm=1.0,
    return_state=False,
):
    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    sample = dataset[train_idx[0]]
    model = build_model(model_name, sample).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=max(1, patience // 2),
        min_lr=1e-7,
    )
    loss_fn = torch.nn.MSELoss()

    best_mse = float('inf')
    best_epoch = 0
    no_improve = 0
    last_metrics = {}
    best_state = None
    stopped_epoch = epochs

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for data in train_loader:
            data = data.to(DEVICE)
            pred = model(data).squeeze()
            loss = loss_fn(pred, data.y.squeeze())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            total_loss += loss.item()

        val_preds, val_targets = predict_loader(model, val_loader)
        mse, rmse, mae, pearson_r = compute_metrics(val_preds, val_targets)
        scheduler.step(mse)
        last_metrics = {
            'train_loss': float(total_loss / max(len(train_loader), 1)),
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'pearson_r': pearson_r,
        }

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

    val_preds, val_targets = predict_loader(model, val_loader)
    mse, rmse, mae, pearson_r = compute_metrics(val_preds, val_targets)
    last_metrics = {
        'train_loss': last_metrics.get('train_loss', 0.0),
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'pearson_r': pearson_r,
    }
    last_metrics['best_epoch'] = int(best_epoch if best_epoch > 0 else epoch)
    last_metrics['stopped_epoch'] = int(stopped_epoch)
    last_metrics['train_idx'] = [int(idx) for idx in train_idx]
    last_metrics['val_idx'] = [int(idx) for idx in val_idx]

    if return_state:
        return last_metrics, best_state, model
    return last_metrics


def summarize_runs(run_metrics):
    if not run_metrics:
        return {}

    keys = list(run_metrics[0].keys())
    summary = {}
    for key in keys:
        if key == 'seed':
            continue
        values = np.array([m[key] for m in run_metrics], dtype=float)
        summary[f'{key}_mean'] = float(np.mean(values))
        summary[f'{key}_std'] = float(np.std(values))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pt-path', type=str, required=True, help='Path to final/ folder or pdbbind_refined_dataset.pt')
    parser.add_argument(
        '--models',
        nargs='+',
        default=['gat', 'gcn', 'sage', 'gin', 'sage_plus', 'gin_plus', 'egnn'],
    )
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--train-ratio', type=float, default=0.8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num-runs', type=int, default=3)
    parser.add_argument('--seed-step', type=int, default=17)
    parser.add_argument('--weights-only', action='store_true', help='Use torch.load(..., weights_only=True)')
    parser.add_argument('--log-file', type=str, default='', help='Optional path to save console logs')
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--min-delta', type=float, default=1e-4)
    parser.add_argument('--save-json', type=str, default='')
    parser.add_argument('--save-dir', type=str, default='', help='Optional directory to save best checkpoints per model/run')
    args = parser.parse_args()

    log_handle = None
    original_stdout = sys.stdout
    if args.log_file:
        log_path = Path(args.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = open(log_path, 'w', encoding='utf-8')
        sys.stdout = TeeStream(original_stdout, log_handle)

    try:
        results = {}
        dataset_cache = {}

        for model_name in args.models:
            if model_name not in {'gat', 'gcn', 'sage', 'gin', 'sage_plus', 'gin_plus', 'egnn'}:
                raise ValueError(f'Bilinmeyen model: {model_name}')

            graph_key = preferred_graph_key(model_name)
            if graph_key not in dataset_cache:
                dataset_cache[graph_key] = ProcessedGraphDataset(
                    args.pt_path,
                    graph_key=graph_key,
                    weights_only=args.weights_only,
                )

            dataset = dataset_cache[graph_key]
            if len(dataset) < 2:
                raise ValueError(f'{model_name} icin en az 2 ornek gerekiyor ({graph_key}).')

            print(
                f"\nEgitiliyor: {model_name.upper()} | graph={graph_key} | "
                f"ornek={len(dataset)} | Device: {DEVICE}"
            )

            run_metrics = []
            for run_idx in range(args.num_runs):
                run_seed = args.seed + run_idx * args.seed_step
                set_seed(run_seed)

                train_idx, val_idx = split_indices(len(dataset), args.train_ratio, run_seed)
                if len(val_idx) == 0:
                    raise ValueError('Validation set bos. train_ratio degerini dusurun.')

                metrics, best_state, model = train_and_eval(
                    model_name=model_name,
                    dataset=dataset,
                    train_idx=train_idx,
                    val_idx=val_idx,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    patience=args.patience,
                    min_delta=args.min_delta,
                    weight_decay=args.weight_decay,
                    max_grad_norm=args.max_grad_norm,
                    return_state=True,
                )
                run_metrics.append({'seed': run_seed, **metrics})
                print(
                    f"  Run {run_idx+1}/{args.num_runs} | seed={run_seed} | "
                    f"MSE={metrics['mse']:.4f}, BestEpoch={metrics['best_epoch']}, StopEpoch={metrics['stopped_epoch']}"
                )

                if args.save_dir and best_state is not None:
                    save_dir = Path(args.save_dir)
                    save_dir.mkdir(parents=True, exist_ok=True)
                    ckpt_path = save_dir / f'{model_name}_run{run_idx+1}_best.pt'
                    torch.save(
                        {
                            'model_name': model_name,
                            'graph_key': graph_key,
                            'state_dict': best_state,
                            'metrics': {
                                'mse': metrics['mse'],
                                'rmse': metrics['rmse'],
                                'mae': metrics['mae'],
                                'pearson_r': metrics['pearson_r'],
                            },
                            'metadata': {
                                'seed': int(run_seed),
                                'train_ratio': float(args.train_ratio),
                                'graph_key': graph_key,
                                'best_epoch': int(metrics['best_epoch']),
                                'stopped_epoch': int(metrics['stopped_epoch']),
                                'split': {
                                    'train_indices': metrics['train_idx'],
                                    'val_indices': metrics['val_idx'],
                                    'test_indices': metrics['val_idx'],
                                },
                            },
                        },
                        ckpt_path,
                    )

            summary = summarize_runs(run_metrics)
            results[model_name] = {
                'runs': run_metrics,
                'summary': summary,
            }
            print(
                f"{model_name.upper()} | "
                f"BestEpoch: {summary['best_epoch_mean']:.1f}±{summary['best_epoch_std']:.1f}, "
                f"StopEpoch: {summary['stopped_epoch_mean']:.1f}±{summary['stopped_epoch_std']:.1f}, "
                f"MSE: {summary['mse_mean']:.4f}±{summary['mse_std']:.4f}, "
                f"RMSE: {summary['rmse_mean']:.4f}±{summary['rmse_std']:.4f}, "
                f"MAE: {summary['mae_mean']:.4f}±{summary['mae_std']:.4f}, "
                f"R: {summary['pearson_r_mean']:.4f}±{summary['pearson_r_std']:.4f}"
            )

        print('\n=== Ozet (MSE mean artan) ===')
        ranked = sorted(results.items(), key=lambda x: x[1]['summary']['mse_mean'])
        for rank, (name, metric) in enumerate(ranked, start=1):
            summary = metric['summary']
            print(
                f'{rank}. {name.upper()} | '
                f"MSE={summary['mse_mean']:.4f}±{summary['mse_std']:.4f}, "
                f"RMSE={summary['rmse_mean']:.4f}±{summary['rmse_std']:.4f}, "
                f"MAE={summary['mae_mean']:.4f}±{summary['mae_std']:.4f}, "
                f"R={summary['pearson_r_mean']:.4f}±{summary['pearson_r_std']:.4f}"
            )

        if args.save_json:
            out_path = Path(args.save_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(results, indent=2), encoding='utf-8')
            print(f'\nKaydedildi: {out_path}')
    finally:
        if log_handle is not None:
            sys.stdout = original_stdout
            log_handle.close()


if __name__ == '__main__':
    main()
